"""Loads and caches the local speech models; runs inference on a dedicated thread.

One inference thread is shared by all sessions on purpose: CPU inference already uses every core, so
running two decodes at once only makes both slower. Loading runs on a second thread so a model that is
still downloading never blocks captions that are already running.
"""
from __future__ import annotations

import asyncio
import functools
import inspect
import importlib.util
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

from app.core.config import Settings
from app.stt.engines.base import BatchEngine

log = logging.getLogger("campuscaption.stt")

LOCAL_MODELS: dict[str, dict] = {
    "nemotron": {
        "label": "NVIDIA Nemotron 3.5 ASR Streaming 0.6B (fastest and lightest)",
        "needs": ("sherpa_onnx",),
        "pip": "sherpa-onnx",
        "size": "475 MB",
    },
    "parakeet": {
        "label": "Parakeet v3 (fast, 25 languages)",
        "needs": ("sherpa_onnx",),
        "pip": "sherpa-onnx",
        "size": "465 MB",
    },
    "whisper-turbo": {
        "label": "Whisper large-v3-turbo (99 languages, GPU recommended)",
        "needs": ("faster_whisper",),
        "pip": "faster-whisper",
        "size": "1,6 GB",
    },
    "whisper-small": {
        "label": "Whisper small (light, lower accuracy)",
        "needs": ("faster_whisper",),
        "pip": "faster-whisper",
        "size": "470 MB",
    },
    "voxtral": {
        "label": "Mistral Voxtral Mini 4B Realtime (best accuracy, NVIDIA GPU)",
        "needs": ("torch", "transformers", "mistral_common"),
        "pip": "-r requirements-voxtral.txt",
        "size": "9 GB",
    },
    "cohere": {
        "label": "Cohere Transcribe 2.0 (test: best in the day lab, term fixer on)",
        "needs": (),
        "pip": "test kit worker (STT_WORKER_PYTHON_HF)",
        "size": "4.5 GB",
        "worker": ("hf", "cohere", "CohereLabs/cohere-transcribe-2.0", "fix"),
    },
    "cohere-nano": {
        "label": "Cohere Transcribe 2.0 Nano (test: small and fast)",
        "needs": (),
        "pip": "test kit worker (STT_WORKER_PYTHON_HF)",
        "size": "1.3 GB",
        "worker": ("hf", "cohere", "CohereLabs/cohere-transcribe-2.0-nano", "fix"),
    },
    "qwen3-asr": {
        "label": "Qwen3-ASR 1.7B (test: term list + previous sentence, numbers as digits)",
        "needs": (),
        "pip": "test kit worker (STT_WORKER_PYTHON_QWEN)",
        "size": "4.9 GB",
        "worker": ("qwen", "qwen", "Qwen/Qwen3-ASR-1.7B", "digits,fix"),
    },
}


# --- Test variants (sarv-test, 22 Dec): the same model with different sentence timing, to compare live ---------
# "base" = the model that is loaded (switching between variants of one model does not reload it);
# "preset" = sentence timing for sessions that use this variant (overrides .env).
#   fixed: a sentence ends after `end_ms` of silence.  smart: ends after `end_ms` if it sounds finished,
#   otherwise waits up to `smart_max_ms`.  `max_utterance_s`: longest sentence.
def _variant(base: str, label: str, mode: str, end_ms: int, smart_max_ms: int, max_s: float) -> dict:
    return {"base": base, "label": label, "needs": (), "pip": "", "size": "",
            "preset": {"endpoint_mode": mode, "end_ms": end_ms, "smart_max_ms": smart_max_ms,
                       "max_utterance_s": max_s}}


VARIANTS = {
    "c-fixed-1200": _variant("cohere", "TEST Cohere 2.0 · ends after 1.2 s silence (best on files)", "fixed", 1200, 1200, 20),
    "c-fixed-900": _variant("cohere", "TEST Cohere 2.0 · ends after 0.9 s silence", "fixed", 900, 900, 20),
    "c-fixed-750": _variant("cohere", "TEST Cohere 2.0 · ends after 0.75 s silence", "fixed", 750, 750, 15),
    "c-smart-600": _variant("cohere", "TEST Cohere 2.0 · smart: 0.6 s if finished, else up to 2 s", "smart", 600, 2000, 20),
    "w-fixed-1200": _variant("whisper-turbo", "TEST Whisper best · ends after 1.2 s silence", "fixed", 1200, 1200, 20),
    "w-fixed-900": _variant("whisper-turbo", "TEST Whisper best · ends after 0.9 s silence", "fixed", 900, 900, 20),
    "w-fixed-640": _variant("whisper-turbo", "TEST Whisper best · ends after 0.64 s (today's app timing)", "fixed", 640, 640, 12),
    "w-smart-600": _variant("whisper-turbo", "TEST Whisper best · smart: 0.6 s if finished, else up to 2 s (best live)", "smart", 600, 2000, 20),
    "n-fixed-1200": _variant("cohere-nano", "TEST Cohere Nano · ends after 1.2 s silence", "fixed", 1200, 1200, 20),
    "n-smart-600": _variant("cohere-nano", "TEST Cohere Nano · smart: 0.6 s if finished, else up to 2 s", "smart", 600, 2000, 20),
    "q-fixed-1200": _variant("qwen3-asr", "TEST Qwen3-ASR · ends after 1.2 s silence", "fixed", 1200, 1200, 20),
    "q-smart-600": _variant("qwen3-asr", "TEST Qwen3-ASR · smart: 0.6 s if finished, else up to 2 s", "smart", 600, 2000, 20),
}
LOCAL_MODELS.update(VARIANTS)


def base_key(key: str) -> str:
    """The model that is actually loaded for `key` (a variant shares its base model)."""
    return LOCAL_MODELS[key].get("base", key)


def preset_of(key: str) -> dict:
    return dict(LOCAL_MODELS[key].get("preset", {}))

Factory = Callable[[Settings, str, Callable[[float, str], None]], BatchEngine]


def _parakeet_factory(cfg: Settings, key: str, progress) -> BatchEngine:
    from app.stt.engines import parakeet

    override = os.environ.get("STT_PARAKEET_DIR")
    folder = Path(override) if override else parakeet.ensure_model(Path(cfg.stt_model_dir), progress)
    progress(0.98, "Starting model")
    return parakeet.ParakeetEngine(folder, cfg.resolved_threads)


def _nemotron_factory(cfg: Settings, key: str, progress) -> BatchEngine:
    from app.stt.engines import nemotron

    override = os.environ.get("STT_NEMOTRON_DIR")
    folder = Path(override) if override else nemotron.ensure_model(Path(cfg.stt_model_dir), progress)
    progress(0.98, "Starting model")
    return nemotron.NemotronEngine(folder, cfg.resolved_threads)


def _voxtral_factory(cfg: Settings, key: str, progress) -> BatchEngine:
    from app.stt.engines.voxtral import VoxtralEngine

    return VoxtralEngine(cfg.stt_device, progress)


def _whisper_factory(cfg: Settings, key: str, progress) -> BatchEngine:
    from app.stt.engines.whisper import WhisperEngine

    progress(0.1, "Loading model")
    return WhisperEngine(key, str(Path(cfg.stt_model_dir) / "whisper"), cfg.stt_device, cfg.resolved_threads)


def _worker_python(cfg: Settings, kind: str) -> str:
    return os.path.expanduser(cfg.stt_worker_python_qwen if kind == "qwen" else cfg.stt_worker_python_hf)


def _worker_factory(cfg: Settings, key: str, progress) -> BatchEngine:
    from app.stt.engines.worker import WorkerEngine

    kind, engine, repo, post = LOCAL_MODELS[key]["worker"]
    root = os.path.expanduser(cfg.stt_worker_models)
    local = Path(root) / repo.split("/")[-1] if root else None
    progress(0.1, "Starting model (about 30 s)")
    return WorkerEngine(_worker_python(cfg, kind), os.path.expanduser(cfg.stt_worker_script), engine,
                        str(local) if local and local.exists() else repo, post,
                        os.path.expanduser(cfg.stt_terms_file or ""), LOCAL_MODELS[key]["label"].split(" (")[0])


# Tests replace entries here with fakes.
FACTORIES: dict[str, Factory] = {
    "nemotron": _nemotron_factory,
    "parakeet": _parakeet_factory,
    "whisper-turbo": _whisper_factory,
    "whisper-small": _whisper_factory,
    "voxtral": _voxtral_factory,
    "cohere": _worker_factory,
    "cohere-nano": _worker_factory,
    "qwen3-asr": _worker_factory,
}
_REAL_FACTORIES = set(FACTORIES.values())


class _Entry:
    def __init__(self) -> None:
        self.state = "unloaded"  # unloaded | loading | ready | error
        self.progress = 0.0
        self.message = ""
        self.error = ""
        self.engine: BatchEngine | None = None
        self.task: asyncio.Task | None = None
        self.loaded_at = 0.0


class LocalModels:
    def __init__(self, cfg: Settings) -> None:
        self._cfg = cfg
        self._entries = {k: _Entry() for k in LOCAL_MODELS}
        self._infer = ThreadPoolExecutor(1, thread_name_prefix="stt-infer")
        self._load = ThreadPoolExecutor(1, thread_name_prefix="stt-load")
        self._lock = threading.Lock()
        os.environ.setdefault("HF_HOME", str(Path(cfg.stt_model_dir) / "hf"))

    # ------------------------------------------------------------------ status
    def dependency(self, key: str) -> tuple[bool, str]:
        key = base_key(key)
        spec = LOCAL_MODELS[key]
        if key in FACTORIES and FACTORIES[key] not in _REAL_FACTORIES:
            return True, ""  # a test double is installed
        if "worker" in spec:
            py = _worker_python(self._cfg, spec["worker"][0])
            script = os.path.expanduser(self._cfg.stt_worker_script)
            if not py or not os.path.exists(py) or not script or not os.path.exists(script):
                return False, "Test model: set STT_WORKER_SCRIPT and STT_WORKER_PYTHON_* in .env"
            return True, ""
        if any(importlib.util.find_spec(mod) is None for mod in spec["needs"]):
            return False, f"Not installed: pip install {spec['pip']}"
        return True, ""

    def status(self, key: str) -> dict:
        e = self._entries[base_key(key)]
        ok, reason = self.dependency(key)
        return {
            "id": key,
            "label": LOCAL_MODELS[key]["label"],
            "size": LOCAL_MODELS[key]["size"] or LOCAL_MODELS[base_key(key)]["size"],
            "available": ok,
            "reason": reason,
            "state": e.state,
            "progress": round(e.progress, 3),
            "message": e.message,
            "error": e.error,
        }

    # ------------------------------------------------------------------ loading
    def _set(self, key: str, **kw) -> None:
        e = self._entries[key]
        with self._lock:
            for k, v in kw.items():
                setattr(e, k, v)

    def _load_blocking(self, key: str) -> BatchEngine:
        def progress(p: float, msg: str) -> None:
            self._set(key, progress=p, message=msg)

        # Runs on the single loader thread, so a model that was still loading is finished and seen here:
        # two big models are never in GPU memory together.
        if self._cfg.stt_one_model:
            self._unload_others(key)
        t0 = time.monotonic()
        engine = FACTORIES[key](self._cfg, key, progress)
        self._set(key, state="ready", engine=engine, progress=1.0, message="", loaded_at=time.time())
        log.info("Loaded local model %s in %.1fs", key, time.monotonic() - t0)
        return engine

    async def ensure(self, key: str) -> BatchEngine:
        key = base_key(key)
        e = self._entries[key]
        if e.engine is not None:
            if getattr(e.engine, "alive", True):
                return e.engine
            log.warning("Local model %s stopped; starting it again", key)
            self._set(key, engine=None, state="unloaded", task=None)
        ok, reason = self.dependency(key)
        if not ok:
            raise RuntimeError(reason)
        if e.task is None or (e.task.done() and e.state == "error"):
            self._set(key, state="loading", progress=0.0, message="Preparing", error="")
            e.task = asyncio.create_task(self._run_load(key))
        return await asyncio.shield(e.task)

    async def _run_load(self, key: str) -> BatchEngine:
        e = self._entries[key]
        try:
            engine = await asyncio.get_running_loop().run_in_executor(self._load, self._load_blocking, key)
        except Exception as exc:  # surface to the UI instead of dying silently
            log.exception("Loading local model %s failed", key)
            self._set(key, state="error", error=str(exc)[:300], message="")
            raise
        return engine

    def _unload_others(self, keep: str) -> None:
        """Small GPU: free every other loaded model before loading `keep` (test copy, STT_ONE_MODEL=true)."""
        for k, e in self._entries.items():
            if k == keep or e.engine is None:
                continue
            eng = e.engine
            self._set(k, engine=None, state="unloaded", task=None, progress=0.0, message="")
            close = getattr(eng, "close", None)
            if callable(close):
                close()
            del eng
            log.info("Unloaded local model %s to make room for %s", k, keep)
        try:
            import gc
            gc.collect()
            import torch  # noqa: F401  (only if the app has it)
            torch.cuda.empty_cache()
        except Exception:
            pass

    def warm(self, key: str) -> None:
        """Start loading in the background (no-op if loaded/loading or deps missing)."""
        key = base_key(key)
        e = self._entries[key]
        if e.engine is not None or (e.task is not None and not e.task.done()):
            return
        if not self.dependency(key)[0]:
            return
        task = asyncio.ensure_future(self.ensure(key))
        task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)

    # ------------------------------------------------------------------ inference
    async def transcribe(self, key: str, audio: np.ndarray, language: str | None, final: bool = True,
                         context: str | None = None) -> str:
        engine = await self.ensure(key)
        fn = engine.transcribe
        if _accepts(fn, "final"):  # Whisper: preview vs final beam, optional context
            fn = functools.partial(fn, final=final, context=context)
        return await asyncio.get_running_loop().run_in_executor(self._infer, fn, audio, language)

    def shutdown(self) -> None:
        self._infer.shutdown(wait=False, cancel_futures=True)
        self._load.shutdown(wait=False, cancel_futures=True)


def _accepts(fn, name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
