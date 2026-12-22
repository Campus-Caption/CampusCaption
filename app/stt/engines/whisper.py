"""Whisper via faster-whisper (CTranslate2): 99 languages, optional NVIDIA GPU."""
from __future__ import annotations

import ctypes
import glob
import importlib.util
import logging
import os
import sys
import threading

import numpy as np

from app.stt.types import SAMPLE_RATE

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # Windows: harmless, just noisy

log = logging.getLogger("campuscaption.stt")

MODEL_NAMES = {"whisper-turbo": "large-v3-turbo", "whisper-small": "small"}
MIN_SAMPLES = int(0.4 * SAMPLE_RATE)
WINDOW_S = {"whisper-turbo": 15}  # shortest window the model sees, see _transcribe_short; the small model needs all 30
MAX_SHORT_S = 25
GPU_PROBE_TIMEOUT_S = 30.0
_GPU_BROKEN: str | None = None  # set once the GPU probe failed or hung in this process


def _prepare_cuda_libs() -> None:
    """Make the CUDA libraries installed by `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12` findable.
    CTranslate2 needs cuBLAS and cuDNN; the pip wheels put them in site-packages/nvidia/*/bin (Windows)
    or lib (Linux), which are not on the library search path by default."""
    spec = importlib.util.find_spec("nvidia")
    if spec is None or not spec.submodule_search_locations:
        return
    for root in spec.submodule_search_locations:
        if sys.platform == "win32":
            for d in glob.glob(os.path.join(root, "*", "bin")):
                try:
                    os.add_dll_directory(d)
                except OSError:
                    pass
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
        else:
            for lib in glob.glob(os.path.join(root, "*", "lib", "lib*.so*")):
                try:
                    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def _cuda_available() -> bool:
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


class WhisperEngine:
    takes_terms = True

    def __init__(self, key: str, download_root: str, device: str, threads: int) -> None:
        from faster_whisper import WhisperModel

        _prepare_cuda_libs()
        name = MODEL_NAMES[key]
        want = device
        global _GPU_BROKEN
        if device == "auto":
            device = "cuda" if (_GPU_BROKEN is None and _cuda_available()) else "cpu"
        elif device == "cuda" and _GPU_BROKEN:
            raise RuntimeError(f"GPU failed earlier in this process ({_GPU_BROKEN}). Restart after fixing the CUDA install.")
        self.device = device
        self._window = WINDOW_S.get(key, 30)
        self._model = self._load(WhisperModel, name, device, threads, download_root)
        if device == "cuda":
            try:  # cuBLAS / cuDNN problems only show up on the first real inference, so test it now
                self._probe()
            except Exception as exc:
                _GPU_BROKEN = str(exc)  # a broken CUDA setup stays broken; later loads go straight to CPU
                if want == "cuda":
                    raise RuntimeError(f"GPU failed ({exc}). Install: pip install nvidia-cublas-cu12 nvidia-cudnn-cu12") from exc
                log.warning("GPU unavailable for Whisper (%s) - falling back to CPU. "
                            "Fix: pip install nvidia-cublas-cu12 nvidia-cudnn-cu12", exc)
                self.device = "cpu"
                self._model = None
                self._model = self._load(WhisperModel, name, "cpu", threads, download_root)
        self.label = f"Whisper {name} ({'GPU' if self.device == 'cuda' else 'CPU'})"
        log.info("Loaded %s", self.label)

    @staticmethod
    def _load(WhisperModel, name, device, threads, download_root):
        return WhisperModel(
            name,
            device=device,
            compute_type="float16" if device == "cuda" else "int8",
            cpu_threads=threads,
            download_root=download_root,
        )

    def _probe(self, timeout: float = GPU_PROBE_TIMEOUT_S) -> None:
        """One tiny GPU inference. A half-working CUDA install (e.g. mismatched cuDNN) can hang instead of
        raising, so the probe runs in a daemon thread and counts as failed if it does not answer in time."""
        model, result = self._model, {}

        def run() -> None:
            try:
                segments, _ = model.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), beam_size=1, language="en",
                                               without_timestamps=True)
                list(segments)
                result["ok"] = True
            except Exception as exc:  # noqa: BLE001 - reported to the caller below
                result["error"] = exc

        t = threading.Thread(target=run, name="whisper-gpu-probe", daemon=True)
        t.start()
        t.join(timeout)
        if t.is_alive():
            raise TimeoutError(f"GPU test inference did not finish within {timeout:.0f} s")
        if "error" in result:
            raise result["error"]

    def transcribe(self, audio: np.ndarray, language: str | None, terms: list[str] | None = None) -> str:
        if len(audio) < MIN_SAMPLES:
            audio = np.pad(audio, (0, MIN_SAMPLES - len(audio)))
        audio = audio.astype(np.float32, copy=False)
        hint = ", ".join(terms) if terms else None
        if language and len(audio) <= MAX_SHORT_S * SAMPLE_RATE:
            return self._transcribe_short(audio, language, hint)
        segments, _ = self._model.transcribe(
            audio,
            language=language,
            beam_size=1,
            temperature=0.0,
            condition_on_previous_text=False,
            without_timestamps=True,
            vad_filter=False,  # we already cut on speech
            hotwords=hint,
        )
        return " ".join(s.text.strip() for s in segments if s.no_speech_prob < 0.6).strip()

    def _transcribe_short(self, audio: np.ndarray, language: str, hint: str | None) -> str:
        """The same decode on a shorter window. Whisper normally pads everything to 30 s, and that padding costs
        three quarters of the time for a 4 s sentence. Measured on nine speakers: 15 s is 2.3 times faster at
        the same accuracy; 10 s and less makes clearly more mistakes."""
        from faster_whisper.audio import pad_or_trim
        from faster_whisper.tokenizer import Tokenizer
        from faster_whisper.transcribe import get_suppressed_tokens

        m = self._model
        tok = Tokenizer(m.hf_tokenizer, m.model.is_multilingual, task="transcribe", language=language)
        seconds = len(audio) / SAMPLE_RATE
        features = pad_or_trim(m.feature_extractor(audio), int(max(self._window, seconds + 5)) * 100)
        prompt = m.get_prompt(tok, [], without_timestamps=True, hotwords=hint)
        result = m.model.generate(
            m.encode(features), [prompt], beam_size=1, suppress_tokens=get_suppressed_tokens(tok, [-1]),
            max_length=min(m.max_length, len(prompt) + 30 + int(12 * seconds)),  # nobody speaks faster: stops loops
            return_no_speech_prob=True,
        )[0]
        return tok.decode(result.sequences_ids[0]).strip() if result.no_speech_prob < 0.6 else ""
