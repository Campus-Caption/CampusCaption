"""Speech models that run in their own Python environment, as a separate worker process (test copy only).

Cohere Transcribe 2.0 and Qwen3-ASR need newer PyTorch/transformers versions than the app, so they run in their
own environment (STT_WORKER_PYTHON_HF / STT_WORKER_PYTHON_QWEN) via Sarv's test kit (STT_WORKER_SCRIPT). The
worker loads the model once and answers one request per sentence piece over stdin/stdout.
"""
from __future__ import annotations

import json
import logging
import subprocess
import tempfile
import threading

import numpy as np

log = logging.getLogger("campuscaption.stt")


class WorkerEngine:
    def __init__(self, python: str, script: str, engine: str, repo: str, post: str, terms_file: str, label: str,
                 timeout_s: float = 900.0) -> None:
        self.label = label
        self._lock = threading.Lock()
        self._err = tempfile.TemporaryFile()  # the worker's messages, only used to explain a failed start
        self._p = subprocess.Popen([python, script, engine, repo, "--serve", post, terms_file],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._err)
        self._wait_for("@@READY", timeout_s)
        log.info("Loaded %s (worker pid %s)", label, self._p.pid)

    def _wait_for(self, prefix: str, timeout_s: float) -> str:
        result: list[str] = []

        def read() -> None:
            for raw in self._p.stdout:
                line = raw.decode("utf-8", "replace").rstrip("\n")
                if line.startswith(prefix):
                    result.append(line[len(prefix):].strip())
                    return
        t = threading.Thread(target=read, daemon=True)
        t.start()
        t.join(timeout_s)
        if not result:
            self.close()
            raise RuntimeError(f"{self.label}: the worker did not answer ({prefix}). {self._last_error()}".strip())
        return result[0]

    @property
    def alive(self) -> bool:
        return self._p.poll() is None

    def _last_error(self) -> str:
        try:
            self._err.seek(0)
            lines = [x.strip() for x in self._err.read()[-4000:].decode("utf-8", "replace").splitlines() if x.strip()]
            return lines[-1][:200] if lines else ""
        except Exception:
            return ""

    def transcribe(self, audio: np.ndarray, language: str | None, final: bool = True,
                   context: str | None = None) -> str:
        a = np.ascontiguousarray(audio, dtype="<f4")
        with self._lock:
            if self._p.poll() is not None:
                raise RuntimeError(f"{self.label}: the worker stopped")
            head = json.dumps({"n": int(a.size), "final": final, "context": context}) + "\n"
            self._p.stdin.write(head.encode() + a.tobytes())
            self._p.stdin.flush()
            out = json.loads(self._wait_for("@@RESULT", 120.0))
        if out.get("error"):
            log.warning("%s: %s", self.label, out["error"])
        return out.get("text", "")

    def close(self) -> None:
        try:
            self._p.kill()
        except Exception:
            pass
