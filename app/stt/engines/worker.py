"""Runs Whisper (and Cohere) in a process of its own, so a graphics card failure cannot take the captions down.

When the driver resets or memory runs out, every further GPU call in that process fails ("CUDA failed with error
unknown error"); only a new process gets the card back. So the server talks to a child process: if it reports a GPU
error, dies or hangs, a new one is started and the same audio is sent again. If the card does not come back, the new
process uses the CPU. Audio only travels through a pipe in memory.
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import time

import numpy as np

log = logging.getLogger("campuscaption.stt")

LOAD_TIMEOUT_S = 1800   # the first start may download the model
ANSWER_TIMEOUT_S = 60
_GPU_ERRORS = ("cuda", "cublas", "cudnn", "out of memory", "gpu")


class GpuFailure(Exception):
    pass


def _whisper(key: str, root: str, device: str, threads: int):
    from app.stt.engines.whisper import WhisperEngine

    return WhisperEngine(key, root, device, threads)


def cohere(key: str, root: str, device: str, threads: int):
    from app.stt.engines.cohere import CohereEngine

    return CohereEngine(device)


def _serve(pipe, build, args) -> None:
    """The child process: load the model, then answer one request after the other."""
    logging.basicConfig(level=logging.WARNING)
    try:
        engine = build(*args)
        pipe.send((True, getattr(engine, "device", "cpu")))
    except Exception as exc:  # noqa: BLE001 - reported to the server
        pipe.send((False, str(exc)))
        return
    while True:
        try:
            request = pipe.recv()
        except (EOFError, OSError, KeyboardInterrupt):
            return  # the server stopped
        try:
            pipe.send((True, engine.transcribe(*request)))
        except Exception as exc:  # noqa: BLE001
            pipe.send((False, str(exc)))


class WorkerEngine:
    takes_terms = True

    def __init__(self, key: str, root: str, device: str, threads: int, build=_whisper) -> None:
        self._build, self._args, self._device = build, (key, root, threads), device
        self._closed = False
        self._start(device)

    def _start(self, device: str) -> None:
        key, root, threads = self._args
        ctx = mp.get_context("spawn")
        self._pipe, child = ctx.Pipe()
        self._proc = ctx.Process(target=_serve, args=(child, self._build, (key, root, device, threads)),
                                 name="campuscaption-model", daemon=True)
        self._proc.start()
        child.close()
        ok, value = self._answer(LOAD_TIMEOUT_S)
        if not ok:
            self._stop()
            raise RuntimeError(value)
        self.device = value

    def _answer(self, timeout: float) -> tuple[bool, object]:
        try:
            if not self._pipe.poll(timeout):
                raise GpuFailure(f"no answer within {timeout:.0f} s")
            return self._pipe.recv()
        except (EOFError, OSError) as exc:
            raise GpuFailure("the model process stopped") from exc

    def _ask(self, request: tuple) -> str:
        try:
            self._pipe.send(request)
        except OSError as exc:
            raise GpuFailure("the model process stopped") from exc
        ok, value = self._answer(ANSWER_TIMEOUT_S)
        if ok:
            return value
        if any(word in str(value).lower() for word in _GPU_ERRORS):
            raise GpuFailure(value)
        raise RuntimeError(value)

    def transcribe(self, audio: np.ndarray, language: str | None, terms: list[str] | None = None) -> str:
        request = (audio, language, terms)
        try:
            return self._ask(request)
        except GpuFailure as exc:
            if self._closed:
                raise RuntimeError("The server is stopping.") from exc
            log.warning("Speech model failed (%s), restarting it", exc)
        for device in (self._device, "cpu"):
            try:
                self._stop()
                time.sleep(1.0 if device != "cpu" else 0)  # a driver reset takes a moment
                self._start(device)
                result = self._ask(request)
                log.warning("Speech model is back, running on %s", self.device)
                return result
            except (GpuFailure, RuntimeError) as exc:
                log.warning("Speech model did not come back on %s: %s", device, exc)
        raise RuntimeError("The speech model could not be restarted.")

    def close(self) -> None:
        self._closed = True
        self._stop()

    def _stop(self) -> None:
        self._pipe.close()
        if self._proc.is_alive():
            self._proc.terminate()
        self._proc.join(5)
