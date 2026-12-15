"""Where the sherpa-onnx models (Parakeet, Nemotron, speaker embeddings) run: NVIDIA GPU or CPU.

The GPU is used when the CUDA build of sherpa-onnx is installed (`pip install -r requirements-gpu.txt`, its version
ends in "+cuda...") and an NVIDIA driver is present. The plain build from PyPI is CPU-only: asking it for "cuda"
silently falls back to the CPU, so we decide up front and say which one is in use.
"""
from __future__ import annotations

import ctypes
import importlib.metadata
import logging
import os
import sys
import threading
from typing import Callable

log = logging.getLogger("campuscaption.stt")


def sherpa_cuda_build() -> bool:
    try:
        return "cuda" in importlib.metadata.version("sherpa-onnx")
    except importlib.metadata.PackageNotFoundError:
        return False


def nvidia_driver() -> bool:
    names = ("nvcuda.dll",) if sys.platform == "win32" else ("libcuda.so.1", "libcuda.so")
    for name in names:
        try:
            ctypes.CDLL(name)
            return True
        except OSError:
            continue
    return False


def probe(run: Callable[[], None], what: str, timeout: float | None = None) -> None:
    """Run one tiny inference in a daemon thread. A half-working CUDA install (mismatched cuDNN) can hang instead
    of raising, so no answer within `timeout` counts as a failure too."""
    if timeout is None:
        timeout = float(os.environ.get("STT_GPU_PROBE_TIMEOUT", "30"))
    result: dict = {}

    def target() -> None:
        try:
            run()
            result["ok"] = True
        except Exception as exc:  # noqa: BLE001 - reported to the caller below
            result["error"] = exc

    t = threading.Thread(target=target, name=f"{what}-gpu-probe", daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        raise TimeoutError(f"GPU test inference did not finish within {timeout:.0f} s")
    if "error" in result:
        raise result["error"]


def sherpa_provider(device: str) -> str:
    """`device` is STT_DEVICE (auto | cuda | cpu). Returns the onnxruntime provider name for sherpa-onnx."""
    if device == "cpu":
        return "cpu"
    build, driver = sherpa_cuda_build(), nvidia_driver()
    if build and driver:
        from app.stt.engines.whisper import _prepare_cuda_libs

        _prepare_cuda_libs()  # cuDNN / cuBLAS from the nvidia-* pip wheels
        return "cuda"
    if device == "cuda":
        why = "no NVIDIA driver found" if build else "the installed sherpa-onnx is the CPU build"
        raise RuntimeError(f"STT_DEVICE=cuda, but {why}. Install: pip install -r requirements-gpu.txt")
    return "cpu"
