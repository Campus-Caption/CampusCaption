"""Quick check: can the speech models use your NVIDIA GPU?   .venv\\Scripts\\python scripts\\check_gpu.py

Checks Parakeet / Nemotron (sherpa-onnx, needs requirements-gpu.txt) and Whisper (faster-whisper). If the Parakeet
model is already downloaded it also times one decode on the GPU and on the CPU. In a virtual machine the GPU is only
visible with PCIe passthrough or vGPU; `nvidia-smi` inside the VM must list it first.
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from app.stt.device import nvidia_driver, sherpa_cuda_build, sherpa_provider  # noqa: E402
from app.stt.engines.whisper import _cuda_available, _prepare_cuda_libs  # noqa: E402

print("== Parakeet / Nemotron (sherpa-onnx)")
print("NVIDIA driver found:", nvidia_driver())
print("sherpa-onnx CUDA build installed:", sherpa_cuda_build())
provider = sherpa_provider("auto")
print("Would run on:", "GPU" if provider == "cuda" else "CPU")
model = Path(os.environ.get("STT_MODEL_DIR", "./data/models")) / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
if model.is_dir():
    from app.stt.engines.parakeet import ParakeetEngine

    audio = (0.01 * np.random.default_rng(0).standard_normal(16000 * 8)).astype(np.float32)
    for p in (["cuda"] if provider == "cuda" else []) + ["cpu"]:
        try:
            eng = ParakeetEngine(model, max(1, min(8, os.cpu_count() or 2)), p, strict=True)
            eng.transcribe(audio, None)  # warm-up
            t0 = time.perf_counter()
            eng.transcribe(audio, None)
            print(f"Parakeet {p.upper()}: 8 s of audio decoded in {time.perf_counter() - t0:.3f} s")
        except Exception as exc:
            print(f"Parakeet {p.upper()} FAILED:", exc)
else:
    print("(Parakeet model not downloaded yet, skipping the speed test)")
if provider != "cuda":
    print("Fix (Linux): pip install -r requirements-gpu.txt and make sure nvidia-smi works.")

print("\n== Whisper (faster-whisper)")
_prepare_cuda_libs()
print("NVIDIA GPU seen by CTranslate2:", _cuda_available())
try:
    from faster_whisper import WhisperModel

    m = WhisperModel("tiny", device="cuda", compute_type="float16")
    list(m.transcribe(np.zeros(16000, dtype=np.float32))[0])
    print("GPU inference works. Whisper will use the GPU.")
except Exception as exc:
    print("GPU inference FAILED:", exc)
    print("Fix: pip install nvidia-cublas-cu12 nvidia-cudnn-cu12 and update your NVIDIA driver.")
