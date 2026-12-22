"""Cohere Transcribe 2.0 (2B parameters) running locally through Hugging Face Transformers.

Made the fewest mistakes in our German lecture tests. Needs an NVIDIA GPU with about 5 GB of free memory. The weights
(~4.5 GB) are downloaded once into STT_MODEL_DIR/hf. Needs the optional Cohere lines in requirements.txt.
The model cannot detect the language: with "Detect automatically" it assumes German.
"""
from __future__ import annotations

import logging

import numpy as np

from app.stt.types import SAMPLE_RATE

log = logging.getLogger("campuscaption.stt")

REPO_ID = "CohereLabs/cohere-transcribe-2.0"
MIN_SAMPLES = int(0.4 * SAMPLE_RATE)
FALLBACK_LANGUAGE = "de"


def pick_device(requested: str, cuda_available: bool) -> str:
    """Like Voxtral: without a GPU, auto refuses instead of falling behind the speaker."""
    if requested == "cpu":
        return "cpu"
    if cuda_available:
        return "cuda"
    raise RuntimeError("Cohere Transcribe needs an NVIDIA GPU and the CUDA build of PyTorch. "
                       "Choose Parakeet or Nemotron on this computer.")


class CohereEngine:
    def __init__(self, device: str) -> None:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self.device = pick_device(device, torch.cuda.is_available())
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self._torch = torch
        self._processor = AutoProcessor.from_pretrained(REPO_ID)
        self._model = AutoModelForSpeechSeq2Seq.from_pretrained(REPO_ID, dtype=dtype)
        self._model.to(self.device).eval()
        log.info("Loaded Cohere Transcribe 2.0 (%s)", self.device)

    def transcribe(self, audio: np.ndarray, language: str | None, terms: list[str] | None = None) -> str:
        # `terms` is not used while decoding; TermFixer still corrects them afterwards.
        if len(audio) < MIN_SAMPLES:
            audio = np.pad(audio, (0, MIN_SAMPLES - len(audio)))
        inputs = self._processor.apply_transcription_request(audio.astype(np.float32, copy=False),
                                                             language=language or FALLBACK_LANGUAGE)
        inputs = inputs.to(self._model.device, dtype=self._model.dtype)
        with self._torch.no_grad():
            out = self._model.generate(**inputs, num_beams=1)
        return self._processor.decode(out, skip_special_tokens=True,
                                      audio_chunk_index=inputs["audio_chunk_index"])[0].strip()
