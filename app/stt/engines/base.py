"""Interface for engines that transcribe one finished audio buffer (the local models)."""
from __future__ import annotations

from typing import Protocol

import numpy as np


class BatchEngine(Protocol):
    label: str
    # Optional: engines that can decode several buffers in one call (Parakeet on a GPU) set `batching = True`
    # and implement `transcribe_many(audios, language) -> list[str]`; see app/stt/scheduler.py.

    def transcribe(self, audio: np.ndarray, language: str | None) -> str:
        """Blocking. audio: float32 mono 16 kHz. Returns plain text (empty string for no speech)."""
        ...
