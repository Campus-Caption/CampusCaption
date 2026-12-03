"""Shared constants and the per-session settings model."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

SAMPLE_RATE = 16_000   # every engine receives 16 kHz mono float32
FRAME = 512            # Silero VAD frame: 32 ms at 16 kHz
FRAME_SECONDS = FRAME / SAMPLE_RATE

LocalModel = Literal["nemotron", "parakeet", "whisper-turbo", "whisper-small", "voxtral"]
MAX_MICS_LIMIT = 8     # hard upper bound; STT_MAX_MICS picks the number a server offers (default 4)


class SessionSettings(BaseModel):
    """What the lecturer can switch while a session runs."""

    local_model: LocalModel = "parakeet"
    language: str = Field("auto", pattern=r"^(auto|[a-z]{2})$")
    polish: bool = False  # Claude cleans up punctuation on finished sentences
    # One optional name per microphone, e.g. ["Lecturer", ""]: a named mic always shows that name next to its
    # captions; an unnamed one ("") gets speaker detection, or is shown as "Mic N" when that is off.
    mic_labels: list[str] = Field(default_factory=list, max_length=MAX_MICS_LIMIT)
    # Unnamed microphones: tell the voices apart ("Speaker 1", "Speaker 2", ...) instead of "Mic N".
    diarize: bool = True

    @field_validator("mic_labels")
    @classmethod
    def _clean_labels(cls, names: list[str]) -> list[str]:
        return [" ".join(n.split())[:24] for n in names]

    def mic_label(self, mic: int) -> str:
        """The name given to microphone `mic` (1-based), or "" if it has none."""
        return self.mic_labels[mic - 1] if 0 < mic <= len(self.mic_labels) else ""

    @property
    def language_hint(self) -> str | None:
        return None if self.language == "auto" else self.language
