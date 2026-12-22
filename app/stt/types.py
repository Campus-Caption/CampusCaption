"""Shared constants and the per-session settings model."""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.stt.terms import MAX_TERM_CHARS, MAX_TERMS

SAMPLE_RATE = 16_000   # every engine receives 16 kHz mono float32
FRAME = 512            # Silero VAD frame: 32 ms at 16 kHz
FRAME_SECONDS = FRAME / SAMPLE_RATE

LocalModel = Literal["nemotron", "parakeet", "whisper-turbo", "whisper-small", "voxtral", "cohere"]


class SessionSettings(BaseModel):
    """What the lecturer can switch while a session runs."""

    local_model: LocalModel = "parakeet"
    language: str = Field("auto", pattern=r"^(auto|[a-z]{2})$")
    # Shown next to captions once a second microphone is used: [mic 1 label, mic 2 label]
    speakers: list[str] = Field(default_factory=lambda: ["Lecturer", "Audience"], min_length=2, max_length=2)

    # Technical terms of this lecture (from the slides or typed in), so they are spelled right
    terms: list[str] = Field(default_factory=list)

    @field_validator("terms")
    @classmethod
    def _clean_terms(cls, terms: list[str]) -> list[str]:
        plain = (" ".join(re.sub(r"[^\w\s.+#-]", " ", t).split())[:MAX_TERM_CHARS] for t in terms)
        return list(dict.fromkeys(t for t in plain if len(t) >= 2))[:MAX_TERMS]

    @field_validator("speakers")
    @classmethod
    def _clean_speakers(cls, names: list[str]) -> list[str]:
        defaults = ("Lecturer", "Audience")
        return [(" ".join(n.split())[:24] or defaults[i]) for i, n in enumerate(names)]

    @property
    def language_hint(self) -> str | None:
        return None if self.language == "auto" else self.language
