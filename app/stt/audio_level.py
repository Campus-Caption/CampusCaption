"""Helps weak microphones: evens out quiet speech and tells the lecturer in plain words what is wrong.

Only a few running numbers are kept (levels in dB), never audio.
"""
from __future__ import annotations

import math

import numpy as np

from app.stt.types import FRAME_SECONDS

TARGET_DB = -24.0        # speech level the models are comfortable with
MAX_GAIN_DB = 24.0
NOTHING_AFTER_S = 8.0    # this long without any signal at all = the microphone is off
MIN_SPEECH_S = 2.0       # judge the speech level only after this much speech
SMOOTH = 0.03            # weight of a new frame: about one second of memory


def _db(x: np.ndarray) -> float:
    return 20 * math.log10(max(float(np.sqrt(np.mean(x ** 2))), 1e-6))


class AudioLevel:
    def __init__(self) -> None:
        self.speech_db: float | None = None
        self.noise_db: float | None = None
        self._speech_s = 0.0
        self._dead_s = 0.0
        self._clipped = 0.0   # share of recent speech frames that hit the maximum

    def observe(self, frame: np.ndarray, prob: float) -> None:
        """One frame as it came from the microphone, with its speech probability."""
        db = _db(frame)
        self._dead_s = self._dead_s + FRAME_SECONDS if db < -80 else 0.0
        if prob >= 0.5:
            self._speech_s += FRAME_SECONDS
            self.speech_db = db if self.speech_db is None else self.speech_db + SMOOTH * (db - self.speech_db)
            self._clipped += SMOOTH * (float(np.max(np.abs(frame)) >= 0.99) - self._clipped)
        elif prob < 0.2 and db > -80:
            self.noise_db = db if self.noise_db is None else self.noise_db + SMOOTH * (db - self.noise_db)

    def boost(self, audio: np.ndarray) -> np.ndarray:
        """Raise quiet speech to a normal level before recognition. Loud enough speech is left untouched."""
        if self.speech_db is None or self.speech_db >= TARGET_DB - 6:
            return audio
        gain = 10 ** (min(MAX_GAIN_DB, TARGET_DB - self.speech_db) / 20)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        return audio * min(gain, 0.99 / peak) if peak > 0 else audio

    def problem(self) -> str:
        """"" or one of: silent | clipping | quiet | noisy (the console explains it and what to do)."""
        if self._dead_s >= NOTHING_AFTER_S:
            return "silent"
        if self.speech_db is None or self._speech_s < MIN_SPEECH_S:
            return ""
        if self._clipped > 0.2:
            return "clipping"
        if self.speech_db < -45:
            return "quiet"
        if self.noise_db is not None and self.speech_db - self.noise_db < 10:
            return "noisy"
        return ""
