"""Test doubles for the speech models."""
import numpy as np

SENTENCE = "das ist ein kurzer test der live untertitel für die vorlesung".split()


class FakeEngine:
    """Pretends to recognise speech: reveals ~3 words per second of audio, like a real growing hypothesis."""

    label = "fake"

    def __init__(self, delay: float = 0.0):
        self.delay = delay
        self.calls = 0
        self.language = None

    def transcribe(self, audio: np.ndarray, language) -> str:
        import time

        self.calls += 1
        self.language = language
        if self.delay:
            time.sleep(self.delay)
        n = max(1, int(len(audio) / 16000 * 3))
        words = (SENTENCE * 5)[:n]
        return " ".join(words).capitalize() + ("." if n >= len(SENTENCE) else "")


def speech(seconds: float, amp: float = 0.3, sr: int = 16000, hz: float = 220) -> np.ndarray:
    """A tone that the VAD stand-ins take for speech. `hz` stands for the voice (see FakeSpeakerModel)."""
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * hz * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)


def fake_voiceprint(audio: np.ndarray) -> np.ndarray | None:
    """Deterministic stand-in for a speaker embedding: the tone's pitch decides the "voice"."""
    if len(audio) < 8000:
        return None
    spectrum = np.abs(np.fft.rfft(audio))
    hz = int(np.argmax(spectrum)) * 16000 / len(audio)
    v = np.random.default_rng(int(round(hz / 10))).standard_normal(64).astype(np.float32)
    return v / np.linalg.norm(v)


class FakeSpeakerModel:
    """Replaces SessionManager.speakers: always ready, no model file."""

    state = "ready"
    ready = True

    def __init__(self):
        self.calls = 0

    def status(self):
        return {"state": "ready", "available": True, "reason": ""}

    def warm(self):
        pass

    def shutdown(self):
        pass

    async def embed(self, audio):
        self.calls += 1
        return fake_voiceprint(audio)


def silence(seconds: float, sr: int = 16000) -> np.ndarray:
    return np.zeros(int(seconds * sr), dtype=np.float32)


def pcm16(x: np.ndarray) -> bytes:
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
