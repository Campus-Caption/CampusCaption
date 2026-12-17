"""The speech pipeline without a real model: segmenter, LocalAgreement, text clean-up, recognizer, Silero VAD."""
import asyncio
import wave
from pathlib import Path

import numpy as np
import pytest

from app.stt.recognizers import ChunkedRecognizer, LocalAgreement, clean
from app.stt.segmenter import Cut, Segmenter
from app.stt.types import FRAME
from app.stt.vad import SileroVad
from tests.fakes import FakeEngine, silence, speech

SPEECH = Path(__file__).parent / "data" / "speech_en.wav"


def run(seg: Segmenter, probs):
    events = []
    for p in probs:
        events += seg.push(np.full(FRAME, p, dtype=np.float32), p)
    return [type(e).__name__ for e in events], events


# ------------------------------------------------------------------ segmenter
def test_segmenter_cuts_sentences_on_silence_only():
    kinds, ev = run(Segmenter(), [0.0] * 10 + [0.9] * 20 + [0.0] * 8 + [0.9] * 20 + [0.0] * 30)
    assert kinds == ["Started", "Cut"]  # the short pause inside the sentence did not cut it
    assert ev[1].reason == "silence"


def test_segmenter_drops_clicks_and_splits_long_speech_at_a_pause():
    assert run(Segmenter(), [0.9] * 4 + [0.0] * 40)[0] == ["Started", "Dropped"]
    seg = Segmenter(max_utterance_s=6.0)
    kinds, ev = run(seg, [0.9] * 125 + [0.1] * 10 + [0.9] * 70)  # 4 s, 0.3 s pause, speech until the limit
    assert kinds == ["Started", "Cut", "Started"] and ev[1].reason == "max_length"
    assert 125 * FRAME <= len(ev[1].audio) <= 136 * FRAME  # cut inside the pause, not mid-word
    assert seg.in_speech and isinstance(seg.flush()[0], Cut)


# ------------------------------------------------------------------ LocalAgreement + clean-up
def test_agreement_commits_only_confirmed_words_and_never_rewrites_them():
    la = LocalAgreement()
    assert la.update("Das ist ein") == ("", "Das ist ein")
    assert la.update("Das ist ein Test") == ("Das ist ein", "Test")
    assert la.update("das ist, ein Test der Vorlesung") == ("Das ist ein Test", "der Vorlesung")


@pytest.mark.parametrize("raw,expected", [
    ("Untertitel der Amara.org-Community", ""),
    ("Thanks for watching!", ""),
    ("ja ja ja ja ja ja ja", "ja"),
    ("das ist gut das ist gut das ist gut das ist gut", "das ist gut"),
    ("sehr sehr gut", "sehr sehr gut"),
    ("Thank you. Danke schön!", "Thank you. Danke schön!"),
])
def test_clean_drops_hallucinations_and_loops(raw, expected):
    assert clean(raw) == expected


# ------------------------------------------------------------------ recognizer
class ThresholdVad:
    def prob(self, frame):
        return 0.9 if float(np.sqrt(np.mean(frame ** 2))) > 0.05 else 0.0


async def _stream(rec, audio, realtime=0.0):
    for i in range(0, len(audio), 1600):
        await rec.feed(audio[i:i + 1600])
        if realtime:
            await asyncio.sleep(realtime)


async def test_recognizer_emits_growing_partials_then_one_final():
    events, eng = [], FakeEngine()

    async def transcribe(a):
        return await asyncio.to_thread(eng.transcribe, a, None)

    rec = ChunkedRecognizer(events.append, transcribe, vad=ThresholdVad(), partial_interval=0.05)
    await rec.start()
    await _stream(rec, np.concatenate([silence(0.5), speech(4.0), silence(1.5)]), realtime=0.01)
    await rec.stop()
    partials = [e["committed"] for e in events if e["type"] == "partial"]
    assert partials and all(b.startswith(a) for a, b in zip(partials, partials[1:]))  # no flicker
    assert len([e for e in events if e["type"] == "final" and e["text"]]) == 1


async def test_slow_engine_never_piles_up_and_merges_the_backlog():
    in_flight, peak, calls, events = 0, 0, [], []

    async def transcribe(a):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        calls.append(len(a))
        await asyncio.sleep(0.3)
        in_flight -= 1
        return "hello world"

    rec = ChunkedRecognizer(events.append, transcribe, vad=ThresholdVad(), partial_interval=100)
    await rec.start()
    for _ in range(5):  # five short sentences while the engine is busy
        await _stream(rec, np.concatenate([speech(1.2), silence(1.0)]))
    await rec.stop()
    assert peak <= 2 and len(calls) < 5, "queued sentences must be decoded together"
    assert {e["utterance"] for e in events if e["type"] == "final"} == {1, 2, 3, 4, 5}


# ------------------------------------------------------------------ real Silero VAD (bundled)
def test_silero_ignores_noise_and_finds_real_speech():
    vad, rng = SileroVad(), np.random.default_rng(0)
    noise = rng.normal(0, 0.002, 16000).astype(np.float32)
    assert max(vad.prob(noise[i:i + FRAME]) for i in range(0, 16000 - FRAME, FRAME)) < 0.3
    if not SPEECH.exists():
        pytest.skip("tests/data/speech_en.wav missing")
    with wave.open(str(SPEECH)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
    x = np.concatenate([np.zeros(8000, np.float32), x, np.zeros(16000, np.float32)])
    vad, seg, cuts = SileroVad(), Segmenter(), []
    for i in range(0, len(x) // FRAME * FRAME, FRAME):
        cuts += [e for e in seg.push(x[i:i + FRAME], vad.prob(x[i:i + FRAME])) if isinstance(e, Cut)]
    assert cuts and sum(len(c.audio) for c in cuts) > 0.6 * (len(x) - 24000)
