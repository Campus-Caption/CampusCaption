"""Pause handling (sarv-test branch): smart ending and join-and-fix. Both are off by default."""
import asyncio

import numpy as np
import pytest

from app.stt.recognizers import ChunkedRecognizer, looks_finished
from app.stt.segmenter import Cut, Segmenter
from app.stt.types import FRAME
from tests.fakes import silence, speech


class ThresholdVad:
    def prob(self, frame):
        return 0.9 if float(np.sqrt(np.mean(frame ** 2))) > 0.05 else 0.0


async def _stream(rec, audio, chunk=1600, realtime=0.01):
    for i in range(0, len(audio), chunk):
        await rec.feed(audio[i:i + chunk])
        await asyncio.sleep(realtime)


def _finals(events):
    return [e for e in events if e["type"] == "final" and e["text"]]


# ------------------------------------------------------------------ the "does it look finished?" rule
@pytest.mark.parametrize("text,done", [
    ("Das ist das Ergebnis.", True),
    ("Kommt das in die Prüfung?", True),
    ("Die Ausgabe wird mit der Softmax-Funktion", False),   # no full stop
    ("und vergleichen Batch Size, Learning Rate und", False),
    ("Wir rechnen das mit der.", False),                    # full stop, but ends on a joining word
    ("Also, kurz zusammengefasst:", False),
    ("Moment...", False),
    ("", True),
])
def test_looks_finished(text, done):
    assert looks_finished(text) is done


# ------------------------------------------------------------------ segmenter
def _frames(audio):
    return [audio[i:i + FRAME] for i in range(0, len(audio) // FRAME * FRAME, FRAME)]


def _cuts(seg, audio, vad=ThresholdVad()):
    out = []
    for f in _frames(audio):
        out += [e for e in seg.push(f, vad.prob(f)) if isinstance(e, Cut)]
    return out


def test_segmenter_without_check_is_unchanged():
    audio = np.concatenate([speech(2.0), silence(0.8), speech(1.0), silence(1.5)])
    assert len(_cuts(Segmenter(end_ms=640), audio)) == 2


def test_segmenter_waits_while_the_sentence_is_unfinished():
    audio = np.concatenate([speech(2.0), silence(0.8), speech(1.0), silence(1.5)])
    seg = Segmenter(end_ms=640, max_end_ms=1200, may_end=lambda voiced: False)
    assert len(_cuts(seg, audio)) == 1          # the 0.8 s breath no longer cuts the sentence
    seg = Segmenter(end_ms=640, max_end_ms=1200, may_end=lambda voiced: True)
    assert len(_cuts(seg, audio)) == 2          # a finished-looking sentence still ends at 640 ms


def test_segmenter_ends_anyway_after_the_longest_wait():
    audio = np.concatenate([speech(2.0), silence(1.4), speech(1.0), silence(1.5)])
    seg = Segmenter(end_ms=640, max_end_ms=1200, may_end=lambda voiced: False)
    assert len(_cuts(seg, audio)) == 2


# ------------------------------------------------------------------ recognizer: smart ending
async def _run(audio, text, **kw):
    events = []

    async def transcribe(a):
        return text

    rec = ChunkedRecognizer(events.append, transcribe, vad=ThresholdVad(), partial_interval=0.05, **kw)
    await rec.start()
    await _stream(rec, audio)
    await rec.stop()
    return events, rec


async def test_smart_ending_keeps_a_sentence_together_over_a_breath():
    audio = np.concatenate([speech(2.0), silence(0.8), speech(1.5), silence(2.0)])
    fixed, _ = await _run(audio, "Wir rechnen das mit der")
    smart, rec = await _run(audio, "Wir rechnen das mit der", endpoint_mode="smart")
    assert len(_finals(fixed)) == 2
    assert len(_finals(smart)) == 1
    assert rec.stats()["smart_waits"] >= 1


async def test_smart_ending_still_ends_finished_sentences_fast():
    audio = np.concatenate([speech(2.0), silence(0.8), speech(1.5), silence(2.0)])
    smart, _ = await _run(audio, "Das ist das Ergebnis.", endpoint_mode="smart")
    assert len(_finals(smart)) == 2


# ------------------------------------------------------------------ recognizer: join and fix
def _by_length(a):
    secs = len(a) / 16000
    if secs > 3.0:
        return "Erster Teil und zweiter Teil."
    return "Erster Teil" if secs >= 1.8 else "zweiter Teil"


async def _run_join(audio, **kw):
    events = []

    async def transcribe(a):
        return _by_length(a)

    rec = ChunkedRecognizer(events.append, transcribe, vad=ThresholdVad(), partial_interval=100, **kw)
    await rec.start()
    await _stream(rec, audio)
    await rec.stop()
    return events, rec


async def test_join_fixes_the_line_before_a_short_piece():
    audio = np.concatenate([speech(2.0), silence(0.8), speech(1.0), silence(1.5)])
    events, rec = await _run_join(audio, join_pieces=True)
    revises = [e for e in events if e["type"] == "revise"]
    assert [e["text"] for e in _finals(events)] == ["Erster Teil"]
    assert len(revises) == 1 and revises[0]["utterance"] == 1
    assert revises[0]["text"] == "Erster Teil und zweiter Teil."
    assert any(e["type"] == "final" and e["utterance"] == 2 and e["text"] == "" for e in events)
    assert rec.stats()["joined"] == 1


async def test_join_leaves_lines_apart_after_a_long_pause():
    audio = np.concatenate([speech(2.0), silence(2.0), speech(1.0), silence(1.5)])
    events, _ = await _run_join(audio, join_pieces=True)
    assert not [e for e in events if e["type"] == "revise"]
    assert [e["text"] for e in _finals(events)] == ["Erster Teil", "zweiter Teil"]


async def test_join_is_off_by_default():
    audio = np.concatenate([speech(2.0), silence(0.8), speech(1.0), silence(1.5)])
    events, _ = await _run_join(audio)
    assert not [e for e in events if e["type"] == "revise"]


# ------------------------------------------------------------------ session: a revised line reaches the screen
def test_session_applies_a_revised_line():
    from app.core.config import get_settings
    from app.stt.manager import SessionManager
    from app.stt.types import SessionSettings

    mgr = SessionManager(get_settings())
    session = mgr.create(SessionSettings(local_model="whisper-turbo", language="de"))
    sub = session.subscribe()
    ch = session.channel(1)
    session._on_event({"type": "final", "utterance": 1, "text": "Erster Teil", "start": 0.0, "end": 2.0,
                       "latency": 0.1}, ch, 1)
    session._on_event({"type": "revise", "utterance": 1, "text": "Erster Teil und zweiter Teil.", "end": 4.0}, ch, 1)
    assert [u.text for u in session.history] == ["Erster Teil und zweiter Teil."]
    sent = list(sub._queue)
    assert sent[-1]["type"] == "revise" and sent[-1]["text"] == "Erster Teil und zweiter Teil."
