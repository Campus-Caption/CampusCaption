"""Caption latency: previews and finished sentences take separate paths, timing is configurable and measured."""
import asyncio

import numpy as np
import pytest

from app.stt.recognizers import ChunkedRecognizer
from app.stt.segmenter import Cut, Segmenter
from app.stt.types import FRAME
from tests.fakes import FakeEngine, silence, speech


class ThresholdVad:
    def prob(self, frame):
        return 0.9 if float(np.sqrt(np.mean(frame ** 2))) > 0.05 else 0.0


async def _stream(rec, audio, chunk=640, realtime=0.005):
    for i in range(0, len(audio), chunk):
        await rec.feed(audio[i:i + chunk])
        await asyncio.sleep(realtime)


@pytest.mark.asyncio
async def test_previews_and_finals_use_their_own_callables():
    eng, kinds = FakeEngine(), []

    async def final(a):
        kinds.append("final")
        return await asyncio.to_thread(eng.transcribe, a, None)

    async def preview(a):
        kinds.append("partial")
        return await asyncio.to_thread(eng.transcribe, a, None)

    events = []
    rec = ChunkedRecognizer(events.append, final, preview=preview, vad=ThresholdVad(), partial_interval=0.05)
    await rec.start()
    await _stream(rec, np.concatenate([silence(0.3), speech(3.0), silence(1.0)]))
    await rec.stop()
    assert kinds.count("final") == 1
    assert kinds.count("partial") >= 2
    st = rec.stats()
    assert st["avg_first_words"] is not None and st["avg_partial_latency"] is not None
    assert st["avg_final_latency"] is not None


@pytest.mark.asyncio
async def test_preview_still_waiting_when_sentence_ends_is_cancelled():
    gate = asyncio.Event()
    cancelled = []

    async def final(a):
        return "Fertig."

    async def preview(a):
        try:
            await gate.wait()  # the model queue is busy: this preview never gets its turn
        except asyncio.CancelledError:
            cancelled.append(True)
            raise
        return "nie"

    events = []
    rec = ChunkedRecognizer(events.append, final, preview=preview, vad=ThresholdVad(), partial_interval=0.05)
    await rec.start()
    await _stream(rec, np.concatenate([speech(1.5), silence(1.0)]))
    await rec.stop()
    assert cancelled, "the preview of a finished sentence must be cancelled"
    assert [e["text"] for e in events if e["type"] == "final"] == ["Fertig."]
    assert not [e for e in events if e["type"] == "partial"]


@pytest.mark.asyncio
async def test_no_preview_starts_while_the_speaker_pauses():
    starts = []

    async def final(a):
        return "Fertig."

    async def preview(a):
        starts.append(len(a) / 16000)
        return "wort " * int(len(a) / 16000 * 3)

    rec = ChunkedRecognizer([].append, final, preview=preview, vad=ThresholdVad(), partial_interval=0.05,
                            endpoint_ms=1500)  # long endpoint: the pause does not end the sentence
    await rec.start()
    await _stream(rec, speech(1.5))
    n_speaking = len(starts)
    await _stream(rec, silence(1.0))       # a pause inside the sentence: nothing new to show
    assert len(starts) == n_speaking, "previews must not start during a pause"
    await _stream(rec, speech(1.0))
    assert len(starts) > n_speaking, "previews resume when the speaker goes on"
    await rec.stop()


def _frames_until_cut(seg: Segmenter) -> int:
    for _ in range(20):
        seg.push(np.full(FRAME, 0.3, np.float32), 0.9)
    for n in range(1, 100):
        if any(isinstance(ev, Cut) for ev in seg.push(np.zeros(FRAME, np.float32), 0.0)):
            return n
    raise AssertionError("no cut")


def test_endpoint_is_configurable():
    assert _frames_until_cut(Segmenter(end_ms=480)) == 15   # 15 x 32 ms
    assert _frames_until_cut(Segmenter(end_ms=640)) == 20


def test_session_uses_configured_timing(monkeypatch):
    from app.core.config import Settings
    from app.stt.manager import SessionManager

    cfg = Settings(stt_partial_interval=0.2, stt_partial_min_s=0.5, stt_endpoint_ms=320, _env_file=None)
    mgr = SessionManager(cfg)
    s = mgr.create(None)

    async def build():
        return await s._build(s.channel(1))

    rec = asyncio.run(build())
    assert rec._interval == 0.2 and rec._partial_min == 0.5
    assert rec._seg._end_frames == 10
    mgr.models.shutdown()
