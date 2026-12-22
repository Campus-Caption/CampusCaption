"""Turns a 16 kHz audio stream into caption events.

ChunkedRecognizer runs the local models: VAD cuts utterances; while someone speaks the growing buffer is
re-decoded (at most one decode in flight, so the work can never pile up) and LocalAgreement keeps the shown
words stable. Audio never leaves this computer.

Events handed to `emit` (plain dicts):
  {"type": "partial", "utterance": n, "committed": str, "tentative": str}
  {"type": "final",   "utterance": n, "text": str, "start": s, "end": s, "latency": s}   (text "" = discard)
  {"type": "revise",  "utterance": n, "text": str, "end": s}   (join mode: an earlier line, re-read with what followed)
  {"type": "error",   "message": str}
"""
from __future__ import annotations

import abc
import asyncio
import inspect
import logging
import re
import time
from typing import Awaitable, Callable

import numpy as np

from app.stt.agreement import LocalAgreement
from app.stt.segmenter import Cut, Dropped, Segmenter, Started
from app.stt.textfilter import clean
from app.stt.types import FRAME, SAMPLE_RATE
from app.stt.vad import make_vad

log = logging.getLogger("campuscaption.stt")

# Words a German sentence rarely ends on: after them a pause is a breath, not the end of the sentence.
CONTINUES = frozenset("""
der die das den dem des ein eine einen einem einer eines kein keine keinen keinem keiner
und oder aber sondern denn sowie bzw also weil dass ob wenn als wie wobei damit sodass
mit von zu zur zum für auf an am in im bei beim nach aus über unter vor hinter neben zwischen durch
gegen ohne um bis seit während wegen trotz pro je ins vom
ist sind war wird werden hat haben kann können muss müssen soll sollen wir ich sie es er man
sehr noch auch nur nicht so dann dieser diese dieses diesen diesem
""".split())
_END = (".", "?", "!")


def looks_finished(text: str) -> bool:
    """True when the live text reads like a complete sentence: ends with . ? ! and not on a joining word."""
    t = text.strip().rstrip('"\'»“”)')
    if not t:
        return True  # nothing recognised: nothing to wait for
    if not t.endswith(_END) or t.endswith("..."):
        return False
    words = re.findall(r"[\wäöüßÄÖÜ-]+", t.lower())
    return not words or words[-1] not in CONTINUES


EmitFn = Callable[[dict], None]
Transcribe = Callable[[np.ndarray], Awaitable[str]]


class Recognizer(abc.ABC):
    def __init__(self, emit: EmitFn) -> None:
        self._emit = emit
        self.samples = 0  # total samples received, doubles as the stream clock

    @property
    def clock(self) -> float:
        return self.samples / SAMPLE_RATE

    @abc.abstractmethod
    async def start(self) -> None: ...

    @abc.abstractmethod
    async def feed(self, pcm: np.ndarray) -> None: ...

    @abc.abstractmethod
    async def stop(self, flush: bool = True) -> None: ...

    def stats(self) -> dict:
        return {}


# ====================================================================== local
class ChunkedRecognizer(Recognizer):
    def __init__(
        self,
        emit: EmitFn,
        transcribe: Transcribe,
        *,
        vad=None,
        partial_interval: float = 0.6,
        partial_min_s: float = 0.7,
        max_utterance_s: float = 12.0,
        segmenter_opts: dict | None = None,
        latency_log: bool = False,
        endpoint_mode: str = "fixed",
        smart_max_ms: int = 1200,
        join_pieces: bool = False,
        join_pause_s: float = 1.2,
        join_max_s: float = 15.0,
    ) -> None:
        super().__init__(emit)
        self._transcribe = transcribe
        try:  # engines that know preview vs final (Whisper) get the flag; simple test functions do not
            self._knows_final = "final" in inspect.signature(transcribe).parameters
        except (TypeError, ValueError):
            self._knows_final = False
        self._latency_log = latency_log
        self._last_text = ""
        self._vad = vad or make_vad()
        opts = dict(segmenter_opts or {})
        self._smart = endpoint_mode == "smart"
        if self._smart:  # "smart ending": a pause only ends the sentence when the live text looks finished
            opts.update(max_end_ms=smart_max_ms, may_end=self._may_end)
        self._seg = Segmenter(max_utterance_s=max_utterance_s, **opts)
        # silence the segmenter keeps around a sentence (pre-roll before, tail after): to estimate real pauses
        self._pad_s = (opts.get("preroll_ms", 320) + opts.get("tail_ms", 192)) / 1000
        self._preview: tuple[int, float, str] = (0, 0.0, "")  # (utterance, seconds of audio it covered, text)
        self._join = join_pieces
        self._join_pause_s, self._join_max_s = join_pause_s, join_max_s
        self._prev: dict | None = None  # join mode: the last finished line, its audio and the text before it
        self.n_joined = 0
        self.n_smart_waits = 0
        self._interval, self._partial_min = partial_interval, partial_min_s
        self._tail = np.zeros(0, dtype=np.float32)
        self._utt = 0
        self._agree = LocalAgreement()
        self._last_emitted: tuple[str, str] | None = None
        self._partial_task: asyncio.Task | None = None
        self._partial_done_at = 0.0
        self._partial_cost = 0.0
        self._last_partial_dur = 0.0
        self._finals: asyncio.Queue = asyncio.Queue()
        self._worker: asyncio.Task | None = None
        self._n_final = 0
        self._lat_sum = 0.0

    async def start(self) -> None:
        self._worker = asyncio.create_task(self._final_loop())

    async def feed(self, pcm: np.ndarray) -> None:
        self.samples += len(pcm)
        buf = np.concatenate([self._tail, pcm]) if self._tail.size else pcm
        n = len(buf) // FRAME * FRAME
        for i in range(0, n, FRAME):
            frame = buf[i:i + FRAME].copy()
            for ev in self._seg.push(frame, self._vad.prob(frame)):
                self._on_segment(ev)
        self._tail = buf[n:].copy()
        self._maybe_partial()

    async def stop(self, flush: bool = True) -> None:
        if flush:
            for ev in self._seg.flush():
                self._on_segment(ev)
            try:
                await asyncio.wait_for(self._finals.join(), 30)
            except asyncio.TimeoutError:
                log.warning("Timed out flushing the last utterance")
        for task in (self._partial_task, self._worker):
            if task and not task.done():
                task.cancel()

    def stats(self) -> dict:
        return {
            "utterances": self._n_final,
            "avg_final_latency": round(self._lat_sum / self._n_final, 2) if self._n_final else None,
            "partial_decode_s": round(self._partial_cost, 2),
            "backlog": self._finals.qsize(),
            "joined": self.n_joined,
            "smart_waits": self.n_smart_waits,
        }

    # ------------------------------------------------------------------ segments
    def _on_segment(self, ev) -> None:
        if isinstance(ev, Started):
            self._utt += 1
            self._agree = LocalAgreement()
            self._last_emitted = None
            self._last_partial_dur = 0.0
        elif isinstance(ev, Cut):
            self._finals.put_nowait((self._utt, ev, time.monotonic()))
        elif isinstance(ev, Dropped):
            self._emit({"type": "final", "utterance": self._utt, "text": "", "start": 0.0, "end": 0.0, "latency": 0.0})

    def _maybe_partial(self) -> None:
        if self._partial_task and not self._partial_task.done():
            return  # never more than one partial decode in flight
        if not self._seg.in_speech or self._finals.qsize() >= 2:
            return  # a finished sentence is waiting: it has priority over previews
        dur = self._seg.duration
        # smart ending: right after the speaker pauses, read the sentence up to its last word once more, so the
        # "does it look finished?" check sees all words (it is asked when the pause reaches STT_END_SILENCE_MS)
        urgent = (self._smart and self._seg.silence >= 0.15
                  and not (self._preview[0] == self._utt and self._preview[1] >= self._seg.voiced_until - 0.05))
        if not urgent:
            if dur < self._partial_min or dur - self._last_partial_dur < 0.4:
                return
            # adaptive cadence: decoding may use at most ~2/3 of the time, so slow machines degrade gracefully
            if time.monotonic() - self._partial_done_at < max(self._interval, 1.5 * self._partial_cost):
                return
        audio = self._seg.snapshot()
        if audio is None:
            return
        self._last_partial_dur = dur
        self._partial_task = asyncio.create_task(self._run_partial(self._utt, audio))

    async def _run_partial(self, utt: int, audio: np.ndarray) -> None:
        t0 = time.monotonic()
        try:
            text = clean(await self._call(audio, final=False))
        except Exception:
            log.exception("Partial decode failed")
            text = ""
        finally:
            self._partial_cost = time.monotonic() - t0
            self._partial_done_at = time.monotonic()
        if utt == self._utt:
            self._preview = (utt, len(audio) / SAMPLE_RATE, text)
        if utt != self._utt or not self._seg.in_speech or not text:
            return  # stale: the sentence already ended, the final result will replace it
        pair = self._agree.update(text)
        if pair != self._last_emitted:
            self._last_emitted = pair
            self._emit({"type": "partial", "utterance": utt, "committed": pair[0], "tentative": pair[1]})

    def _may_end(self, voiced_until: float) -> bool:
        """Segmenter asks (smart ending): may the pause end this sentence now?"""
        utt, covered, text = self._preview
        if utt != self._utt or covered < voiced_until - 0.05:
            ok = False  # the newest preview does not contain the last words yet: wait for it
        else:
            ok = looks_finished(text)
        if not ok and self._seg.at_end_threshold:
            self.n_smart_waits += 1  # counted once per pause: the moment the fixed rule would have ended it
        return ok

    async def _call(self, audio: np.ndarray, final: bool, context: str | None = None, use_last: bool = True) -> str:
        if self._knows_final:
            ctx = context if not use_last else (self._last_text or None)
            return await self._transcribe(audio, final=final, context=ctx)
        return await self._transcribe(audio)

    def _join_target(self, cut) -> dict | None:
        """Join mode: should this piece be read together with the line before it?"""
        p = self._prev
        if not self._join or p is None:
            return None
        pause = (cut.start - p["end"]) / SAMPLE_RATE + self._pad_s
        dur = len(cut.audio) / SAMPLE_RATE
        if pause > self._join_pause_s or (len(p["audio"]) / SAMPLE_RATE + dur) > self._join_max_s:
            return None
        # short piece, or the line before it does not look finished: likely one sentence cut at a breath
        if dur <= 2.5 or not looks_finished(p["text"]):
            return p
        return None

    async def _final_loop(self) -> None:
        while True:
            utt, cut, t_cut = await self._finals.get()
            batch = [(utt, cut, t_cut)]
            # Catching up: Whisper-style models cost about the same for 3 s as for 25 s of audio, so when
            # sentences queue up (slow CPU), decode the waiting ones together instead of one by one.
            total = len(cut.audio)
            while not self._finals.empty() and total < 22 * SAMPLE_RATE:
                nxt = self._finals.get_nowait()
                batch.append(nxt)
                total += len(nxt[1].audio)
            audio = cut.audio if len(batch) == 1 else np.concatenate(
                [np.concatenate([c.audio, np.zeros(int(0.3 * SAMPLE_RATE), np.float32)]) for _, c, _ in batch]
            )
            target = self._join_target(cut) if len(batch) == 1 else None
            if target is not None:
                await self._join_and_fix(utt, cut, t_cut, target)
                self._finals.task_done()
                continue
            before = self._last_text
            try:
                text = clean(await self._call(audio, final=True))
            except Exception as exc:
                log.exception("Final decode failed")
                self._emit({"type": "error", "message": f"Recognition failed: {exc}"[:200]})
                text = ""
            latency = time.monotonic() - t_cut
            if text:
                self._n_final += 1
                self._lat_sum += latency
                self._last_text = text
                if self._latency_log:
                    log.info("final #%d: %.2f s after the sentence ended, %.1f s of speech, %d words",
                             utt, latency, len(audio) / SAMPLE_RATE, len(text.split()))
            first, last = batch[0][1], batch[-1][1]
            if self._join:
                self._prev = ({"utt": utt, "audio": audio, "text": text, "end": last.end, "context": before}
                              if text and len(batch) == 1 else None)
            self._emit({
                "type": "final", "utterance": utt, "text": text,
                "start": first.start / SAMPLE_RATE, "end": last.end / SAMPLE_RATE, "latency": round(latency, 2),
            })
            for u2, _, _ in batch[1:]:  # their preview lines are replaced by the merged sentence
                self._emit({"type": "final", "utterance": u2, "text": "", "start": 0.0, "end": 0.0, "latency": 0.0})
            for _ in batch:
                self._finals.task_done()

    async def _join_and_fix(self, utt: int, cut, t_cut: float, p: dict) -> None:
        """Read the earlier line and this piece as one, replace the earlier line, hide this piece's line."""
        gap = np.zeros(int(min(0.5, max(0.1, (cut.start - p["end"]) / SAMPLE_RATE)) * SAMPLE_RATE), np.float32)
        audio = np.concatenate([p["audio"], gap, cut.audio])
        try:
            text = clean(await self._call(audio, final=True, context=p["context"] or None, use_last=False))
        except Exception as exc:
            log.exception("Join decode failed")
            self._emit({"type": "error", "message": f"Recognition failed: {exc}"[:200]})
            text = ""
        latency = time.monotonic() - t_cut
        if not text:  # nothing better: keep the earlier line, drop this piece
            self._emit({"type": "final", "utterance": utt, "text": "", "start": 0.0, "end": 0.0, "latency": 0.0})
            return
        self.n_joined += 1
        self._n_final += 1
        self._lat_sum += latency
        self._last_text = text
        if self._latency_log:
            log.info("final #%d joined into #%d: %.2f s after the sentence ended, %.1f s of speech, %d words",
                     utt, p["utt"], latency, len(audio) / SAMPLE_RATE, len(text.split()))
        self._prev = {**p, "audio": audio, "text": text, "end": cut.end}
        self._emit({"type": "revise", "utterance": p["utt"], "text": text, "end": cut.end / SAMPLE_RATE,
                    "latency": round(latency, 2)})
        # the piece's own line is hidden (empty text); its times are kept for measurements
        self._emit({"type": "final", "utterance": utt, "text": "", "start": cut.start / SAMPLE_RATE,
                    "end": cut.end / SAMPLE_RATE, "latency": round(latency, 2)})
