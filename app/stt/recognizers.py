"""Turns a 16 kHz audio stream into caption events.

ChunkedRecognizer runs the local models: VAD cuts utterances; while someone speaks the growing buffer is
re-decoded (at most one preview decode in flight, so the work can never pile up) and LocalAgreement keeps the
shown words stable. Previews and finished sentences go through separate callables so the model queue can put
finished sentences first. Audio never leaves this computer.

Events handed to `emit` (plain dicts):
  {"type": "partial", "utterance": n, "committed": str, "tentative": str}
  {"type": "final",   "utterance": n, "text": str, "start": s, "end": s, "latency": s}   (text "" = discard)
With an `embed` callable (speaker detection), finals also carry "embedding" (voiceprint or None) and "speech_s",
and one partial per sentence carries the "embedding" of the speech so far (a first guess of who is talking).
  {"type": "error",   "message": str}
"""
from __future__ import annotations

import abc
import asyncio
import logging
import time
from typing import Awaitable, Callable

import numpy as np

from app.stt.agreement import LocalAgreement
from app.stt.diarizer import normalise
from app.stt.segmenter import Cut, Dropped, Segmenter, Started
from app.stt.textfilter import clean
from app.stt.types import FRAME, SAMPLE_RATE
from app.stt.vad import make_vad

log = logging.getLogger("campuscaption.stt")

EmitFn = Callable[[dict], None]
Transcribe = Callable[[np.ndarray], Awaitable[str]]
Embed = Callable[[np.ndarray], Awaitable["np.ndarray | None"]]
SAME_VOICE = 0.6      # sentences waiting together are only decoded as one if their voiceprints are this similar
VOICE_PROBE_S = 1.5   # speech before a sentence still being spoken gets a first voiceprint
_LATER = object()     # "compute the voiceprint together with the text"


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
        preview: Transcribe | None = None,
        embed: Embed | None = None,
        vad=None,
        partial_interval: float = 0.3,
        partial_min_s: float = 0.4,
        partial_step_s: float = 0.25,
        endpoint_ms: int = 480,
        max_utterance_s: float = 12.0,
    ) -> None:
        """`transcribe` decodes finished sentences, `preview` (default: the same) the live previews.
        `partial_interval`: shortest time between two previews (slow machines automatically take longer);
        `partial_min_s`: speech needed before the first preview; `partial_step_s`: new audio needed for the next;
        `endpoint_ms`: silence that ends a sentence. `embed`: voiceprint of some audio, for speaker detection."""
        super().__init__(emit)
        self._transcribe = transcribe
        self._preview = preview or transcribe
        self._embed = embed
        self._voice_probed = False   # the current sentence already got its first voiceprint
        self._voice_emb = None       # ... waiting to go out with the next preview
        self._vad = vad or make_vad()
        self._seg = Segmenter(max_utterance_s=max_utterance_s, end_ms=endpoint_ms)
        self._interval, self._partial_min, self._step = partial_interval, partial_min_s, partial_step_s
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
        self._utt_started_at = 0.0
        self._first_shown = True     # the current sentence already has a preview on screen
        self._n_partial = 0
        self._partial_lat_sum = 0.0  # audio captured -> preview on screen
        self._n_first = 0
        self._first_sum = 0.0        # speech detected -> first words on screen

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
        def avg(total: float, n: int) -> float | None:
            return round(total / n, 2) if n else None

        return {
            "utterances": self._n_final,
            "avg_final_latency": avg(self._lat_sum, self._n_final),
            "avg_partial_latency": avg(self._partial_lat_sum, self._n_partial),
            "avg_first_words": avg(self._first_sum, self._n_first),
            "partial_decode_s": round(self._partial_cost, 2),
            "backlog": self._finals.qsize(),
        }

    # ------------------------------------------------------------------ segments
    def _on_segment(self, ev) -> None:
        if isinstance(ev, Started):
            self._utt += 1
            self._agree = LocalAgreement()
            self._last_emitted = None
            self._last_partial_dur = 0.0
            self._utt_started_at = time.monotonic()
            self._first_shown = False
            self._voice_probed = False
            self._voice_emb = None
        elif isinstance(ev, Cut):
            self._cancel_partial()  # a preview of a finished sentence is wasted work: the final replaces it
            self._finals.put_nowait((self._utt, ev, time.monotonic()))
        elif isinstance(ev, Dropped):
            self._emit({"type": "final", "utterance": self._utt, "text": "", "start": 0.0, "end": 0.0, "latency": 0.0})

    def _maybe_partial(self) -> None:
        if self._partial_task and not self._partial_task.done():
            return  # never more than one partial decode in flight
        if not self._seg.in_speech or self._finals.qsize() >= 2:
            return  # a finished sentence is waiting: it has priority over previews
        if self._seg.pausing:
            # No new words during a pause, so a preview would show nothing new; and if the pause ends the sentence,
            # the final decode would have to wait for that preview (a running decode cannot be interrupted).
            return
        dur = self._seg.duration
        if dur < self._partial_min or dur - self._last_partial_dur < self._step:
            return
        # adaptive cadence: decoding may use at most ~2/3 of the time, so slow machines degrade gracefully
        if time.monotonic() - self._partial_done_at < max(self._interval, 1.5 * self._partial_cost):
            return
        audio = self._seg.snapshot()
        if audio is None:
            return
        self._last_partial_dur = dur
        self._partial_task = asyncio.create_task(self._run_partial(self._utt, audio))

    def _cancel_partial(self) -> None:
        if self._partial_task and not self._partial_task.done():
            self._partial_task.cancel()  # still queued: the model skips it; already running: result is dropped

    async def _safe_embed(self, audio: np.ndarray):
        try:
            return await self._embed(audio)
        except Exception:
            log.exception("Speaker embedding failed")
            return None

    async def _run_partial(self, utt: int, audio: np.ndarray) -> None:
        t0 = time.monotonic()
        probe = self._embed is not None and not self._voice_probed and len(audio) >= VOICE_PROBE_S * SAMPLE_RATE
        try:
            if probe:  # first guess of who is talking, in parallel with the preview
                raw, emb = await asyncio.gather(self._preview(audio), self._safe_embed(audio))
                if emb is not None and utt == self._utt:
                    self._voice_probed, self._voice_emb = True, emb
            else:
                raw = await self._preview(audio)
            text = clean(raw)
        except asyncio.CancelledError:
            return  # the sentence ended while this preview was waiting
        except Exception:
            log.exception("Partial decode failed")
            text = ""
        now = time.monotonic()
        self._partial_cost = now - t0  # queue wait included: that is the real cost of a preview here
        self._partial_done_at = now
        if utt != self._utt or not self._seg.in_speech or not text:
            return  # stale: the sentence already ended, the final result will replace it
        pair = self._agree.update(text)
        if pair != self._last_emitted:
            self._last_emitted = pair
            self._n_partial += 1
            self._partial_lat_sum += now - t0
            if not self._first_shown:
                self._first_shown = True
                self._n_first += 1
                self._first_sum += now - self._utt_started_at
            ev = {"type": "partial", "utterance": utt, "committed": pair[0], "tentative": pair[1]}
            if self._voice_emb is not None:
                ev["embedding"], self._voice_emb = self._voice_emb, None
            self._emit(ev)

    async def _final_loop(self) -> None:
        while True:
            item = await self._finals.get()
            batch = [item]
            # Catching up: Whisper-style models cost about the same for 3 s as for 25 s of audio, so when
            # sentences queue up (slow CPU), decode the waiting ones together instead of one by one.
            total = len(item[1].audio)
            while not self._finals.empty() and total < 22 * SAMPLE_RATE:
                nxt = self._finals.get_nowait()
                batch.append(nxt)
                total += len(nxt[1].audio)
            try:
                for group in await self._groups(batch):
                    await self._finish(group)
            finally:
                for _ in batch:
                    self._finals.task_done()

    async def _groups(self, batch: list[tuple]) -> list[list[tuple]]:
        """Waiting sentences in decode groups of (utt, cut, t_cut, voiceprint). With speaker detection, only
        consecutive sentences by the same voice share a group, so two speakers never end up in one caption."""
        if self._embed is None:
            return [[(*b, None) for b in batch]]
        if len(batch) == 1:
            return [[(*batch[0], _LATER)]]
        embs = [await self._safe_embed(c.audio) for _, c, _ in batch]
        groups = [[(*batch[0], embs[0])]]
        for b, e in zip(batch[1:], embs[1:]):
            prev = groups[-1][-1][3]
            if e is not None and prev is not None and float(e @ prev) >= SAME_VOICE:
                groups[-1].append((*b, e))
            else:
                groups.append([(*b, e)])
        return groups

    async def _decode_final(self, audio: np.ndarray) -> str:
        try:
            return clean(await self._transcribe(audio))
        except Exception as exc:
            log.exception("Final decode failed")
            self._emit({"type": "error", "message": f"Recognition failed: {exc}"[:200]})
            return ""

    async def _finish(self, group: list[tuple]) -> None:
        utt, first, t_cut, emb = group[0]
        audio = first.audio if len(group) == 1 else np.concatenate(
            [np.concatenate([c.audio, np.zeros(int(0.3 * SAMPLE_RATE), np.float32)]) for _, c, _, _ in group]
        )
        if emb is _LATER:  # one sentence: its voiceprint is computed while the text is decoded
            text, emb = await asyncio.gather(self._decode_final(audio), self._safe_embed(first.audio))
        else:
            text = await self._decode_final(audio)
            if len(group) > 1 and self._embed is not None:
                known = [e for *_, e in group if e is not None]
                emb = normalise(np.mean(known, axis=0)) if known else None
        latency = time.monotonic() - t_cut
        if text:
            self._n_final += 1
            self._lat_sum += latency
        last = group[-1][1]
        ev = {"type": "final", "utterance": utt, "text": text,
              "start": first.start / SAMPLE_RATE, "end": last.end / SAMPLE_RATE, "latency": round(latency, 2)}
        if self._embed is not None:
            ev["embedding"] = emb
            ev["speech_s"] = sum(len(c.audio) for _, c, _, _ in group) / SAMPLE_RATE
        self._emit(ev)
        for u2, *_ in group[1:]:  # their preview lines are replaced by the merged sentence
            self._emit({"type": "final", "utterance": u2, "text": "", "start": 0.0, "end": 0.0, "latency": 0.0})
