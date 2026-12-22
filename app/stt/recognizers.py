"""Turns a 16 kHz audio stream into caption events.

ChunkedRecognizer runs the local models: VAD cuts utterances; while someone speaks the growing buffer is
re-decoded (at most one preview in flight, so the work can never pile up) and LocalAgreement keeps the shown
words stable. Audio never leaves this computer.

Smart sentence end: waiting for silence is the largest part of the delay, so the pause is put to use. As soon as
the speaker pauses, the sentence so far is decoded as if it had ended (the "draft"). If the draft is a complete
sentence, the caption is finished after a short pause; if not, the usual longer pause applies. Either way the text
is ready when the sentence ends. If the speaker carries on, the draft simply served as one more preview.

Events handed to `emit` (plain dicts):
  {"type": "partial", "utterance": n, "committed": str, "tentative": str}
  {"type": "final",   "utterance": n, "text": str, "start": s, "end": s, "latency": s}   (text "" = discard)
  {"type": "error",   "message": str}
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass
from typing import Awaitable, Callable

import numpy as np

from app.stt.audio_level import AudioLevel
from app.stt.segmenter import Cut, Dropped, Segmenter, Started
from app.stt.types import FRAME, SAMPLE_RATE
from app.stt.vad import SileroVad

log = logging.getLogger("campuscaption.stt")

EmitFn = Callable[[dict], None]
Transcribe = Callable[[np.ndarray], Awaitable[str]]


# ====================================================================== text clean-up
# Phrases Whisper-style models invent for silence or music. Dropped only when they ARE the whole utterance.
_HALLUCINATIONS = {
    "untertitel der amara.org-community",
    "untertitel im auftrag des zdf für funk, 2017",
    "untertitelung des zdf, 2020",
    "vielen dank fürs zuschauen",
    "thanks for watching",
    "thank you for watching",
    "subtitles by the amara.org community",
}
_LOOP = re.compile(r"(\b[\w'’-]+(?:\s+[\w'’-]+){0,5}?)(?:\s+\1\b){3,}", re.IGNORECASE | re.UNICODE)
_NON_WORD = re.compile(r"[^\w]", re.UNICODE)


def clean(text: str) -> str:
    """Drop hallucinations on near-silence and collapse repetition loops ("ja ja ja ja ja")."""
    text = _LOOP.sub(r"\1", " ".join((text or "").split()))
    return "" if text.lower().strip(" .!") in _HALLUCINATIONS else text


class LocalAgreement:
    """LocalAgreement-2 (Machacek et al., 2023): a word is committed once two consecutive hypotheses agree on it.
    Re-decoding a growing buffer this way shows stable committed words plus a tentative tail, so live captions
    never flicker or rewrite what was already shown."""

    def __init__(self) -> None:
        self.committed: list[str] = []
        self._prev: list[str] = []

    def update(self, text: str) -> tuple[str, str]:
        """Feed the newest hypothesis; returns (committed_text, tentative_text)."""
        norm = lambda w: _NON_WORD.sub("", w.lower())  # noqa: E731
        cur = text.split()
        k = 0
        while k < min(len(cur), len(self._prev)) and norm(cur[k]) == norm(self._prev[k]):
            k += 1
        if k > len(self.committed):
            self.committed = self.committed + cur[len(self.committed):k]
        self._prev = cur
        return " ".join(self.committed), " ".join(cur[len(self.committed):])


_COMPLETE = re.compile(r"[^\W\d_]{2,}[)\"'»“”]*[.?!][)\"'»“”]*$", re.UNICODE)  # not "3." and not "..."


def sounds_complete(text: str) -> bool:
    """The model ended the text like a sentence, and it is long enough to trust that."""
    return len(text.split()) >= 4 and bool(_COMPLETE.search(text))


# ====================================================================== recognizer
@dataclass(eq=False)
class Draft:
    """The open utterance, decoded during a pause as if it had already ended."""

    utterance: int
    task: asyncio.Task
    text: str | None = None  # set once decoded


class ChunkedRecognizer:
    def __init__(
        self,
        emit: EmitFn,
        transcribe: Transcribe,
        *,
        preview: Transcribe | None = None,
        vad=None,
        partial_interval: float = 0.3,
        partial_min_s: float = 0.4,
        partial_step_s: float = 0.25,
        draft_pause_s: float = 0.19,
        complete_pause_s: float = 0.51,
        hold_back: int = 1,
        max_utterance_s: float = 12.0,
        end_silence_ms: int = 640,
    ) -> None:
        """`transcribe` decodes finished sentences, `preview` (default: the same) the live previews.
        `partial_interval`: shortest time between two previews (slow machines automatically take longer);
        `partial_min_s`: speech needed before the first one; `partial_step_s`: new audio needed for the next one;
        `draft_pause_s`: pause after which the sentence is decoded as if it had ended;
        `complete_pause_s`: pause that ends a sentence which sounds complete;
        `end_silence_ms`: pause that ends any other sentence;
        `hold_back`: newest words of a preview that wait for the next one, the sound of the last word is often cut off."""
        self._emit = emit
        self._transcribe = transcribe
        self._preview = preview or transcribe
        self.level = AudioLevel()
        self._vad = vad or SileroVad()
        self._seg = Segmenter(max_utterance_s=max_utterance_s, end_ms=end_silence_ms)
        self._interval, self._partial_min, self._step = partial_interval, partial_min_s, partial_step_s
        self._draft_pause, self._complete_pause = draft_pause_s, complete_pause_s
        self._hold_back = hold_back
        self._draft: Draft | None = None
        self._finishing = False  # a finished sentence is being decoded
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
        buf = np.concatenate([self._tail, pcm]) if self._tail.size else pcm
        n = len(buf) // FRAME * FRAME
        for i in range(0, n, FRAME):
            frame = buf[i:i + FRAME].copy()
            prob = self._vad.prob(frame)
            self.level.observe(frame, prob)
            for ev in self._seg.push(frame, prob):
                self._on_segment(ev)
            self._watch_pause(prob)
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
        for task in (self._partial_task, self._worker, self._draft and self._draft.task):
            if task and not task.done():
                task.cancel()

    def stats(self) -> dict:
        return {
            "utterances": self._n_final,
            "avg_final_latency": round(self._lat_sum / self._n_final, 2) if self._n_final else None,
            "partial_decode_s": round(self._partial_cost, 2),
            "backlog": self._finals.qsize(),
            "mic_problem": self.level.problem(),
        }

    # ------------------------------------------------------------------ segments
    def _on_segment(self, ev) -> None:
        if isinstance(ev, Started):
            self._utt += 1
            self._agree = LocalAgreement()
            self._last_emitted = None
            self._last_partial_dur = 0.0
        elif isinstance(ev, Cut):
            self._cancel_partial()  # the finished sentence replaces it
            draft, self._draft = self._draft, None
            self._finals.put_nowait((self._utt, ev, time.monotonic() - ev.quiet_s,
                                     draft if ev.reason in ("silence", "complete") else None))
        elif isinstance(ev, Dropped):
            self._cancel_partial()
            self._draft = None
            self._emit({"type": "final", "utterance": self._utt, "text": "", "start": 0.0, "end": 0.0, "latency": 0.0})

    def _watch_pause(self, prob: float) -> None:
        """Called for every frame: start a draft when the speaker pauses, and act on it."""
        if not self._seg.in_speech:
            return
        if prob >= self._seg.threshold:
            self._draft = None  # they carried on: the draft no longer covers the whole sentence
            return
        quiet = self._seg.quiet_s
        if self._draft is None:
            # not while the model is behind: a draft that turns out useless would delay finished sentences
            busy = self._finishing or not self._finals.empty() or self._partial_cost > 1.0
            audio = self._seg.so_far() if quiet >= self._draft_pause and not busy else None
            if audio is not None:
                self._cancel_partial()
                task = asyncio.create_task(self._transcribe(self.level.boost(audio)))
                self._draft = draft = Draft(self._utt, task)
                task.add_done_callback(lambda t: self._draft_done(draft))
        elif quiet >= self._complete_pause and self._draft.text and sounds_complete(self._draft.text):
            self._on_segment(self._seg.end_now())

    def _draft_done(self, draft: Draft) -> None:
        if draft.task.cancelled() or draft.task.exception():
            return  # the final decode tries again and reports the error
        draft.text = clean(draft.task.result())
        if draft.utterance == self._utt and self._seg.in_speech and draft.text:
            self._show(draft.utterance, draft.text)

    def _cancel_partial(self) -> None:
        if self._partial_task and not self._partial_task.done():
            self._partial_task.cancel()  # still waiting: the model skips it; already running: the result is dropped

    def _maybe_partial(self) -> None:
        if self._partial_task and not self._partial_task.done():
            return  # never more than one partial decode in flight
        if not self._seg.in_speech or self._finals.qsize() >= 2:
            return  # a finished sentence is waiting: it has priority over previews
        if self._seg.quiet_s >= 0.09:
            return  # a pause brings no new words, and the draft should not have to wait for a preview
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

    async def _run_partial(self, utt: int, audio: np.ndarray) -> None:
        t0 = time.monotonic()
        try:
            text = clean(await self._preview(self.level.boost(audio)))
        except Exception:
            log.exception("Partial decode failed")
            text = ""
        self._partial_done_at = time.monotonic()
        self._partial_cost = self._partial_done_at - t0
        if utt != self._utt or not self._seg.in_speech or not text:
            return  # stale: the sentence already ended, the final result will replace it
        words = text.split()
        self._show(utt, " ".join(words[:len(words) - self._hold_back]))

    def _show(self, utt: int, text: str) -> None:
        pair = self._agree.update(text)
        if any(pair) and pair != self._last_emitted:
            self._last_emitted = pair
            self._emit({"type": "partial", "utterance": utt, "committed": pair[0], "tentative": pair[1]})

    async def _final_loop(self) -> None:
        while True:
            utt, cut, t_spoken, draft = await self._finals.get()
            self._finishing = True
            batch = [(utt, cut)]
            # Catching up: Whisper-style models cost about the same for 3 s as for 25 s of audio, so when
            # sentences queue up (slow CPU), decode the waiting ones together instead of one by one.
            total = len(cut.audio)
            while draft is None and not self._finals.empty() and total < 22 * SAMPLE_RATE:
                nxt = self._finals.get_nowait()
                batch.append(nxt[:2])
                total += len(nxt[1].audio)
            audio = cut.audio if len(batch) == 1 else np.concatenate(
                [np.concatenate([c.audio, np.zeros(int(0.3 * SAMPLE_RATE), np.float32)]) for _, c in batch]
            )
            try:
                text = None
                if draft is not None:  # already decoded during the pause, from the same audio
                    try:
                        text = clean(await draft.task)
                    except Exception:
                        log.warning("Decoding during the pause failed, trying again")
                if text is None:
                    text = clean(await self._transcribe(self.level.boost(audio)))
            except Exception as exc:
                log.exception("Final decode failed")
                self._emit({"type": "error", "message": f"Recognition failed: {exc}"[:200]})
                text = ""
            latency = time.monotonic() - t_spoken  # since the last word, waiting for silence included
            if text:
                self._n_final += 1
                self._lat_sum += latency
            first, last = batch[0][1], batch[-1][1]
            self._emit({
                "type": "final", "utterance": utt, "text": text,
                "start": first.start / SAMPLE_RATE, "end": last.end / SAMPLE_RATE, "latency": round(latency, 2),
            })
            for u2, _ in batch[1:]:  # their preview lines are replaced by the merged sentence
                self._emit({"type": "final", "utterance": u2, "text": "", "start": 0.0, "end": 0.0, "latency": 0.0})
            self._finishing = False
            for _ in batch:
                self._finals.task_done()

