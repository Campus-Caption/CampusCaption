"""One inference worker shared by every session and microphone, with priorities.

Inference on the CPU (or on one GPU) already keeps the whole device busy, so decodes run one at a time on one
thread. The queue in front of it is ordered, so more microphones do not make the captions late:

* finished sentences ("final") always go first, oldest first: they are what the audience reads;
* live previews ("partial") come next, round-robin across microphones ("lanes"). Only the newest preview of a
  lane is kept: an older one still waiting is answered with "" because nobody needs it any more;
* a job whose caller gave up (its future was cancelled, e.g. the sentence ended) is skipped without decoding.

Engines that set `batching = True` and offer `transcribe_many(audios, language)` (Parakeet on a GPU) get every
waiting job for the same engine decoded in one call, so four microphones cost about as much as one.
"""
from __future__ import annotations

import logging
import threading
from collections import OrderedDict, deque
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any, Hashable, Literal

import numpy as np

log = logging.getLogger("campuscaption.stt")

Kind = Literal["final", "partial"]
MAX_BATCH = 8


@dataclass(eq=False)
class Job:
    engine: Any
    audio: np.ndarray
    language: str | None
    kind: Kind
    lane: Hashable
    future: Future = field(default_factory=Future)


class InferenceScheduler:
    def __init__(self, name: str = "stt-infer") -> None:
        self._cv = threading.Condition()
        self._finals: deque[Job] = deque()
        self._partials: OrderedDict[Hashable, Job] = OrderedDict()  # lane -> newest waiting preview
        self._closed = False
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def submit(self, engine: Any, audio: np.ndarray, language: str | None, kind: Kind = "final",
               lane: Hashable | None = None) -> Future:
        """Queue one decode. Returns a concurrent Future with the text; wrap it with asyncio.wrap_future."""
        job = Job(engine, audio, language, kind, lane if lane is not None else object())
        with self._cv:
            if self._closed:
                job.future.cancel()
                return job.future
            if kind == "final":
                self._finals.append(job)
            else:
                old = self._partials.pop(job.lane, None)
                if old is not None and old.future.set_running_or_notify_cancel():
                    old.future.set_result("")  # superseded by a newer preview of the same microphone
                self._partials[job.lane] = job
            self._cv.notify()
        return job.future

    def pending(self) -> dict[str, int]:
        with self._cv:
            return {"final": len(self._finals), "partial": len(self._partials)}

    def shutdown(self) -> None:
        with self._cv:
            self._closed = True
            waiting = list(self._finals) + list(self._partials.values())
            self._finals.clear()
            self._partials.clear()
            self._cv.notify_all()
        for job in waiting:
            job.future.cancel()

    # ------------------------------------------------------------------ worker
    def _take(self) -> list[Job] | None:
        with self._cv:
            while not self._finals and not self._partials and not self._closed:
                self._cv.wait()
            if self._closed:
                return None
            first = self._finals.popleft() if self._finals else self._partials.popitem(last=False)[1]
            batch = [first]
            if getattr(first.engine, "batching", False) and hasattr(first.engine, "transcribe_many"):
                def same(j: Job) -> bool:
                    return j.engine is first.engine and j.language == first.language

                for j in list(self._finals):
                    if len(batch) >= MAX_BATCH:
                        break
                    if same(j):
                        self._finals.remove(j)
                        batch.append(j)
                for lane, j in list(self._partials.items()):
                    if len(batch) >= MAX_BATCH:
                        break
                    if same(j):
                        del self._partials[lane]
                        batch.append(j)
            return batch

    def _run(self) -> None:
        while True:
            batch = self._take()
            if batch is None:
                return
            batch = [j for j in batch if j.future.set_running_or_notify_cancel()]  # drop cancelled jobs
            if not batch:
                continue
            engine, language = batch[0].engine, batch[0].language
            try:
                if len(batch) == 1:
                    texts = [engine.transcribe(batch[0].audio, language)]
                else:
                    texts = engine.transcribe_many([j.audio for j in batch], language)
            except Exception as exc:  # noqa: BLE001 - handed to every caller of this batch
                for j in batch:
                    j.future.set_exception(exc)
                continue
            for j, text in zip(batch, texts):
                j.future.set_result(text)
