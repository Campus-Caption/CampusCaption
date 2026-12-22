"""One inference worker shared by every lecture, with priorities.

Inference already keeps the whole CPU (or the one GPU) busy, so there is one thread. To keep many lectures live:

* finished sentences go first, oldest first: they are what the audience reads;
* live previews come next, taking turns across microphones ("lanes"). Only the newest preview of a lane is kept,
  an older one still waiting is answered with "" because nobody needs it any more;
* a job whose caller gave up (its future was cancelled) is skipped.
"""
from __future__ import annotations

import threading
from collections import OrderedDict, deque
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any, Hashable

import numpy as np


@dataclass(eq=False)
class Job:
    engine: Any
    audio: np.ndarray
    language: str | None
    terms: tuple[str, ...] = ()
    future: Future = field(default_factory=Future)


class InferenceScheduler:
    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._finals: deque[Job] = deque()
        self._previews: OrderedDict[Hashable, Job] = OrderedDict()  # lane -> newest waiting preview
        self._closed = False
        threading.Thread(target=self._run, name="stt-infer", daemon=True).start()

    def submit(self, job: Job, preview_lane: Hashable | None = None) -> Future:
        """Queue one decode: a finished sentence, or a live preview when `preview_lane` names its microphone."""
        with self._cv:
            if self._closed:
                job.future.cancel()
                return job.future
            if preview_lane is None:
                self._finals.append(job)
            else:
                old = self._previews.pop(preview_lane, None)
                if old is not None and old.future.set_running_or_notify_cancel():
                    old.future.set_result("")
                self._previews[preview_lane] = job
            self._cv.notify()
        return job.future

    def shutdown(self) -> None:
        with self._cv:
            self._closed = True
            waiting = [*self._finals, *self._previews.values()]
            self._finals.clear()
            self._previews.clear()
            self._cv.notify()
        for job in waiting:
            job.future.cancel()

    def _run(self) -> None:
        while True:
            with self._cv:
                while not (self._finals or self._previews or self._closed):
                    self._cv.wait()
                if self._closed:
                    return
                job = self._finals.popleft() if self._finals else self._previews.popitem(last=False)[1]
            if not job.future.set_running_or_notify_cancel():
                continue
            extra = (list(job.terms),) if job.terms and getattr(job.engine, "takes_terms", False) else ()
            try:
                job.future.set_result(job.engine.transcribe(job.audio, job.language, *extra))
            except Exception as exc:  # noqa: BLE001 - handed to the caller
                job.future.set_exception(exc)
