"""The model queue: finished sentences first, newest preview per microphone, cancelled work skipped."""
import asyncio
import threading

import numpy as np
import pytest

from app.stt.scheduler import InferenceScheduler


def tag(n: float) -> np.ndarray:
    return np.array([n], dtype=np.float32)


class Recorder:
    """Engine stand-in: records the order of decodes. The first call blocks until `release` so jobs can queue."""

    def __init__(self, batching: bool = False):
        self.calls: list[list[float]] = []
        self.started = threading.Event()
        self.release = threading.Event()
        self.batching = batching

    def transcribe(self, audio, language):
        self.started.set()
        self.release.wait(5)
        self.calls.append([float(audio[0])])
        return f"t{audio[0]:g}"

    def transcribe_many(self, audios, language):
        self.release.wait(5)
        self.calls.append([float(a[0]) for a in audios])
        return [f"t{a[0]:g}" for a in audios]


def block_worker(sched: InferenceScheduler, eng: Recorder):
    """Occupy the worker with job 0 so everything submitted next waits in the queue."""
    fut = sched.submit(eng, tag(0), None, "final", lane="busy")
    assert eng.started.wait(5)
    return fut


def test_finals_go_before_previews():
    sched, eng = InferenceScheduler(), Recorder()
    try:
        block_worker(sched, eng)
        p1 = sched.submit(eng, tag(1), None, "partial", lane="mic1")
        f2 = sched.submit(eng, tag(2), None, "final", lane="mic1")
        f3 = sched.submit(eng, tag(3), None, "final", lane="mic2")
        eng.release.set()
        assert [f.result(5) for f in (p1, f2, f3)] == ["t1", "t2", "t3"]
        assert eng.calls == [[0], [2], [3], [1]]
    finally:
        sched.shutdown()


def test_newer_preview_replaces_waiting_one_of_same_microphone():
    sched, eng = InferenceScheduler(), Recorder()
    try:
        block_worker(sched, eng)
        old = sched.submit(eng, tag(1), None, "partial", lane="mic1")
        other = sched.submit(eng, tag(2), None, "partial", lane="mic2")
        new = sched.submit(eng, tag(3), None, "partial", lane="mic1")
        assert old.result(5) == ""  # answered at once, never decoded
        eng.release.set()
        assert other.result(5) == "t2" and new.result(5) == "t3"
        assert [1.0] not in eng.calls
    finally:
        sched.shutdown()


def test_previews_take_turns_across_microphones():
    sched, eng = InferenceScheduler(), Recorder()
    try:
        block_worker(sched, eng)
        futs = [sched.submit(eng, tag(n), None, "partial", lane=f"mic{n}") for n in (1, 2, 3)]
        eng.release.set()
        [f.result(5) for f in futs]
        assert eng.calls == [[0], [1], [2], [3]]
    finally:
        sched.shutdown()


def test_cancelled_job_is_not_decoded():
    sched, eng = InferenceScheduler(), Recorder()
    try:
        block_worker(sched, eng)
        gone = sched.submit(eng, tag(1), None, "partial", lane="mic1")
        keep = sched.submit(eng, tag(2), None, "final", lane="mic1")
        assert gone.cancel()
        eng.release.set()
        assert keep.result(5) == "t2"
        assert eng.calls == [[0], [2]]
    finally:
        sched.shutdown()


def test_gpu_engine_decodes_waiting_jobs_in_one_batch():
    sched, eng = InferenceScheduler(), Recorder(batching=True)
    try:
        first = sched.submit(eng, tag(0), None, "final", lane="busy")
        # the first job of a batching engine goes through transcribe_many as well, so wait for it differently
        futs = [sched.submit(eng, tag(n), None, "partial", lane=f"mic{n}") for n in (1, 2, 3)]
        futs.append(sched.submit(eng, tag(4), None, "final", lane="mic4"))
        eng.release.set()
        assert first.result(5) == "t0"
        assert [f.result(5) for f in futs] == ["t1", "t2", "t3", "t4"]
        decoded = sorted(x for call in eng.calls for x in call)
        assert decoded == [0, 1, 2, 3, 4]
        assert any(len(call) > 1 for call in eng.calls), "waiting jobs should share one decode"
    finally:
        sched.shutdown()


def test_engine_error_reaches_the_caller():
    class Broken:
        def transcribe(self, audio, language):
            raise RuntimeError("boom")

    sched = InferenceScheduler()
    try:
        with pytest.raises(RuntimeError, match="boom"):
            sched.submit(Broken(), tag(1), None).result(5)
    finally:
        sched.shutdown()


@pytest.mark.asyncio
async def test_cancelling_the_awaiting_task_skips_the_decode():
    sched, eng = InferenceScheduler(), Recorder()
    try:
        block_worker(sched, eng)
        task = asyncio.ensure_future(asyncio.wrap_future(sched.submit(eng, tag(1), None, "partial", lane="m")))
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        eng.release.set()
        done = sched.submit(eng, tag(2), None, "final", lane="m")
        assert await asyncio.wrap_future(done) == "t2"
        assert eng.calls == [[0], [2]]
    finally:
        sched.shutdown()


def test_shutdown_cancels_waiting_jobs():
    sched, eng = InferenceScheduler(), Recorder()
    block_worker(sched, eng)
    waiting = sched.submit(eng, tag(1), None, "final", lane="m")
    sched.shutdown()
    eng.release.set()
    assert waiting.cancelled()
