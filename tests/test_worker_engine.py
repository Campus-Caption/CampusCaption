"""Test copy: models that run as a worker process (Cohere, Qwen) talk to the app correctly."""
import sys
import textwrap

import numpy as np

from app.stt.engines.worker import WorkerEngine

FAKE = textwrap.dedent('''
    import json, sys
    print("some library noise", flush=True)
    print("@@READY", flush=True)
    inp = sys.stdin.buffer
    while True:
        head = inp.readline()
        if not head:
            break
        req = json.loads(head)
        inp.read(4 * req["n"])
        print("more noise", flush=True)
        print("@@RESULT " + json.dumps({"text": f"{req['n']} samples, context={req['context']}", "ms": 1}), flush=True)
''')


def test_worker_round_trip(tmp_path):
    script = tmp_path / "fake_worker.py"
    script.write_text(FAKE)
    # the fake ignores its arguments; the app passes engine, repo, --serve, post, terms
    eng = WorkerEngine(sys.executable, str(script), "cohere", "repo", "fix", "", "Fake", timeout_s=30)
    try:
        assert eng.transcribe(np.zeros(16000, np.float32), "de") == "16000 samples, context=None"
        assert eng.transcribe(np.zeros(800, np.float32), "de", final=False, context="Hallo") == \
            "800 samples, context=Hallo"
    finally:
        eng.close()


def test_worker_models_listed_but_unavailable_without_settings(monkeypatch):
    from app.core.config import Settings
    from app.stt import models
    from app.stt.models import LocalModels
    monkeypatch.setitem(models.FACTORIES, "cohere", models._worker_factory)  # the real one, not a test double
    m = LocalModels(Settings(stt_worker_script="", stt_worker_python_hf=""))
    st = m.status("cohere")
    assert st["available"] is False and "STT_WORKER" in st["reason"]


def test_variants_share_the_base_model_and_carry_their_timing():
    from app.stt.models import LOCAL_MODELS, base_key, preset_of
    assert base_key("c-fixed-1200") == "cohere" and base_key("w-smart-600") == "whisper-turbo"
    assert base_key("cohere") == "cohere" and preset_of("cohere") == {}
    p = preset_of("c-smart-600")
    assert p["endpoint_mode"] == "smart" and p["end_ms"] == 600 and p["smart_max_ms"] == 2000
    for k, spec in LOCAL_MODELS.items():
        if "base" in spec:
            assert spec["base"] in LOCAL_MODELS and "base" not in LOCAL_MODELS[spec["base"]]


def test_variant_uses_one_loaded_engine(monkeypatch):
    import asyncio

    from app.core.config import Settings
    from app.stt import models
    loads = []

    class Fake:
        def transcribe(self, audio, language):
            return "ok"

    monkeypatch.setitem(models.FACTORIES, "whisper-turbo", lambda cfg, key, progress: loads.append(key) or Fake())
    m = models.LocalModels(Settings())

    async def run():
        a = await m.transcribe("w-fixed-900", np.zeros(160, np.float32), "de")
        b = await m.transcribe("w-smart-600", np.zeros(160, np.float32), "de")
        return a, b
    assert asyncio.run(run()) == ("ok", "ok") and loads == ["whisper-turbo"]
    assert m.status("w-fixed-900")["state"] == "ready" and m.status("w-fixed-900")["id"] == "w-fixed-900"


# --- one model in memory (STT_ONE_MODEL) ---------------------------------------------------------------------
class _Rec:
    def __init__(self, log, name):
        self.log, self.name = log, name

    async def start(self):
        pass

    async def feed(self, x):
        self.log.append(("feed", self.name))

    async def stop(self, flush=True):
        self.log.append(("stop", self.name))


def _one_model_manager(monkeypatch, log, fail=()):
    from app.core.config import Settings
    from app.stt import manager as mg
    from app.stt import models
    for k in ("cohere", "whisper-turbo"):
        monkeypatch.setitem(models.FACTORIES, k, lambda cfg, key, progress: object())
    m = mg.SessionManager(Settings(stt_one_model=True))

    async def build(self, ch):
        self.mgr.check_engine(self.settings, self)
        if self.settings.local_model in fail:
            raise RuntimeError("no memory")
        log.append(("load", self.settings.local_model))
        return _Rec(log, self.settings.local_model)
    monkeypatch.setattr(mg.CaptionSession, "_build", build)
    return m


def test_live_switch_finishes_the_old_model_before_loading_the_new_one(monkeypatch):
    import asyncio

    from app.stt.types import SessionSettings
    log = []
    m = _one_model_manager(monkeypatch, log)

    async def run():
        s = m.create(SessionSettings(local_model="c-fixed-1200"))
        await s.begin(1)
        await s.apply_settings(SessionSettings(local_model="w-fixed-900"))
        return s
    s = asyncio.run(run())
    assert log == [("load", "c-fixed-1200"), ("stop", "c-fixed-1200"), ("load", "w-fixed-900")]
    assert s.channels[1].rec.name == "w-fixed-900"


def test_failed_switch_goes_back_to_the_model_that_worked(monkeypatch):
    import asyncio

    import pytest

    from app.stt.types import SessionSettings
    m = _one_model_manager(monkeypatch, [], fail=("w-fixed-900",))

    async def run():
        s = m.create(SessionSettings(local_model="c-fixed-1200"))
        await s.begin(1)
        with pytest.raises(Exception):
            await s.apply_settings(SessionSettings(local_model="w-fixed-900"))
        return s
    s = asyncio.run(run())
    assert s.settings.local_model == "c-fixed-1200" and s.channels[1].rec.name == "c-fixed-1200"
    assert s.status["state"] == "listening"


def test_second_tester_cannot_pull_the_model_away(monkeypatch):
    import asyncio

    import pytest

    from app.stt.manager import EngineUnavailable
    from app.stt.types import SessionSettings
    m = _one_model_manager(monkeypatch, [])

    async def run():
        a = m.create(SessionSettings(local_model="c-fixed-1200"))
        a.channels[1].ingest_active = True
        await a.begin(1)
        m.check_engine(SessionSettings(local_model="c-smart-600"))  # same model, other timing: fine
        with pytest.raises(EngineUnavailable, match="Someone is testing Cohere"):
            m.check_engine(SessionSettings(local_model="w-fixed-900"))
        await a.end()
        m.check_engine(SessionSettings(local_model="w-fixed-900"))  # free again once they stopped
    asyncio.run(run())


def test_a_model_still_loading_is_unloaded_before_the_next_one(monkeypatch):
    import asyncio
    import time

    from app.core.config import Settings
    from app.stt import models
    held, most = set(), []

    class Fake:
        def __init__(self, key):
            self.key = key
            held.add(key)
            most.append(len(held))

        def close(self):
            held.discard(self.key)

    def factory(cfg, key, progress):
        time.sleep(0.05)
        return Fake(key)
    for k in ("cohere", "whisper-turbo"):
        monkeypatch.setitem(models.FACTORIES, k, factory)
    m = models.LocalModels(Settings(stt_one_model=True))

    async def run():
        await asyncio.gather(m.ensure("cohere"), m.ensure("whisper-turbo"))
    asyncio.run(run())
    assert most == [1, 1] and held == {"whisper-turbo"}
    assert m.status("cohere")["state"] == "unloaded" and m.status("whisper-turbo")["state"] == "ready"
