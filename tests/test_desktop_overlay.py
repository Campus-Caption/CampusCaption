import io
import json
import time

import pytest

from app import desktop_overlay as mod
from app.core.config import get_settings


@pytest.fixture(autouse=True)
def _no_secret_by_default(monkeypatch):
    monkeypatch.setenv("LECTURER_SECRET", "")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class _FakePipe(io.StringIO):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def write(self, s: str) -> int:
        self.lines.append(s)
        return super().write(s)

    def flush(self) -> None:
        pass


class _FakeProc:
    def __init__(self) -> None:
        self.stdin = _FakePipe()
        self.returncode: int | None = None
        self.terminated = False

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        self.returncode = 0
        return 0

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -15


def test_caption_overlay_state_lifecycle():
    st = mod.CaptionOverlayState(max_history=3)
    assert st.apply({
        "type": "snapshot",
        "settings": {"speakers": ["Prof", "Student"], "multi_mic": False},
        "history": [{"utterance": 1, "text": "Hello class.", "speaker": 1}],
        "live": [{"utterance": 2, "committed": "Today we", "tentative": "study", "speaker": 1}],
        "status": {"state": "listening"},
    })
    items = st.visible_items()
    assert [i["text"] for i in items] == ["Hello class.", "Today we study"]
    assert items[0]["live"] is False and items[1]["live"] is True
    assert items[0]["prefix"] == ""

    # Multi-mic speaker labels appear once multi_mic is True
    st.apply({"type": "settings", "settings": {"speakers": ["Prof", "Student"], "multi_mic": True}})
    st.apply({"type": "final", "utterance": 2, "text": "Today we study AI.", "speaker": 1})
    st.apply({"type": "final", "utterance": 3, "text": "Any questions?", "speaker": 2})
    items = st.visible_items()
    assert items[1]["prefix"] == "[Prof] "
    assert items[2]["prefix"] == "[Student] "

    # Revise updates finalized sentence
    assert st.apply({"type": "revise", "utterance": 3, "text": "Any questions so far?"})
    assert st.visible_items()[-1]["text"] == "Any questions so far?"

    # Clear empties sentences
    assert st.apply({"type": "clear"})
    assert st.visible_items() == []


def test_desktop_overlay_api_open_update_close(client, monkeypatch):
    procs: list[_FakeProc] = []

    def fake_popen(*args, **kwargs):
        p = _FakeProc()
        procs.append(p)
        return p

    monkeypatch.setattr(mod, "desktop_overlay_available", lambda: True)
    monkeypatch.setattr(mod.subprocess, "Popen", fake_popen)

    eng = client.get("/api/captions/engines").json()
    assert eng["desktop_overlay"] == {"available": True, "open": False, "session_id": None}

    sid = client.post("/api/captions/session").json()["session_id"]

    # Open desktop overlay
    r = client.post(f"/api/captions/session/{sid}/desktop-overlay", json={"theme": "transparent", "lines": 2})
    assert r.status_code == 200
    assert r.json() == {"available": True, "open": True, "session_id": sid}
    assert len(procs) == 1

    # Calling again for same session reuses process and sends config update
    r2 = client.post(f"/api/captions/session/{sid}/desktop-overlay", json={"theme": "dark", "size": 48})
    assert r2.status_code == 200
    assert len(procs) == 1

    # Verify config + snapshot JSON lines were piped to stdin
    deadline = time.monotonic() + 1.0
    while len(procs[0].stdin.lines) < 3 and time.monotonic() < deadline:
        time.sleep(0.02)
    sent = [json.loads(line) for line in procs[0].stdin.lines]
    types = [ev["type"] for ev in sent]
    assert "config" in types
    assert "snapshot" in types

    # Close desktop overlay
    rc = client.delete("/api/captions/desktop-overlay")
    assert rc.status_code == 200
    assert rc.json()["open"] is False
    assert procs[0].returncode == 0


def test_desktop_overlay_closes_when_session_ends(client, monkeypatch):
    procs: list[_FakeProc] = []
    monkeypatch.setattr(mod, "desktop_overlay_available", lambda: True)
    monkeypatch.setattr(mod.subprocess, "Popen", lambda *a, **kw: (procs.append(_FakeProc()) or procs[-1]))

    sid = client.post("/api/captions/session").json()["session_id"]
    assert client.post(f"/api/captions/session/{sid}/desktop-overlay").json()["open"] is True

    assert client.delete(f"/api/captions/session/{sid}").status_code == 200
    assert procs[0].returncode == 0
    assert client.get("/api/captions/engines").json()["desktop_overlay"]["open"] is False


def test_desktop_overlay_unavailable_returns_409(client, monkeypatch):
    monkeypatch.setattr(mod, "desktop_overlay_available", lambda: False)
    sid = client.post("/api/captions/session").json()["session_id"]
    r = client.post(f"/api/captions/session/{sid}/desktop-overlay")
    assert r.status_code == 409
    assert r.json()["detail"]["code"] == "desktop_overlay_unavailable"


def test_desktop_overlay_requires_lecturer_secret_when_set(client, monkeypatch):
    monkeypatch.setattr(mod, "desktop_overlay_available", lambda: True)
    monkeypatch.setattr(mod.subprocess, "Popen", lambda *a, **kw: _FakeProc())
    monkeypatch.setenv("LECTURER_SECRET", "top-secret")
    get_settings.cache_clear()
    try:
        sid = client.post("/api/captions/session", headers={"X-Lecturer-Secret": "top-secret"}).json()["session_id"]
        assert client.post(f"/api/captions/session/{sid}/desktop-overlay").status_code == 401
        r = client.post(
            f"/api/captions/session/{sid}/desktop-overlay",
            headers={"X-Lecturer-Secret": "top-secret"},
        )
        assert r.status_code == 200
        assert client.delete("/api/captions/desktop-overlay").status_code == 401
        assert client.delete("/api/captions/desktop-overlay", headers={"X-Lecturer-Secret": "top-secret"}).status_code == 200
    finally:
        monkeypatch.delenv("LECTURER_SECRET", raising=False)
        get_settings.cache_clear()
