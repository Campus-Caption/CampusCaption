"""End-to-end checks of the server: pages, session API, lecturer password, students' phones, two microphones,
no audio on disk, desktop overlay. Speech models are replaced by FakeEngine (see conftest.py)."""
import ast
import builtins
import io
import json
import os
import re
import tempfile
import time
import wave
from pathlib import Path

import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect

from app import desktop_overlay
from app.config import Settings, get_settings
from app.stt import recognizers
from tests.fakes import pcm16, silence, speech

ROOT = Path(__file__).resolve().parent.parent
WAV = Path(__file__).parent / "data" / "speech_en.wav"
SECRET = "s3cret-for-tests"


class EnergyVad:
    """Deterministic stand-in for Silero, so these tests don't depend on what the VAD model calls speech."""

    def prob(self, frame: np.ndarray) -> float:
        return 0.95 if float(np.sqrt(np.mean(frame ** 2))) > 0.02 else 0.02


def new_session(client, headers=None) -> dict:
    r = client.post("/api/captions/session", headers=headers or {})
    assert r.status_code == 200, r.text
    return r.json()


def session_obj(client, sid):
    return client.app.state.captions.get(sid)


def final(text, utt=1):
    return {"type": "final", "utterance": utt, "text": text, "start": 0.0, "end": 1.0, "latency": 0.1}


def stream(client, sid, pcm: bytes, mic=1):
    """Send audio on one microphone socket and wait until the server has captioned all of it."""
    with client.websocket_connect(f"/api/captions/ws/ingest/{sid}?mic={mic}") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_json({"type": "start"})
        assert ws.receive_json()["type"] == "started"
        for i in range(0, len(pcm), 3200):
            ws.send_bytes(pcm[i:i + 3200])
        ws.send_json({"type": "stop"})
        while ws.receive_json()["type"] != "stopped":
            pass


# ------------------------------------------------------------------ pages and API
def test_pages_and_every_static_file_they_use_load(client):
    seen, todo = set(), ["/", "/watch"]
    while todo:
        page = client.get(todo.pop())
        assert page.status_code == 200, page.url
        for ref in set(re.findall(r"/static/[\w./-]+", page.text)) - seen:
            seen.add(ref)
            if ref.endswith((".css", ".js")):
                todo.append(ref)
            else:
                assert client.get(ref).status_code == 200, ref
    assert client.get("/").headers["x-frame-options"] == "DENY"
    assert client.get("/api/health").json()["status"] == "ok"


def test_engines_list_only_local_models(client):
    data = client.get("/api/captions/engines").json()
    assert [m["id"] for m in data["models"]] == ["nemotron", "parakeet", "whisper-turbo", "whisper-small", "voxtral"]
    assert "never recorded or sent to third parties" in data["privacy"]
    assert data["auth_required"] is False


def test_session_settings_switch_and_validation(client):
    sid = new_session(client)["session_id"]
    r = client.patch(f"/api/captions/session/{sid}/settings", json={"local_model": "whisper-small", "language": "en"})
    assert r.status_code == 200 and r.json()["settings"]["local_model"] == "whisper-small"
    assert client.patch(f"/api/captions/session/{sid}/settings", json={"language": "klingon!"}).status_code == 422
    assert client.patch(f"/api/captions/session/{sid}/settings", json={"local_model": "gpt-4o"}).status_code == 422
    r = client.patch(f"/api/captions/session/{sid}/settings", json={"speakers": ["  Prof. ", ""]})
    assert r.json()["settings"]["speakers"] == ["Prof.", "Audience"]
    assert client.get("/api/captions/session/nope").status_code == 404


@pytest.mark.skipif(not WAV.exists(), reason="tests/data/speech_en.wav missing")
def test_microphone_audio_becomes_captions_and_transcript(client):
    sid = new_session(client)["session_id"]
    with wave.open(str(WAV)) as w:
        pcm = b"\x00\x00" * 8000 + w.readframes(w.getnframes()) + b"\x00\x00" * 24000
    with client.websocket_connect(f"/api/captions/ws/listen/{sid}") as lis:
        assert lis.receive_json()["type"] == "snapshot"
        stream(client, sid, pcm)
        ev = lis.receive_json()
        while ev.get("type") != "final":
            ev = lis.receive_json()
    assert ev["text"]
    r = client.get(f"/api/captions/session/{sid}/transcript")
    assert r.headers["content-type"].startswith("text/plain") and ev["text"] in r.text


def test_clear_removes_text_including_the_sentence_being_spoken(client):
    sid = new_session(client)["session_id"]
    s = session_obj(client, sid)
    s._on_event(final("Hello there."), s.channels[1], 1)
    s._on_event({"type": "partial", "utterance": 2, "committed": "half a", "tentative": "sentence"}, s.channels[1], 1)
    assert client.post(f"/api/captions/session/{sid}/clear").status_code == 200
    s._on_event(final("half a sentence again.", 2), s.channels[1], 1)  # was on screen when Clear was pressed
    s._on_event(final("Next one.", 3), s.channels[1], 1)
    assert [u.text for u in s.history] == ["Next one."]
    snap = client.get(f"/api/captions/session/{sid}").json()
    assert snap["cleared_upto"] == 2  # phones that keep scrollback drop what was cleared


# ------------------------------------------------------------------ lecturer password
@pytest.fixture()
def protected(monkeypatch):
    monkeypatch.setattr(get_settings(), "lecturer_secret", SECRET, raising=False)


def test_control_endpoints_need_the_password_but_viewing_does_not(client, protected):
    assert client.post("/api/captions/session").status_code == 401
    assert client.post("/api/captions/session", headers={"X-Lecturer-Secret": "wrong"}).status_code == 401
    ok = {"X-Lecturer-Secret": SECRET}
    data = new_session(client, ok)
    sid = data["session_id"]
    calls = [("patch", f"/api/captions/session/{sid}/settings", {"json": {"language": "en"}}),
             ("post", f"/api/captions/session/{sid}/clear", {}),
             ("get", f"/api/captions/session/{sid}/transcript", {})]
    for method, url, kw in calls:
        assert getattr(client, method)(url, **kw).status_code == 401, url
        assert getattr(client, method)(url, headers=ok, **kw).status_code == 200, url
    # students: join, QR, short link and live feed without the password
    assert client.get(f"/api/captions/join/{data['code']}").status_code == 200
    assert client.get(f"/api/captions/session/{sid}/qr.svg").status_code == 200
    assert client.get(f"/j/{data['code']}", follow_redirects=False).status_code == 303
    with client.websocket_connect(f"/api/captions/ws/listen/{sid}?words=100") as ws:
        assert ws.receive_json()["type"] == "snapshot"
    assert client.delete(f"/api/captions/session/{sid}").status_code == 401
    assert client.delete(f"/api/captions/session/{sid}", headers=ok).status_code == 200


def test_microphone_stream_needs_the_password(client, protected):
    sid = new_session(client, {"X-Lecturer-Secret": SECRET})["session_id"]
    with client.websocket_connect(f"/api/captions/ws/ingest/{sid}") as ws:
        ws.send_json({"type": "auth", "secret": "wrong"})
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
        assert exc.value.code == 4401
    with client.websocket_connect(f"/api/captions/ws/ingest/{sid}") as ws:
        ws.send_json({"type": "auth", "secret": SECRET})
        assert ws.receive_json()["type"] == "ready"


# ------------------------------------------------------------------ students' phones
def test_room_code_join_link_and_qr(client, monkeypatch):
    monkeypatch.setattr(get_settings(), "public_url", "http://10.0.0.5:8080/", raising=False)
    data = new_session(client)
    code = data["code"].replace("-", "")
    assert re.fullmatch(r"[A-HJ-NP-Z2-9]{3}-[A-HJ-NP-Z2-9]{3}", data["code"])
    assert data["join_url"] == f"http://10.0.0.5:8080/j/{code}"
    for variant in (code.lower(), data["code"], f" {code[:3]} {code[3:]} "):
        assert client.get(f"/api/captions/join/{variant}").json()["session_id"] == data["session_id"]
    r = client.get(f"/j/{code}", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == f"/watch?session={data['session_id']}"
    qr = client.get(f"/api/captions/session/{data['session_id']}/qr.svg")
    assert qr.headers["content-type"].startswith("image/svg+xml") and qr.text.lstrip().startswith("<svg")
    client.delete(f"/api/captions/session/{data['session_id']}")
    assert client.get(f"/api/captions/join/{code}").status_code == 404  # ended sessions can't be joined


def test_late_phones_get_the_last_words_and_the_console_the_last_20_sentences(client):
    sid = new_session(client)["session_id"]
    s = session_obj(client, sid)
    for i in range(1, 26):
        s._on_event(final(f"Sentence {i}.", i), s.channels[1], 1)  # 2 words each
    with client.websocket_connect(f"/api/captions/ws/listen/{sid}?words=10") as ws:
        assert [h["utterance"] for h in ws.receive_json()["history"]] == list(range(21, 26))
    with client.websocket_connect(f"/api/captions/ws/listen/{sid}") as ws:
        assert [h["utterance"] for h in ws.receive_json()["history"]] == list(range(6, 26))


def test_public_base_url(monkeypatch):
    from app import config
    make = lambda **kw: Settings(_env_file=None, **kw)  # noqa: E731
    monkeypatch.setattr(config, "lan_ip", lambda: "192.168.1.20")
    monkeypatch.delenv("HOST")  # conftest pins it to 127.0.0.1
    assert make().host == "0.0.0.0"  # phones can reach the server by default
    assert make(public_url="https://captions.example.org/").public_base_url() == "https://captions.example.org"
    assert make(host="127.0.0.1").public_base_url() == ""
    assert make(host="0.0.0.0", port=9000).public_base_url() == "http://192.168.1.20:9000"


# ------------------------------------------------------------------ two microphones
def test_two_mics_are_captioned_separately_with_speaker_labels(client, monkeypatch):
    monkeypatch.setattr(recognizers, "SileroVad", EnergyVad)
    sid = new_session(client)["session_id"]
    s = session_obj(client, sid)
    with client.websocket_connect(f"/api/captions/ws/ingest/{sid}?mic=2") as m2:
        assert m2.receive_json()["type"] == "ready"
        m2.send_json({"type": "start"})
        assert m2.receive_json()["type"] == "started"
        stream(client, sid, pcm16(np.concatenate([silence(0.3), speech(2.0), silence(1.5)])), mic=1)
        with client.websocket_connect(f"/api/captions/ws/ingest/{sid}?mic=3") as m3:
            with pytest.raises(WebSocketDisconnect):
                m3.receive_json()  # only two microphone slots
    assert s.multi_mic and s.history[-1].speaker == 1

    s._on_event(final("Today we talk about backpropagation.", 10), s.channels[1], 1)
    s._on_event(final("today we talk about back propagation", 10), s.channels[2], 1)  # mic 2 overheard mic 1
    s._on_event(final("Why is the gradient negative?", 11), s.channels[2], 1)
    text = client.get(f"/api/captions/session/{sid}/transcript").text.splitlines()
    assert text[-2:] == ["Lecturer: Today we talk about backpropagation.", "Audience: Why is the gradient negative?"]


# ------------------------------------------------------------------ privacy: audio only in RAM
def _files(*roots: Path) -> dict[str, tuple[int, int]]:
    out = {}
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in {".git", "__pycache__", ".pytest_cache", ".venv"}]
            for name in filenames:
                try:
                    st = os.stat(os.path.join(dirpath, name))
                except OSError:
                    continue
                out[os.path.join(dirpath, name)] = (st.st_size, st.st_mtime_ns)
    return out


def test_streaming_audio_writes_nothing_to_disk_or_logs(client, monkeypatch, caplog):
    monkeypatch.setattr(recognizers, "SileroVad", EnergyVad)
    caplog.set_level("DEBUG")
    sid = new_session(client)["session_id"]
    watched = (Path(tempfile.gettempdir()), ROOT, Path(get_settings().stt_model_dir))
    before = _files(*watched)

    writes: list[str] = []
    real_open = builtins.open

    def spy_open(file, mode="r", *a, **kw):
        if isinstance(file, (str, bytes, os.PathLike)) and any(c in str(mode) for c in "wax+"):
            writes.append(os.fsdecode(file))
        return real_open(file, mode, *a, **kw)

    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(io, "open", spy_open)
    pcm = pcm16(np.concatenate([silence(0.5), speech(3.0), silence(1.5)]))
    stream(client, sid, pcm)
    monkeypatch.undo()

    assert session_obj(client, sid).history, "no captions were produced, so the test proved nothing"
    assert writes == []
    after = _files(*watched)
    assert sorted(p for p, meta in after.items() if before.get(p) != meta) == []
    assert pcm[16000:16064].hex() not in caplog.text and "\\x" not in caplog.text


# ------------------------------------------------------------------ desktop overlay
class _FakeProc:
    def __init__(self) -> None:
        self.stdin, self.returncode = io.StringIO(), None

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.returncode = 0
        return 0

    def terminate(self):
        self.returncode = -15


def test_desktop_overlay_opens_streams_and_closes_with_the_session(client, monkeypatch):
    procs = []
    monkeypatch.setattr(desktop_overlay, "desktop_overlay_available", lambda: True)
    monkeypatch.setattr(desktop_overlay.subprocess, "Popen", lambda *a, **kw: procs.append(_FakeProc()) or procs[-1])
    sid = new_session(client)["session_id"]
    assert client.post(f"/api/captions/session/{sid}/desktop-overlay").json() == {
        "available": True, "open": True, "session_id": sid}
    deadline = time.monotonic() + 1
    while '"snapshot"' not in procs[0].stdin.getvalue() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert '"snapshot"' in procs[0].stdin.getvalue()
    assert client.delete(f"/api/captions/session/{sid}").status_code == 200
    assert procs[0].returncode is not None
    assert client.get("/api/captions/engines").json()["desktop_overlay"]["open"] is False


def test_desktop_overlay_state_and_remote_launcher(client):
    st = desktop_overlay.CaptionOverlayState()
    st.apply({"type": "snapshot", "settings": {"speakers": ["Prof", "Student"], "multi_mic": True},
              "history": [{"utterance": 1, "text": "Hello class.", "speaker": 1}],
              "live": [{"utterance": 2, "committed": "Any", "tentative": "questions", "speaker": 2}]})
    assert [(i["prefix"], i["text"]) for i in st.visible_items()] == [("[Prof] ", "Hello class."),
                                                                     ("[Student] ", "Any questions")]
    assert st.apply({"type": "clear"}) and st.visible_items() == []

    # server on another machine: the laptop runs the script straight from the server, with the address filled in
    res = client.get("/api/captions/overlay.py")
    assert "attachment" not in res.headers.get("content-disposition", "")  # shown, never a file download
    tree = ast.parse(res.text)
    values = {n.targets[0].id: n.value.value for n in tree.body
              if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and isinstance(n.value, ast.Constant)}
    assert values["REMOTE_URL"] == "http://testserver" and values["REMOTE_SESSION"] == ""
    imported = {a.name.split(".")[0] for n in tree.body if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module.split(".")[0] for n in tree.body if isinstance(n, ast.ImportFrom) and n.module}
    assert "app" not in imported  # runs on a laptop without this project

    # the bar asks which session is running: the newest one
    assert client.get("/api/captions/current").json() == {"session_id": None}
    sid = new_session(client)["session_id"]
    assert client.get("/api/captions/current").json() == {"session_id": sid}


def test_remote_overlay_follows_the_running_session():
    import queue
    import urllib.error

    snap = {"type": "snapshot", "history": [{"utterance": 1, "text": "Hallo.", "speaker": 1}], "live": []}
    replies = {"current": [{"session_id": None}, {"session_id": "a"}, {"session_id": "a"}, {"session_id": "b"}],
               "a": [snap, 404], "b": [snap]}
    stop = desktop_overlay.threading.Event()

    def opener(url, timeout):
        key = "current" if url.endswith("/current") else url.rsplit("/", 1)[1]
        reply = replies[key].pop(0)
        if not replies["b"]:
            stop.set()
        if reply == 404:
            raise urllib.error.HTTPError(url, 404, "gone", {}, None)
        return io.BytesIO(json.dumps(reply).encode())

    q: queue.Queue = queue.Queue()
    desktop_overlay.follow_current("http://localhost:8080", q, interval=0, check_every=0, stop=stop, opener=opener)
    st = desktop_overlay.CaptionOverlayState()
    kinds = []
    while not q.empty():
        ev = q.get_nowait()
        kinds.append(ev["type"])
        st.apply(ev)
    # waits, shows session a, clears when it ends, then shows session b by itself
    assert kinds == ["status", "status", "snapshot", "clear", "status", "status", "snapshot"]
    assert [i["text"] for i in st.visible_items()] == ["Hallo."]


def test_remote_overlay_polls_until_the_session_ends():
    import queue
    import urllib.error

    snap = {"type": "snapshot", "history": [{"utterance": 1, "text": "Hallo.", "speaker": 1}], "live": []}
    replies = [snap, snap, 404]

    def opener(url, timeout):
        reply = replies.pop(0)
        if reply == 404:
            raise urllib.error.HTTPError(url, 404, "gone", {}, None)
        return io.BytesIO(json.dumps(reply).encode())

    q: queue.Queue = queue.Queue()
    desktop_overlay.poll_session("http://localhost:8080", "s", q, interval=0, opener=opener)
    assert [q.get_nowait()["type"] for _ in range(q.qsize())] == ["snapshot", "ended"]  # repeat skipped


def test_remote_overlay_reuses_one_connection():
    """Through an SSH tunnel every new connection is a new SSH channel; polling ~3x a second with a fresh connection
    each time ran the tunnel out of open files. The bar must keep one connection open, and reconnect if it drops."""
    import http.server
    import threading
    import urllib.error

    clients: list = []

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # keep-alive

        def setup(self):
            super().setup()
            clients.append(self.client_address)

        def do_GET(self):
            body = b'{"session_id": null}' if self.path.endswith("/current") else b"{}"
            self.send_response(404 if self.path.endswith("/gone") else 200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    opener = desktop_overlay.KeepAliveOpener()
    try:
        for _ in range(20):
            with opener(f"{base}/api/captions/current", timeout=5) as resp:
                assert json.loads(resp.read()) == {"session_id": None}
        assert len(clients) == 1  # twenty requests, one connection

        with pytest.raises(urllib.error.HTTPError) as err:
            opener(f"{base}/api/captions/session/gone", timeout=5)
        assert err.value.code == 404  # the pollers treat 404 as "session ended"

        opener._conn.sock.close()  # the tunnel or server dropped the connection: the next request reconnects
        with opener(f"{base}/api/captions/current", timeout=5) as resp:
            assert json.loads(resp.read()) == {"session_id": None}
        assert len(clients) == 2
    finally:
        opener.close()
        server.shutdown()
