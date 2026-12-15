from contextlib import asynccontextmanager
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.api.routes import popout
from app.main import app

HOST = "127.0.0.1:8080"
HEADERS = {"host": HOST, "origin": f"http://{HOST}"}


@pytest.fixture
def desktop(monkeypatch):
    writer = Mock()

    @asynccontextmanager
    async def fake_window():
        yield Mock(), writer

    monkeypatch.setattr(popout, "platform", "win32")
    monkeypatch.setattr(popout, "caption_window", fake_window)
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        sid = client.post("/api/captions/session").json()["session_id"]
        yield client, f"/api/captions/ws/popout/{sid}", writer


def test_popout_only_accepts_local_overlay_for_existing_session(desktop):
    client, path, writer = desktop
    for headers in [
        {"host": HOST},
        {**HEADERS, "origin": "http://localhost:9000"},
        {"host": "example.org", "origin": "http://example.org"},
    ]:
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(path, headers=headers):
                pytest.fail("Unexpected desktop access")
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(path + "-unknown", headers=HEADERS):
            pytest.fail("Unexpected session")
    remote = TestClient(app, client=("192.0.2.1", 50000))
    with pytest.raises(WebSocketDisconnect):
        with remote.websocket_connect(path, headers=HEADERS):
            pytest.fail("Remote desktop access")
    writer.send.assert_not_called()


def test_transparent_popout_forwards_caption_updates_and_rejects_invalid_sizes(desktop):
    client, path, writer = desktop
    with client.websocket_connect(path, headers=HEADERS) as ws:
        ws.send_json({"text": "[Lecturer] Guten Morgen!\n[Audience] Chào bạn", "size": 40, "lines": 3})
        ws.send_json({"text": "", "size": 44, "lines": 1})
        ws.send_json({"text": "invalid", "size": 500, "lines": 1})
        with pytest.raises(WebSocketDisconnect) as error:
            ws.receive_text()
        assert error.value.code == 4400
    assert [call.args[0] for call in writer.send.call_args_list] == [
        ("[Lecturer] Guten Morgen!\n[Audience] Chào bạn", 40, 3),
        ("", 44, 1),
    ]
