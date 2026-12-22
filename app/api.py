"""HTTP + WebSocket API: session control (lecturer), caption feed (everyone), microphone audio in."""
import asyncio
import hmac
import io
import json
import logging
import time

import segno
from fastapi import APIRouter, Depends, HTTPException, Query, Request, WebSocket
from fastapi.responses import PlainTextResponse, Response
from pydantic import BaseModel, Field, ValidationError

from app.config import get_settings, url_is_loopback
from app.desktop_overlay import DesktopOverlayManager, launcher_source
from app.stt.manager import LOST_FOR_S, CaptionSession, EngineUnavailable, SessionManager, TooManySessions, format_code
from app.stt.terms import UnreadableSlides, read_slides
from app.stt.types import SessionSettings

log = logging.getLogger("campuscaption.api")
router = APIRouter(prefix="/api")

MAX_FRAME_BYTES = 64 * 1024
MAX_SLIDES_BYTES = 60 * 1024 * 1024
MAX_LISTENERS = 500
MAX_SNAPSHOT_WORDS = 1000
SECRET_HEADER = "X-Lecturer-Secret"
KEY_HEADER = "X-Session-Key"
AUTH_TIMEOUT_S = 5.0
SLIDES_UPLOAD_S = 60
_reading_slides = asyncio.Lock()
BAR_WAIT_S = 60  # the browser may first ask whether it may open the caption bar


# --------------------------------------------------------------------------- request / response bodies
class SessionOut(BaseModel):
    session_id: str
    settings: SessionSettings
    code: str        # room code students type or scan, e.g. K7P-42Q
    join_url: str    # what the QR code opens
    key: str         # sent back with every control request, so lecturers cannot touch each other's sessions


class SessionCreate(BaseModel):
    settings: SessionSettings | None = None


class SettingsPatch(BaseModel):
    """Partial update: only the fields that are sent change."""

    local_model: str | None = None
    language: str | None = Field(None, pattern=r"^(auto|[a-z]{2})$")
    speakers: list[str] | None = None
    terms: list[str] | None = None


class TypedCaption(BaseModel):
    text: str = Field(min_length=1, max_length=300, pattern=r"\S")


# --------------------------------------------------------------------------- helpers / dependencies
def _http(code: int, key: str, message: str) -> HTTPException:
    return HTTPException(status_code=code, detail={"code": key, "message": message})


def get_manager(request: Request) -> SessionManager:
    return request.app.state.captions


def get_desktop(request: Request) -> DesktopOverlayManager:
    return request.app.state.desktop_overlay


def is_local_client(request: Request) -> bool:
    return (request.client.host if request.client else "") in ("127.0.0.1", "::1", "localhost", "testclient")


def require_local_client(request: Request) -> None:
    if not is_local_client(request):
        raise _http(403, "local_only", "Desktop overlay can only be opened from this computer.")


def secret_ok(given: str | None) -> bool:
    """True when no lecturer secret is configured, or `given` matches it (constant-time compare)."""
    expected = get_settings().lecturer_secret
    return not expected or (given is not None and hmac.compare_digest(given.encode(), expected.encode()))


def require_lecturer(request: Request) -> None:
    """Guards control endpoints. The live feed and public status never need the secret."""
    if not secret_ok(request.headers.get(SECRET_HEADER)):
        raise HTTPException(401, {"code": "unauthorized", "message": "Lecturer password required."},
                            headers={"WWW-Authenticate": "LecturerSecret"})


def any_session(session_id: str, manager: SessionManager = Depends(get_manager)) -> CaptionSession:
    s = manager.get(session_id)
    if s is None:
        raise _http(404, "no_session", "Session not found.")
    return s


def owned_session(request: Request, _: None = Depends(require_lecturer),
                  s: CaptionSession = Depends(any_session)) -> CaptionSession:
    """The session, if the request comes from the lecturer who started it (students know its id, not its key)."""
    if not hmac.compare_digest(request.headers.get(KEY_HEADER, "").encode(), s.key.encode()):
        raise _http(403, "not_yours", "This session belongs to another lecturer.")
    return s


def public_base(request: Request) -> str:
    """Where students reach this server: PUBLIC_URL / the LAN address, else the address the lecturer used."""
    return get_settings().public_base_url() or str(request.base_url).rstrip("/")


def join_url(request: Request, s: CaptionSession) -> str:
    return f"{public_base(request)}/j/{s.code}"


def _out(s: CaptionSession, request: Request) -> SessionOut:
    return SessionOut(session_id=s.id, key=s.key, settings=s.settings, code=format_code(s.code), join_url=join_url(request, s))


# --------------------------------------------------------------------------- info
@router.get("/health")
def health():
    return {"status": "ok", "service": "CampusCaption"}


@router.get("/captions/engines")
def engines(request: Request, manager: SessionManager = Depends(get_manager),
            desktop: DesktopOverlayManager = Depends(get_desktop)):
    base = public_base(request)
    st = desktop.status() if is_local_client(request) else {"available": False, "open": False, "session_id": None}
    # lan_ready is False when the join link would point at 127.0.0.1, which a phone cannot open
    return {**manager.engines(), "auth_required": bool(get_settings().lecturer_secret),
            "public_url": base, "lan_ready": not url_is_loopback(base), "desktop_overlay": st}


# --------------------------------------------------------------------------- sessions
@router.post("/captions/session", response_model=SessionOut, dependencies=[Depends(require_lecturer)])
async def start_session(request: Request, body: SessionCreate | None = None,
                        manager: SessionManager = Depends(get_manager)):
    settings = (body.settings if body else None) or manager.default_settings()
    try:
        manager.check_engine(settings)
        session = manager.create(settings)
    except EngineUnavailable as exc:
        raise _http(409, "engine_unavailable", str(exc))
    except TooManySessions:
        raise _http(429, "too_many_sessions", "Too many caption sessions are already running.")
    manager.models.warm(settings.local_model)
    return _out(session, request)


@router.get("/captions/join/{code}")
def join(code: str, manager: SessionManager = Depends(get_manager)):
    """Public: the room code a student typed -> the session to watch."""
    s = manager.by_code(code)
    if s is None:
        raise _http(404, "no_session", "No lecture with this code is running.")
    return {"session_id": s.id, "code": format_code(s.code)}


@router.get("/captions/session/{session_id}")
def session_info(s: CaptionSession = Depends(any_session)):
    """Public session status and recent sentences, for clients that poll instead of using the WebSocket."""
    return s.snapshot()


@router.get("/captions/session/{session_id}/qr.svg")
def join_qr(request: Request, s: CaptionSession = Depends(any_session)):
    """Public QR code of the students' join link (a regular QR code: many phones cannot read Micro QR)."""
    buf = io.BytesIO()
    segno.make_qr(join_url(request, s), error="m").save(buf, kind="svg", xmldecl=False, scale=8, border=2,
                                                        dark="#000000", light="#ffffff")
    return Response(buf.getvalue(), media_type="image/svg+xml", headers={"Cache-Control": "no-store"})


@router.patch("/captions/session/{session_id}/settings", response_model=SessionOut)
async def patch_settings(patch: SettingsPatch, request: Request, s: CaptionSession = Depends(owned_session)):
    try:
        new = SessionSettings(**{**s.settings.model_dump(), **patch.model_dump(exclude_none=True)})
    except ValidationError as exc:
        raise _http(422, "invalid_settings", "; ".join(e["msg"] for e in exc.errors()))
    try:
        await s.apply_settings(new)
    except EngineUnavailable as exc:
        raise _http(409, "engine_unavailable", str(exc))
    return _out(s, request)


@router.post("/captions/session/{session_id}/clear")
def clear(s: CaptionSession = Depends(owned_session)):
    s.clear()
    return {"ok": True}


@router.post("/captions/session/{session_id}/say")
def say(body: TypedCaption, s: CaptionSession = Depends(owned_session)):
    """Show a typed line as a caption, e.g. when a microphone fails."""
    s.say(body.text)
    return {"ok": True}


@router.get("/captions/session/{session_id}/audience")
def audience(s: CaptionSession = Depends(owned_session)):
    """For the lecturer only: how many students are reading and how many can't follow."""
    return s.audience()


@router.post("/captions/terms", dependencies=[Depends(require_lecturer)])
async def slides_to_terms(request: Request):
    """Technical terms of a .pptx / .pdf sent as the request body. The file is read in memory and forgotten
    (a multipart upload would be spooled to disk)."""
    async def body() -> bytes:
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_SLIDES_BYTES:
                raise _http(413, "too_large", "This file is too large (60 MB at most).")
        return bytes(data)

    if _reading_slides.locked():  # nobody waits in line with 60 MB in memory
        raise _http(429, "busy", "Somebody else is adding slides right now. Try again in a moment.")
    async with _reading_slides:
        try:
            data = await asyncio.wait_for(body(), SLIDES_UPLOAD_S)
            return {"terms": await asyncio.to_thread(read_slides, data)}
        except asyncio.TimeoutError:
            raise _http(408, "too_slow", "The upload took too long.")
        except UnreadableSlides as exc:
            raise _http(422, "unreadable_slides", str(exc))


@router.delete("/captions/session/{session_id}")
async def end_session(s: CaptionSession = Depends(owned_session), manager: SessionManager = Depends(get_manager),
                      desktop: DesktopOverlayManager = Depends(get_desktop)):
    await s.end(flush=False)
    s.broadcast({"type": "ended"})
    await desktop.close(session_id=s.id)
    manager.sessions.pop(s.id, None)
    return {"ok": True}


# --------------------------------------------------------------------------- desktop overlay
@router.post("/captions/session/{session_id}/desktop-overlay", dependencies=[Depends(require_local_client)])
async def open_desktop_overlay(s: CaptionSession = Depends(owned_session),
                               desktop: DesktopOverlayManager = Depends(get_desktop)):
    """Open the native transparent desktop caption bar on this computer."""
    try:
        return await desktop.open(s)
    except RuntimeError as exc:
        raise _http(409, "desktop_overlay_unavailable", str(exc))


@router.delete("/captions/desktop-overlay", dependencies=[Depends(require_lecturer), Depends(require_local_client)])
async def close_desktop_overlay(desktop: DesktopOverlayManager = Depends(get_desktop)):
    return await desktop.close()


@router.get("/captions/current", dependencies=[Depends(require_local_client)])
def current_session(manager: SessionManager = Depends(get_manager)):
    """The session the remote caption bar should show: the newest one with a microphone on, else the newest."""
    sessions = list(manager.sessions.values())
    s = next((s for s in reversed(sessions) if s.ingest_active), sessions[-1] if sessions else None)
    return {"session_id": s.id if s else None}


@router.post("/captions/session/{session_id}/remote-overlay", dependencies=[Depends(require_local_client)])
def expect_remote_overlay(request: Request, s: CaptionSession = Depends(owned_session)):
    """The lecturer just clicked "Desktop overlay" on another computer: the next caption bar that does not say which
    lecture it wants gets this one. Laptops set up before links named the lecture open such a bar."""
    request.app.state.bar_expected = (s.id, time.monotonic())
    return {"ok": True}


@router.get("/captions/overlay.py", dependencies=[Depends(require_local_client)])
def desktop_overlay_script(request: Request, session: str = Query("", pattern=r"^[0-9a-f-]{0,36}$")):
    """The caption bar for the lecturer's own computer, for when this server cannot open a window itself (e.g. a
    GPU machine behind an SSH tunnel). The laptop runs it straight from here, nothing is saved:
    python -c "import urllib.request as u; exec(u.urlopen('http://localhost:8080/api/captions/overlay.py').read())"
    `?session=`: show this lecture. Without it: the one whose button was clicked last, else the newest.
    Only through the tunnel (local clients), like the other overlay endpoints."""
    expected, clicked = getattr(request.app.state, "bar_expected", ("", 0.0))
    if session == expected or not session:
        request.app.state.bar_expected = ("", 0.0)  # used up
        if not session and expected and time.monotonic() - clicked < BAR_WAIT_S:
            session = expected
    return PlainTextResponse(launcher_source(str(request.base_url), session), media_type="text/plain; charset=utf-8",
                             headers={"Cache-Control": "no-store"})


# --------------------------------------------------------------------------- websockets
@router.websocket("/captions/ws/ingest/{session_id}")
async def ws_ingest(ws: WebSocket, session_id: str, mic: int = 1):
    """Browser microphone -> server: binary frames of 16 kHz mono PCM16 little-endian, plus JSON control
    messages ({"type": "start" | "stop" | "ping"}). `?mic=1|2`: each microphone gets its own socket and recognizer.

    The first message must be {"type": "auth", "key": <session key>, "secret": <lecturer password, if one is set>}
    (in the body, so neither appears in access logs); otherwise the socket is closed with 4401 or 4403."""
    manager: SessionManager = ws.app.state.captions
    await ws.accept()
    try:
        msg = json.loads(await asyncio.wait_for(ws.receive_text(), AUTH_TIMEOUT_S))
        auth = msg if isinstance(msg, dict) and msg.get("type") == "auth" else {}
    except Exception:
        auth = {}
    if not secret_ok(str(auth.get("secret", ""))):
        await ws.close(4401)
        return
    session = manager.get(session_id)
    if session is None:
        await ws.close(4404)
        return
    if not hmac.compare_digest(str(auth.get("key", "")).encode(), session.key.encode()):
        await ws.close(4403)
        return
    if mic not in session.channels:
        await ws.close(4422)
        return
    channel = session.channels[mic]
    if channel.ingest_active:
        await ws.close(4409)
        return

    channel.ingest_active = True
    starter: asyncio.Task | None = None

    async def start() -> None:
        try:
            await session.begin(mic)
            await ws.send_json({"type": "started", "mic": mic})
        except Exception as exc:
            if not isinstance(exc, EngineUnavailable):
                log.exception("start failed")
            await ws.send_json({"type": "start_failed", "message": str(exc)[:200]})

    try:
        await ws.send_json({"type": "ready"})
        while True:
            m = await ws.receive()
            if m["type"] == "websocket.disconnect":
                break
            if m.get("bytes") is not None:
                if len(m["bytes"]) > MAX_FRAME_BYTES:
                    await ws.close(1009)
                    break
                await session.feed(m["bytes"], mic)
            elif m.get("text"):
                try:
                    cmd = json.loads(m["text"]).get("type")
                except json.JSONDecodeError:
                    continue
                if cmd == "start" and (starter is None or starter.done()):
                    starter = asyncio.create_task(start())
                elif cmd == "stop":
                    if starter and not starter.done():
                        starter.cancel()
                    await session.end(flush=True, mic=mic)
                    await ws.send_json({"type": "stopped", "mic": mic})
                elif cmd == "ping":
                    await ws.send_json({"type": "pong", "stats": session.stats(mic)})
    except Exception:
        log.debug("ingest connection closed", exc_info=True)
    finally:
        channel.ingest_active = False
        if starter and not starter.done():
            starter.cancel()
        await session.end(flush=True, mic=mic)


@router.websocket("/captions/ws/listen/{session_id}")
async def ws_listen(ws: WebSocket, session_id: str, words: int = 0):
    """Public caption feed for the console and students' phones. `?words=100` (phones): the first snapshot holds
    the last sentences totalling at least that many words instead of the last 20 sentences."""
    manager: SessionManager = ws.app.state.captions
    await ws.accept()
    session = manager.get(session_id)
    if session is None:
        await ws.send_json({"type": "error", "message": "Session not found.", "fatal": True})
        await ws.close(4404)
        return
    if len(session.subs) >= MAX_LISTENERS:
        await ws.close(4429)
        return
    sub = session.subscribe(words=max(0, min(words, MAX_SNAPSHOT_WORDS)))

    async def sender() -> None:
        while True:
            for ev in await sub.batch():
                await ws.send_json(ev)

    async def receiver() -> None:
        while True:
            # the only thing a viewer can send; the lecturer sees how many did, students see nothing
            msg = await ws.receive_text()
            if msg == "cant_follow":
                sub.lost_until = time.monotonic() + LOST_FOR_S
            elif msg == "following":
                sub.lost_until = 0.0

    tasks = [asyncio.create_task(sender()), asyncio.create_task(receiver())]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for t in tasks:
            t.cancel()
        session.unsubscribe(sub)
