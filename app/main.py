import logging
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from app import api
from app.config import get_settings
from app.desktop_overlay import DesktopOverlayManager
from app.stt.manager import SessionManager

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    if base := settings.public_base_url():
        logging.getLogger("campuscaption").info("Students join at %s/watch", base)
    app.state.captions = SessionManager(settings)
    app.state.captions.start()
    app.state.desktop_overlay = DesktopOverlayManager()
    try:
        yield
    finally:
        await app.state.desktop_overlay.close()
        await app.state.captions.close()


app = FastAPI(title="CampusCaption", version="0.5.0", lifespan=lifespan)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("X-Frame-Options", "DENY")
    return response


app.include_router(api.router)
app.mount("/static", StaticFiles(directory=FRONTEND / "static"), name="static")


@app.get("/", include_in_schema=False)
def console_page():
    return FileResponse(FRONTEND / "index.html")


@app.get("/watch", include_in_schema=False)
def watch_page():
    return FileResponse(FRONTEND / "watch.html")


@app.get("/j/{code}", include_in_schema=False)
def join_by_code(code: str, request: Request):
    """What the QR code opens: the room code -> the students' caption view of that session."""
    s = request.app.state.captions.by_code(code)
    return RedirectResponse(f"/watch?session={s.id}" if s else f"/watch?code={quote(code[:16])}", status_code=303)
