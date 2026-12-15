"""Local-only bridge from the overlay to a transparent Windows caption window."""
import asyncio
from sys import platform

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field, ValidationError

from app.transparent_window import caption_window

router = APIRouter()


class CaptionFrame(BaseModel):
    text: str = Field(max_length=8192)
    size: int = Field(ge=16, le=160)
    lines: int = Field(ge=1, le=6)


def local_overlay(ws: WebSocket) -> bool:
    # A remote viewer or an unrelated website must never open a desktop window.
    scheme = "https" if ws.url.scheme == "wss" else "http"
    return (
        ws.client is not None and ws.client.host in {"127.0.0.1", "::1"}
        and ws.url.hostname in {"localhost", "127.0.0.1", "::1"}
        and ws.headers.get("origin") == f"{scheme}://{ws.url.netloc}"
    )


@router.websocket("/captions/ws/popout/{session_id}")
async def transparent_popout(ws: WebSocket, session_id: str):
    if platform != "win32" or not local_overlay(ws) or not ws.app.state.captions.get(session_id):
        await ws.close(4403)
        return
    await ws.accept()
    if getattr(ws.app.state, "popout_open", False):
        await ws.close(4429)
        return
    ws.app.state.popout_open = True
    try:
        async with caption_window() as (window, writer):
            while window.is_alive():
                try:
                    message = await asyncio.wait_for(ws.receive(), timeout=.3)
                except asyncio.TimeoutError:
                    continue  # Detect a close from the title bar even between captions.
                if message["type"] == "websocket.disconnect":
                    return
                frame = CaptionFrame.model_validate_json(message.get("text", ""))
                await asyncio.to_thread(writer.send, (frame.text, frame.size, frame.lines))
            await ws.close(1000 if window.exitcode == 0 else 1011)
    except WebSocketDisconnect:
        pass
    except ValidationError:
        await ws.close(4400)
    except OSError:
        await ws.close(1011)
    finally:
        ws.app.state.popout_open = False
