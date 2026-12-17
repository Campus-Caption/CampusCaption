"""Native transparent, frameless desktop caption overlay using Python's built-in tkinter.

No extra desktop app or pip packages required. Two ways to run it:

* Server on the lecturer's computer: the FastAPI server spawns this module as a subprocess
  (`python -m app.desktop_overlay`) and streams caption events over stdin as newline-delimited JSON.
* Server elsewhere (e.g. a GPU machine reached through an SSH tunnel): the lecturer's laptop runs this file
  straight from the server without saving it (see /api/captions/overlay.py), with REMOTE_URL filled in. It polls
  whichever session is running over HTTP and moves on to the next session by itself. This file therefore imports
  only the standard library at module level.
"""
from __future__ import annotations

import asyncio
import http.client
import importlib.util
import io
import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.stt.manager import CaptionSession, Subscriber

log = logging.getLogger("campuscaption.desktop_overlay")

THEMES = ("transparent", "dark", "light", "contrast")
WINDOWS = sys.platform == "win32"  # only Windows can make one colour fully transparent (chroma key)
FONT_FAMILY = "Segoe UI" if WINDOWS else "Helvetica"
CHROMA_KEY = "#010203"  # near-black key color rendered 100% transparent on Windows

# Filled in by the server when it hands this file to a laptop (see the module docstring).
REMOTE_URL = ""
REMOTE_SESSION = ""
POLL_INTERVAL_S = 0.4
SESSION_CHECK_S = 2.0  # how often the remote bar asks which session is running
WAITING_HINT = "Waiting for a caption session…  (start captions in the console)"


def desktop_overlay_available() -> bool:
    """True when tkinter is present and a local desktop display is available."""
    if importlib.util.find_spec("tkinter") is None:
        return False
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    return True


# --------------------------------------------------------------------------- caption state (pure Python, testable)
class CaptionOverlayState:
    """Mirrors CaptionFeed.Renderer so the desktop bar matches the console preview."""

    def __init__(self, max_history: int = 30) -> None:
        self.max_history = max_history
        self.sentences: dict[int, dict[str, Any]] = {}
        self.labels: list[str] = ["Lecturer", "Audience"]
        self.multi: bool = False
        self.hint: str = "Waiting for captions…  (drag to move, hover for controls)"

    def _set_speakers(self, settings: dict | None) -> None:
        if not isinstance(settings, dict):
            return
        speakers = settings.get("speakers")
        if isinstance(speakers, list) and speakers:
            self.labels = [str(s) for s in speakers]
        self.multi = bool(settings.get("multi_mic"))

    def _trim(self) -> None:
        while len(self.sentences) > self.max_history:
            oldest = next(iter(self.sentences))
            self.sentences.pop(oldest, None)

    def _set_sentence(self, uid: int, data: dict[str, Any]) -> None:
        self.sentences[uid] = data
        self._trim()

    def apply(self, ev: dict[str, Any]) -> bool:
        """Apply one session event; returns True if the visible text changed."""
        kind = ev.get("type")
        if kind == "snapshot":
            self._set_speakers(ev.get("settings"))
            self.sentences.clear()
            for h in ev.get("history") or []:
                text = (h.get("text") or "").strip()
                if text:
                    self._set_sentence(int(h["utterance"]), {"live": False, "text": text, "speaker": int(h.get("speaker") or 1)})
            live = ev.get("live")
            live_items = live if isinstance(live, list) else ([live] if live else [])
            for item in live_items:
                self._set_sentence(
                    int(item["utterance"]),
                    {
                        "live": True,
                        "committed": item.get("committed") or "",
                        "tentative": item.get("tentative") or "",
                        "speaker": int(item.get("speaker") or 1),
                    },
                )
            st = ev.get("status") or {}
            if st.get("state") == "loading":
                self.hint = st.get("message") or "Loading model…"
            elif self.sentences:
                self.hint = ""
            return True
        if kind == "settings":
            self._set_speakers(ev.get("settings"))
            return True
        if kind == "partial":
            uid = int(ev["utterance"])
            self._set_sentence(
                uid,
                {
                    "live": True,
                    "committed": ev.get("committed") or "",
                    "tentative": ev.get("tentative") or "",
                    "speaker": int(ev.get("speaker") or 1),
                },
            )
            self.hint = ""
            return True
        if kind == "final":
            uid = int(ev["utterance"])
            text = (ev.get("text") or "").strip()
            if not text:
                self.sentences.pop(uid, None)
            else:
                self._set_sentence(uid, {"live": False, "text": text, "speaker": int(ev.get("speaker") or 1)})
                self.hint = ""
            return True
        if kind == "clear":
            self.sentences.clear()
            self.hint = ""
            return True
        if kind == "status" and ev.get("state") == "loading":
            self.hint = ev.get("message") or "Loading model…"
            return True
        if kind == "ended":
            self.hint = "The session has ended."
            return True
        return False

    def visible_items(self) -> list[dict[str, Any]]:
        """Return ordered caption entries ready for rendering."""
        out: list[dict[str, Any]] = []
        for s in self.sentences.values():
            speaker = int(s.get("speaker") or 1)
            prefix = ""
            if self.multi:
                idx = speaker - 1
                name = self.labels[idx] if 0 <= idx < len(self.labels) else f"Mic {speaker}"
                prefix = f"[{name}] "
            if s.get("live"):
                committed = (s.get("committed") or "").strip()
                tentative = (s.get("tentative") or "").strip()
                text = f"{committed} {tentative}".strip()
                if text:
                    out.append({"prefix": prefix, "text": text, "live": True, "speaker": speaker})
            else:
                text = (s.get("text") or "").strip()
                if text:
                    out.append({"prefix": prefix, "text": text, "live": False, "speaker": speaker})
        return out


# --------------------------------------------------------------------------- backend manager
class DesktopOverlayManager:
    """Owns the single local desktop overlay subprocess and streams caption events to it."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen[str] | None = None
        self._session: CaptionSession | None = None
        self._session_id: str | None = None
        self._sub: Subscriber | None = None
        self._task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()

    def _reap(self) -> None:
        if self._proc is not None and self._proc.poll() is not None:
            self._cleanup_sync()

    def _cleanup_sync(self) -> None:
        if self._session is not None and self._sub is not None:
            self._session.unsubscribe(self._sub)
        self._sub = None
        self._session = None
        self._session_id = None
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except OSError:
                pass
            if proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass

    def is_open(self) -> bool:
        self._reap()
        return self._proc is not None and self._proc.poll() is None

    def status(self) -> dict[str, Any]:
        open_now = self.is_open()
        return {
            "available": desktop_overlay_available(),
            "open": open_now,
            "session_id": self._session_id if open_now else None,
        }

    def _write_event(self, ev: dict[str, Any]) -> bool:
        proc = self._proc
        if proc is None or proc.poll() is not None or proc.stdin is None:
            return False
        try:
            proc.stdin.write(json.dumps(ev, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            return True
        except OSError:
            return False

    async def open(self, session: CaptionSession) -> dict[str, Any]:
        async with self._lock:
            if not desktop_overlay_available():
                raise RuntimeError("Desktop overlay is not available on this host.")

            self._reap()
            if self._proc is not None and self._session_id == session.id:
                return self.status()

            await self._close_unlocked()

            proc = subprocess.Popen(
                [sys.executable, "-m", "app.desktop_overlay"],
                cwd=Path(__file__).resolve().parent.parent,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
            self._proc = proc
            self._session = session
            self._session_id = session.id
            self._sub = session.subscribe()
            self._task = asyncio.create_task(self._forward_loop(proc, session, self._sub))
            return self.status()

    async def _forward_loop(self, proc: subprocess.Popen[str], session: CaptionSession, sub: Subscriber) -> None:
        try:
            while True:
                if proc.poll() is not None:
                    break
                try:
                    events = await asyncio.wait_for(sub.batch(), timeout=0.75)
                except asyncio.TimeoutError:
                    continue
                for ev in events:
                    if not self._write_event(ev):
                        return
                    if ev.get("type") == "ended":
                        return
        except asyncio.CancelledError:
            raise
        except Exception:
            log.debug("desktop overlay forward loop ended", exc_info=True)
        finally:
            if self._proc is proc:
                self._cleanup_sync()
                self._task = None

    async def _close_unlocked(self) -> None:
        proc = self._proc
        if proc is not None and proc.poll() is None:
            self._write_event({"type": "close"})
            try:
                if proc.stdin:
                    proc.stdin.close()
            except OSError:
                pass
            try:
                await asyncio.to_thread(proc.wait, 1.5)
            except subprocess.TimeoutExpired:
                proc.terminate()
        task = self._task
        self._task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._cleanup_sync()

    async def close(self, session_id: str | None = None) -> dict[str, Any]:
        async with self._lock:
            if session_id is not None and self._session_id != session_id:
                return self.status()
            await self._close_unlocked()
            return self.status()


# --------------------------------------------------------------------------- tkinter desktop window
def _enable_windows_dpi_awareness() -> None:
    if not WINDOWS:
        return
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            import ctypes
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


class DesktopOverlayApp:
    """Frameless, always-on-top, transparent caption bar rendered with tkinter."""

    def __init__(self) -> None:
        import tkinter as tk
        import tkinter.font as tkfont

        self.tk = tk
        self.tkfont = tkfont
        self.state = CaptionOverlayState()
        self.events: queue.Queue[dict[str, Any] | None] = queue.Queue()

        self.theme = "transparent"
        self.font_size = 26
        self.max_lines = 3
        self.hovered = False
        self._drag_origin: tuple[int, int] | None = None
        self._resize_origin: tuple[int, int, int, int] | None = None
        self._hide_toolbar_job: str | None = None

        self.root = tk.Tk()
        self.root.title("CampusCaption")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)

        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        self.win_w = min(max(int(sw * 0.72), 640), 1280)
        self.win_h = self._desired_height()  # from the real font, so 3 lines fit at any display scaling
        pos_x = max(0, (sw - self.win_w) // 2)
        pos_y = max(0, sh - self.win_h - 68)
        self.root.geometry(f"{self.win_w}x{self.win_h}+{pos_x}+{pos_y}")

        self.canvas = tk.Canvas(self.root, highlightthickness=0, bd=0, cursor="fleur")
        self.canvas.pack(fill="both", expand=True)

        # Hover toolbar (hidden when mouse leaves so only captions remain on screen)
        self.toolbar = tk.Frame(self.root, bg="#141416", padx=4, pady=3)
        self._btn_style = dict(
            bg="#141416",
            fg="#f2f2f2",
            activebackground="#2c2c30",
            activeforeground="#ffffff",
            relief="flat",
            bd=0,
            padx=7,
            pady=2,
            cursor="hand2",
            font=("Segoe UI", 9, "bold"),
        )
        self.btn_minus = tk.Button(self.toolbar, text="A−", command=lambda: self._step_font(-3), **self._btn_style)
        self.btn_plus = tk.Button(self.toolbar, text="A+", command=lambda: self._step_font(3), **self._btn_style)
        self.btn_lines = tk.Button(self.toolbar, text="3 lines", command=self._cycle_lines, **self._btn_style)
        self.btn_theme = tk.Button(self.toolbar, text="Transparent", command=self._cycle_theme, **self._btn_style)
        self.btn_close = tk.Button(self.toolbar, text="✕", command=self._close,
                                   **{**self._btn_style, "fg": "#ff5c8a", "activebackground": "#c8003c", "padx": 8})
        for btn in (self.btn_minus, self.btn_plus, self.btn_lines, self.btn_theme, self.btn_close):
            btn.pack(side="left", padx=1)

        # Bottom-right resize grip (shown on hover)
        self.grip = tk.Label(
            self.root,
            text="◢",
            bg="#141416",
            fg="#aaaaaa",
            font=("Segoe UI", 9),
            cursor="size_nw_se",
            padx=3,
            pady=0,
        )

        # Drag to move anywhere on canvas
        self.canvas.bind("<ButtonPress-1>", self._start_drag)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._end_drag)

        # Resize via bottom-right grip
        self.grip.bind("<ButtonPress-1>", self._start_resize)
        self.grip.bind("<B1-Motion>", self._on_resize)
        self.grip.bind("<ButtonRelease-1>", self._end_resize)

        # Show/hide minimal toolbar on hover
        for w in (self.root, self.canvas, self.toolbar, self.grip):
            w.bind("<Enter>", self._on_enter)
            w.bind("<Leave>", self._on_leave)

        # Keyboard shortcuts when focused
        self.root.bind("<Escape>", lambda _e: self._close())
        self.root.bind("<plus>", lambda _e: self._step_font(3))
        self.root.bind("<equal>", lambda _e: self._step_font(3))
        self.root.bind("<minus>", lambda _e: self._step_font(-3))
        self.root.bind("t", lambda _e: self._cycle_theme())

        self._apply_theme()
        self._render()

    def _apply_theme(self) -> None:
        t = self.theme
        if t == "transparent" and WINDOWS:
            self.root.configure(bg=CHROMA_KEY)
            self.canvas.configure(bg=CHROMA_KEY)
            self.root.attributes("-transparentcolor", CHROMA_KEY)
            self.root.attributes("-alpha", 1.0)
        else:
            if WINDOWS:
                self.root.attributes("-transparentcolor", "")
            if t == "light":
                bg, alpha = "#f5f5f5", 0.90
            elif t == "contrast":
                bg, alpha = "#000000", 0.94
            else:  # "dark" or non-Windows fallback for "transparent"
                bg, alpha = "#0d0d10", 0.82
            self.root.configure(bg=bg)
            self.canvas.configure(bg=bg)
            self.root.attributes("-alpha", alpha)

        self.btn_theme.configure(text=t.capitalize())
        self.btn_lines.configure(text=f"{self.max_lines} " + ("line" if self.max_lines == 1 else "lines"))

    def _step_font(self, delta: int) -> None:
        self.font_size = max(16, min(64, self.font_size + delta))
        self._fit_height()
        self._render()

    def _cycle_lines(self) -> None:
        self.max_lines = (self.max_lines % 5) + 1
        self.btn_lines.configure(text=f"{self.max_lines} " + ("line" if self.max_lines == 1 else "lines"))
        self._fit_height()
        self._render()

    def _cycle_theme(self) -> None:
        idx = THEMES.index(self.theme) if self.theme in THEMES else 0
        self.theme = THEMES[(idx + 1) % len(THEMES)]
        self._apply_theme()
        self._render()

    def _font(self) -> Any:
        return self.tkfont.Font(family=FONT_FAMILY, size=self.font_size, weight="bold")

    def _line_height(self, font: Any = None) -> int:
        return int((font or self._font()).metrics("linespace") * 1.18)

    def _desired_height(self) -> int:
        # caption lines, bottom padding (18) and room above for the hover toolbar
        return max(110, self._line_height() * self.max_lines + 52)

    def _fit_height(self) -> None:
        desired = self._desired_height()
        if desired != self.win_h:
            old_bottom = self.root.winfo_y() + self.win_h
            self.win_h = desired
            new_y = max(0, old_bottom - self.win_h)
            self.root.geometry(f"{self.win_w}x{self.win_h}+{self.root.winfo_x()}+{new_y}")

    # ---- hover / drag / resize
    def _show_controls(self) -> None:
        if self._hide_toolbar_job is not None:
            self.root.after_cancel(self._hide_toolbar_job)
            self._hide_toolbar_job = None
        self.toolbar.place(relx=1.0, x=-8, y=6, anchor="ne")
        self.grip.place(relx=1.0, rely=1.0, x=-2, y=-2, anchor="se")

    def _hide_controls(self) -> None:
        self._hide_toolbar_job = None
        self.toolbar.place_forget()
        self.grip.place_forget()

    def _on_enter(self, _ev: Any) -> None:
        self.hovered = True
        self._show_controls()

    def _on_leave(self, _ev: Any) -> None:
        self.hovered = False
        if self._hide_toolbar_job is not None:
            self.root.after_cancel(self._hide_toolbar_job)
        self._hide_toolbar_job = self.root.after(260, self._check_leave)

    def _check_leave(self) -> None:
        self._hide_toolbar_job = None
        px, py = self.root.winfo_pointerxy()
        wx, wy = self.root.winfo_rootx(), self.root.winfo_rooty()
        if not (wx <= px <= wx + self.win_w and wy <= py <= wy + self.win_h):
            self._hide_controls()

    def _start_drag(self, ev: Any) -> None:
        self._drag_origin = (ev.x_root - self.root.winfo_x(), ev.y_root - self.root.winfo_y())

    def _on_drag(self, ev: Any) -> None:
        if not self._drag_origin:
            return
        nx = ev.x_root - self._drag_origin[0]
        ny = ev.y_root - self._drag_origin[1]
        self.root.geometry(f"+{nx}+{ny}")

    def _end_drag(self, _ev: Any) -> None:
        self._drag_origin = None

    def _start_resize(self, ev: Any) -> None:
        self._resize_origin = (ev.x_root, ev.y_root, self.win_w, self.win_h)

    def _on_resize(self, ev: Any) -> None:
        if not self._resize_origin:
            return
        ox, oy, ow, oh = self._resize_origin
        self.win_w = max(360, ow + (ev.x_root - ox))
        self.win_h = max(90, oh + (ev.y_root - oy))
        self.root.geometry(f"{self.win_w}x{self.win_h}+{self.root.winfo_x()}+{self.root.winfo_y()}")
        self._render()

    def _end_resize(self, _ev: Any) -> None:
        self._resize_origin = None

    # ---- rendering
    def _wrap_text(self, font: Any, text: str, max_px: int) -> list[str]:
        words = text.split()
        if not words:
            return []
        lines: list[str] = []
        current = words[0]
        for w in words[1:]:
            candidate = f"{current} {w}"
            if font.measure(candidate) <= max_px:
                current = candidate
            else:
                lines.append(current)
                current = w
        lines.append(current)
        return lines

    def _draw_outlined_text(self, x: int, y: int, text: str, font: Any, fg: str, outline: str) -> None:
        # Crisp broadcast-style shadow/outline so transparent captions stay legible on any slide
        for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, -1), (-1, 1), (1, 1), (0, 3)):
            self.canvas.create_text(x + dx, y + dy, text=text, font=font, fill=outline, anchor="sw")
        self.canvas.create_text(x, y, text=text, font=font, fill=fg, anchor="sw")

    def _render(self) -> None:
        self.canvas.delete("all")
        pad_x = 24
        pad_bottom = 18
        usable_w = max(200, self.win_w - pad_x * 2)

        font = self._font()
        line_h = self._line_height(font)

        items = self.state.visible_items()
        transparent_mode = self.theme == "transparent" and WINDOWS

        if not items:
            hint_text = self.state.hint
            if hint_text:
                hint_font = self.tkfont.Font(family=FONT_FAMILY, size=max(13, int(self.font_size * 0.62)), weight="bold")
                y = self.win_h - pad_bottom
                if transparent_mode:
                    self._draw_outlined_text(pad_x, y, hint_text, hint_font, "#e5e5e5", "#000000")
                else:
                    fg = "#555555" if self.theme == "light" else "#b5b5b5"
                    self.canvas.create_text(pad_x, y, text=hint_text, font=hint_font, fill=fg, anchor="sw")
            return

        # Flatten wrapped lines from all visible items, keeping the newest `max_lines`
        rendered: list[tuple[str, bool]] = []
        for item in items:
            full = f"{item['prefix']}{item['text']}"
            for ln in self._wrap_text(font, full, usable_w):
                rendered.append((ln, bool(item["live"])))
        # never draw a line cut off at the top edge, e.g. after the window was resized smaller
        fits = max(1, (self.win_h - pad_bottom) // line_h)
        rendered = rendered[-min(self.max_lines, fits) :]

        if self.theme == "light":
            fg_final, fg_live = "#111111", "#444444"
        elif self.theme == "contrast":
            fg_final, fg_live = "#ffe600", "#fff48f"
        else:
            fg_final, fg_live = "#ffffff", "#d8d8d8"

        y = self.win_h - pad_bottom
        for text, is_live in reversed(rendered):
            fg = fg_live if is_live else fg_final
            if transparent_mode:
                self._draw_outlined_text(pad_x, y, text, font, fg, "#000000")
            else:
                self.canvas.create_text(pad_x, y, text=text, font=font, fill=fg, anchor="sw")
            y -= line_h

    # ---- stdin event pump
    def _stdin_reader(self) -> None:
        try:
            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
                try:
                    self.events.put(json.loads(line))
                except json.JSONDecodeError:
                    continue
        finally:
            self.events.put(None)

    def _poll_queue(self) -> None:
        dirty = False
        while True:
            try:
                ev = self.events.get_nowait()
            except queue.Empty:
                break
            if ev is None or ev.get("type") == "close":
                self._close()
                return
            if self.state.apply(ev):
                dirty = True
        if dirty:
            self._render()
        self.root.after(30, self._poll_queue)

    def _close(self) -> None:
        try:
            self.root.destroy()
        except Exception:
            pass

    def run(self, source: Any = None) -> None:
        """`source(queue)` feeds caption events in a background thread; default: JSON lines on stdin."""
        if source is None:
            threading.Thread(target=self._stdin_reader, daemon=True).start()
        else:
            threading.Thread(target=source, args=(self.events,), daemon=True).start()
        self.root.after(30, self._poll_queue)
        self.root.mainloop()


class KeepAliveOpener:
    """Fetches URLs over one reused HTTP connection (keep-alive) instead of a new one per request.

    The remote bar polls about three times a second. Through an SSH tunnel every new TCP connection is a new SSH
    channel, and a lecture's worth of them ran the tunnel out of open files ("channel 1014: open failed: Too many
    open files"). One kept-alive connection is one channel for the whole lecture. Same call shape as urlopen:
    `opener(url, timeout)` returns a readable context manager and raises HTTPError for error statuses."""

    def __init__(self) -> None:
        self._conn: http.client.HTTPConnection | None = None
        self._key: tuple[str, str, int | None] | None = None

    def _connection(self, parts: urllib.parse.SplitResult, timeout: float) -> http.client.HTTPConnection:
        key = (parts.scheme, parts.hostname or "", parts.port)
        if self._conn is None or key != self._key:
            self.close()
            cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
            self._conn, self._key = cls(parts.hostname or "", parts.port, timeout=timeout), key
        return self._conn

    def __call__(self, url: str, timeout: float = 5) -> io.BytesIO:
        parts = urllib.parse.urlsplit(url)
        path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        for attempt in (1, 2):  # the server may have dropped an idle connection: reconnect once
            conn = self._connection(parts, timeout)
            try:
                conn.request("GET", path, headers={"Connection": "keep-alive"})
                resp = conn.getresponse()
                body = resp.read()  # read it all, so the connection can carry the next request
            except (http.client.HTTPException, OSError):
                self.close()
                if attempt == 2:
                    raise
                continue
            if resp.will_close:
                self.close()
            if resp.status >= 400:
                raise urllib.error.HTTPError(url, resp.status, resp.reason, resp.headers, io.BytesIO(body))
            return io.BytesIO(body)
        raise OSError("unreachable")  # pragma: no cover

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
        self._conn = self._key = None


def poll_session(base_url: str, session_id: str, out: queue.Queue, *, interval: float = POLL_INTERVAL_S,
                 stop: threading.Event | None = None, opener: Any = None) -> None:
    """Remote mode: fetch the session snapshot over HTTP and queue it whenever it changed. Stops after the
    session is gone (404), leaving the last captions on screen."""
    opener = opener or KeepAliveOpener()
    url = f"{base_url.rstrip('/')}/api/captions/session/{urllib.parse.quote(session_id, safe='')}"
    last = None
    failures = 0
    while not (stop and stop.is_set()):
        try:
            with opener(url, timeout=5) as resp:
                ev = json.loads(resp.read().decode("utf-8"))
            failures = 0
            key = json.dumps(ev, sort_keys=True)
            if key != last:
                last = key
                out.put(ev)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                out.put({"type": "ended"})
                return
        except (urllib.error.URLError, OSError, ValueError):
            failures += 1
            if failures == 3:  # say so once, instead of a frozen-looking bar
                out.put({"type": "status", "state": "loading",
                         "message": "Can't reach CampusCaption. Is the console (or SSH tunnel) still open?"})
        time.sleep(interval)


def follow_current(base_url: str, out: queue.Queue, *, interval: float = POLL_INTERVAL_S,
                   check_every: float = SESSION_CHECK_S, stop: threading.Event | None = None,
                   opener: Any = None) -> None:
    """Remote mode without a session id: show whichever session is running now, and switch to the next one when
    the lecturer ends it and starts another. Runs until the bar is closed."""
    opener = opener or KeepAliveOpener()
    base = base_url.rstrip("/")
    current: str | None = None
    last = None
    next_check = 0.0
    failures = 0
    out.put({"type": "status", "state": "loading", "message": WAITING_HINT})
    while not (stop and stop.is_set()):
        try:
            if current is None or time.monotonic() >= next_check:
                with opener(f"{base}/api/captions/current", timeout=5) as resp:
                    sid = json.loads(resp.read().decode("utf-8")).get("session_id")
                next_check = time.monotonic() + check_every
                if sid != current:
                    current, last = sid, None
                    if sid is None:
                        out.put({"type": "clear"})
                    # a new session's snapshot replaces the old captions; until it has some, say so
                    out.put({"type": "status", "state": "loading",
                             "message": WAITING_HINT if sid is None else CaptionOverlayState().hint})
            if current is not None:
                url = f"{base}/api/captions/session/{urllib.parse.quote(current, safe='')}"
                with opener(url, timeout=5) as resp:
                    ev = json.loads(resp.read().decode("utf-8"))
                key = json.dumps(ev, sort_keys=True)
                if key != last:
                    last = key
                    out.put(ev)
            failures = 0
        except urllib.error.HTTPError as exc:
            if exc.code == 404 and current is not None:  # the session ended: wait for the next one
                current, last = None, None
                out.put({"type": "clear"})
                out.put({"type": "status", "state": "loading", "message": WAITING_HINT})
        except (urllib.error.URLError, OSError, ValueError, AttributeError):
            failures += 1
            if failures == 3:
                out.put({"type": "status", "state": "loading",
                         "message": "Can't reach CampusCaption. Is the SSH tunnel still open?"})
        time.sleep(interval)


def run_overlay() -> None:
    _enable_windows_dpi_awareness()
    DesktopOverlayApp().run()


def run_remote(base_url: str, session_id: str | None = None) -> None:
    _enable_windows_dpi_awareness()
    if session_id:
        DesktopOverlayApp().run(lambda q: poll_session(base_url, session_id, q))
    else:
        DesktopOverlayApp().run(lambda q: follow_current(base_url, q))


def launcher_source(base_url: str) -> str:
    """This file with the server address filled in, for a laptop to run straight from the server."""
    src = Path(__file__).read_text(encoding="utf-8")
    return src.replace('REMOTE_URL = ""', f"REMOTE_URL = {json.dumps(base_url.rstrip('/'))}", 1)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CampusCaption desktop caption bar")
    parser.add_argument("--url", default=REMOTE_URL, help="CampusCaption address, e.g. http://localhost:8080")
    parser.add_argument("--session", default=REMOTE_SESSION, help="session id to show (default: the running one)")
    args = parser.parse_args()
    if args.url:
        run_remote(args.url, args.session or None)
    else:
        run_overlay()
