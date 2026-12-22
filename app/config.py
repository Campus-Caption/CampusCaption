"""Application settings, loaded from environment variables / .env."""
import socket
from functools import lru_cache
from urllib.parse import urlsplit

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_ANY_ADDRESS = ("0.0.0.0", "::")


def is_loopback(host: str) -> bool:
    """True for addresses only this computer can reach (127.x, ::1, localhost)."""
    h = (host or "").strip().strip("[]").lower()
    return h == "localhost" or h == "::1" or h.startswith("127.")


def lan_ip() -> str | None:
    """This computer's address on the local network. Connecting a UDP socket sends no packet; it only picks the
    interface the OS would route through."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
    except OSError:
        return None
    return None if is_loopback(ip) or ip in _ANY_ADDRESS else ip


def url_is_loopback(url: str) -> bool:
    return not url or is_loopback(urlsplit(url).hostname or "")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Optional password for the lecturer controls. Empty = anyone who can reach the server can control captions.
    lecturer_secret: str = ""

    # 0.0.0.0 = students' phones on the same network can join (default). 127.0.0.1 = only this computer.
    host: str = "0.0.0.0"
    port: int = 8080
    # Address students open (join link and QR code). Empty = detected automatically.
    public_url: str = ""

    stt_local_model: str = "parakeet"          # nemotron | parakeet | whisper-turbo | whisper-small | voxtral | cohere
    stt_default_language: str = "de"           # auto | de | en | ...
    stt_model_dir: str = "./data/models"       # downloaded model files live here
    stt_device: str = "auto"                   # Whisper / Voxtral / Cohere: auto | cpu | cuda
    stt_preload: bool = True                   # load the default model at startup
    # Silence that ends a sentence which does not sound complete. Longer = fewer sentences torn apart when the
    # speaker pauses to think, but these captions are finished later.
    stt_end_silence_ms: int = Field(640, ge=200, le=5000)
    stt_max_sentence_s: float = Field(12.0, ge=5, le=25)  # longer sentences are cut at their latest pause
    # Lecturers who can stream audio at the same time (all share one GPU). Measured on an RTX 3070 with Whisper
    # turbo: 10 lecturers speaking at once still get captions within about 2-3 s. 0 = no limit.
    stt_max_sessions: int = 10

    def public_base_url(self) -> str:
        """Base address for the students' join link, without a trailing slash. Empty if only this computer can
        reach the server and nothing was configured (callers then fall back to the address of the request)."""
        if self.public_url.strip():
            return self.public_url.strip().rstrip("/")
        if is_loopback(self.host):
            return ""
        host = lan_ip() if self.host in _ANY_ADDRESS else self.host
        if not host:
            return ""
        return f"http://{f'[{host}]' if ':' in host else host}:{self.port}"


@lru_cache
def get_settings() -> Settings:
    return Settings()
