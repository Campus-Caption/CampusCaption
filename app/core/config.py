"""Application settings, loaded from environment variables / .env."""
import socket
from functools import lru_cache
from urllib.parse import urlsplit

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

    app_name: str = "CampusCaption"
    environment: str = "development"  # development | production

    # Shared secret for the lecturer controls (start / settings / clear / end / export / microphone stream).
    # Empty = no protection, fine on 127.0.0.1 only. Set it whenever other people can reach the server.
    lecturer_secret: str = ""

    # --- Network (python main.py) -----------------------------------------------
    # 127.0.0.1 = only this computer. 0.0.0.0 = students' phones on the same network can join (needs LECTURER_SECRET).
    host: str = "127.0.0.1"
    port: int = 8080
    # Address students open (join link and QR code), e.g. http://192.168.1.20:8080. Empty = detected automatically.
    public_url: str = ""

    # --- Live captions / speech-to-text ---------------------------------------
    stt_local_model: str = "parakeet"          # nemotron | parakeet | whisper-turbo | whisper-small | voxtral
    stt_default_language: str = "de"         # auto | de | en | ...
    stt_model_dir: str = "./data/models"       # downloaded model files live here (mount as a volume in Docker)
    stt_device: str = "auto"                   # Whisper only: auto | cpu | cuda
    stt_threads: int = 0                       # CPU threads for local inference, 0 = automatic
    stt_preload: bool = True                   # load the default local model at startup
    stt_max_sessions: int = 4                  # simultaneously open caption sessions
    stt_session_retention_hours: int = 12      # how long a finished session stays readable

    # --- Test switches (all defaults = the original behaviour) ----------------
    stt_beam_size: int = 1                     # Whisper beam for finished sentences (1 = greedy, as before)
    stt_preview_beam_size: int = 1             # Whisper beam for live previews (keep 1: previews must be fast)
    stt_terms_file: str = ""                   # course terms, one per line; re-read when the file changes
    stt_terms_as: str = "hotwords"             # hotwords | prompt (how the terms reach Whisper)
    stt_context_previous: bool = False         # give Whisper the previous sentence as context
    stt_no_speech_max: float = 0.6             # drop Whisper segments with a higher no-speech probability
    stt_hallucination_silence: float = 0.0     # >0: skip silences longer than this (s) inside a sentence
    stt_filter_file: str = ""                  # extra phrases to drop when they are the whole sentence
    stt_vad_threshold: float = 0.5             # voice detector: probability that counts as speech
    stt_vad_neg_threshold: float = 0.35        # ... and that counts as silence again
    stt_start_ms: int = 96                     # speech needed before a sentence starts
    stt_end_silence_ms: int = 640              # silence that ends a sentence
    stt_max_utterance_s: float = 12.0          # longest sentence before a forced cut
    stt_partial_interval: float = 0.6          # minimum time between live previews (s)
    stt_partial_min_s: float = 0.7             # speech needed before the first preview (s)
    stt_latency_log: bool = False              # log delay and length of every finished sentence
    # Pause handling (10 Dec): a breath pause inside a sentence must not cut it into a wrong fragment
    stt_endpoint_mode: str = "fixed"           # fixed (original) | smart: after stt_end_silence_ms the sentence
                                               # only ends if the live text looks finished, else waits longer
    stt_smart_max_ms: int = 1200               # smart: longest silence before a sentence ends anyway
    stt_join_pieces: bool = False              # re-read a piece together with the line before it and fix that line
    stt_join_pause_s: float = 1.2              # ... only when the pause between them was at most this long
    stt_join_max_s: float = 15.0               # ... and the joined audio is at most this long
    # Whisper variants and decoding (11 Dec): for the Whisper lab and the testing app
    stt_whisper_model: str = ""                # "" = the app's choice; e.g. large-v3, or a Hugging Face CT2 repo id
    stt_compute_type: str = ""                 # "" = float16 on GPU; e.g. int8_float16 (less memory)
    stt_temperature_fallback: bool = False     # re-decode at higher temperature when the text loops (Whisper's own guard)
    stt_worker_script: str = ""                # test kit night_engines.py: runs Cohere / Qwen in their own Python
    stt_worker_python_hf: str = ""             # e.g. ~/night/venv-hf/bin/python (Cohere)
    stt_worker_python_qwen: str = ""           # e.g. ~/night/venv-qwen/bin/python (Qwen3-ASR)
    stt_worker_models: str = ""                # folder with downloaded models (~/night/models); empty = Hugging Face names
    stt_one_model: bool = False                # keep only one model in GPU memory (switching unloads the other)
    stt_terms_min_beam: int = 5                # with a term list, finished sentences use at least this beam (beam 1 + list loops)

    anthropic_api_key: str = ""                # enables the optional Claude clean-up of captions
    claude_model: str = "claude-haiku-5-5"

    @property
    def resolved_threads(self) -> int:
        import os

        return self.stt_threads if self.stt_threads > 0 else max(1, min(8, os.cpu_count() or 2))

    @property
    def is_production(self) -> bool:
        return self.environment.lower() == "production"

    def bind_error(self) -> str | None:
        """Why the server must not start with these settings: reachable from the network but unprotected."""
        if is_loopback(self.host) or self.lecturer_secret:
            return None
        return (f"HOST={self.host} lets other devices reach this server, but LECTURER_SECRET is empty, so anyone "
                "on the network could start, change and end the captions. Set LECTURER_SECRET in .env, "
                "or use HOST=127.0.0.1.")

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
