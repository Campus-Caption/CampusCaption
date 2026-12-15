"""Who is speaking: a voiceprint per caption sentence, matched against the voices heard so far in the session.

The VAD already cuts speech into sentences at pauses, and people almost always pause when the speaker changes. So
each finished sentence gets one speaker embedding (a "voiceprint") from a small speaker model, and VoiceRegistry
either assigns it to the closest voice of this session or, if nobody is close enough, starts a new voice
("Speaker 2", "Speaker 3", ...). A microphone with a name (e.g. "Lecturer") is never split: all its sentences are
that one voice, and its voiceprint lets the same person be recognised on unnamed room microphones too.

Model: 3D-Speaker CAM++ (VoxCeleb, ~30 MB ONNX, about 0.1 s per sentence on a CPU), run by sherpa-onnx.

Privacy: voiceprints are biometric data. They exist only in RAM, are never logged or written anywhere, and are
dropped together with the session.
"""
from __future__ import annotations

import asyncio
import importlib.util
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import httpx
import numpy as np

from app.stt.types import SAMPLE_RATE

log = logging.getLogger("campuscaption.stt")

MODEL_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/{name}"
DEFAULT_MODEL = "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"
MIN_EMBED_SAMPLES = int(0.5 * SAMPLE_RATE)  # shorter audio gives no usable voiceprint
Progress = Callable[[float, str], None]


# ------------------------------------------------------------------ model file
def ensure_model(model_dir: Path, name: str = DEFAULT_MODEL, progress: Progress | None = None) -> Path:
    """Return the path of the speaker model, downloading it once (a single .onnx file). Blocking."""
    folder = model_dir / "speaker"
    path = folder / name
    if path.is_file():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    part = folder / (name + ".part")
    log.info("Downloading speaker model %s", name)
    with httpx.stream("GET", MODEL_URL.format(name=name), follow_redirects=True,
                      timeout=httpx.Timeout(30.0, read=120.0)) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length") or 0)
        done = 0
        with open(part, "wb") as fh:
            for chunk in r.iter_bytes(1 << 20):
                fh.write(chunk)
                done += len(chunk)
                if progress and total:
                    progress(min(0.95, done / total), "Loading speaker model")
    part.replace(path)
    return path


class SpeakerEmbedder:
    """Blocking voiceprint extractor. Call from one thread at a time."""

    def __init__(self, path: Path, threads: int = 2, provider: str = "cpu") -> None:
        import sherpa_onnx

        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(path), num_threads=threads, provider=provider)
        self._ext = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
        self.dim = self._ext.dim

    def embed(self, audio: np.ndarray) -> np.ndarray | None:
        """L2-normalised voiceprint of float32 16 kHz mono audio, or None if the audio is too short."""
        if len(audio) < MIN_EMBED_SAMPLES:
            return None
        stream = self._ext.create_stream()
        stream.accept_waveform(SAMPLE_RATE, audio.astype(np.float32, copy=False))
        stream.input_finished()
        return normalise(np.asarray(self._ext.compute(stream), dtype=np.float32))


def normalise(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def _real_factory(cfg, progress: Progress) -> SpeakerEmbedder:
    path = ensure_model(Path(cfg.stt_model_dir), cfg.stt_speaker_model, progress)
    return SpeakerEmbedder(path, threads=2)


# Tests replace this with a fake so no model is ever downloaded.
FACTORY: list[Callable] = [_real_factory]


class SpeakerModel:
    """The voiceprint model of this server: loaded once in the background, run on its own thread so it never waits
    behind speech recognition. If it cannot be loaded, captions keep working, labelled by microphone only."""

    def __init__(self, cfg) -> None:
        self._cfg = cfg
        self.state = "off" if not cfg.stt_diarization else "unloaded"  # off | unloaded | loading | ready | error
        self.error = ""
        self._embedder = None
        self._task: asyncio.Task | None = None
        self._run = ThreadPoolExecutor(1, thread_name_prefix="spk-embed")
        self._load = ThreadPoolExecutor(1, thread_name_prefix="spk-load")

    @property
    def ready(self) -> bool:
        return self._embedder is not None

    def status(self) -> dict:
        reason = {"off": "Switched off (STT_DIARIZATION=false).", "error": self.error}.get(self.state, "")
        return {"state": self.state, "available": self.state != "off" and self.state != "error", "reason": reason}

    def warm(self) -> None:
        if self.state != "unloaded":
            return
        if FACTORY[0] is _real_factory and importlib.util.find_spec("sherpa_onnx") is None:
            self.state, self.error = "error", "Not installed: pip install sherpa-onnx"
            return
        self.state = "loading"
        self._task = asyncio.ensure_future(self._load_model())

    async def _load_model(self) -> None:
        try:
            self._embedder = await asyncio.get_running_loop().run_in_executor(
                self._load, FACTORY[0], self._cfg, lambda p, m: None)
            self.state = "ready"
            log.info("Speaker detection ready")
        except Exception as exc:  # captions must keep working without it
            log.exception("Loading the speaker model failed")
            self.state, self.error = "error", f"Speaker model failed to load: {exc}"[:240]

    async def embed(self, audio: np.ndarray) -> np.ndarray | None:
        """Voiceprint of `audio`, or None (model not ready, audio too short, or an error)."""
        if self._embedder is None:
            return None
        try:
            return await asyncio.get_running_loop().run_in_executor(self._run, self._embedder.embed, audio)
        except Exception:
            log.exception("Speaker embedding failed")
            return None

    def shutdown(self) -> None:
        if self._task:
            self._task.cancel()
        self._run.shutdown(wait=False, cancel_futures=True)
        self._load.shutdown(wait=False, cancel_futures=True)


# ------------------------------------------------------------------ online clustering
@dataclass
class Voice:
    id: int
    centroid: np.ndarray | None  # L2-normalised, duration-weighted mean of its voiceprints (None: none yet)
    seconds: float = 0.0
    number: int = 0              # "Speaker N" for detected voices (0 for a microphone's voice)
    mic: int | None = None       # set for the voice of a named microphone (or of a mic when detection is off)
    name: str = ""               # given by the lecturer, or the microphone's name

    def display(self) -> str:
        if self.name:
            return self.name
        return f"Speaker {self.number}" if self.number else f"Mic {self.mic}"


class VoiceRegistry:
    """The voices of one session. Pure numpy, no I/O. Voice ids are never reused; a merged id points to its target.

    threshold      cosine similarity a sentence needs to join an existing voice
    weak_threshold a short sentence (too short for a reliable voiceprint) may join a voice above this
    min_new_s      speech needed to start a new voice (short "Ja." / "Okay." never do)
    min_update_s   speech needed to refine a voice's centroid
    """

    def __init__(self, threshold: float = 0.45, weak_threshold: float = 0.3, min_new_s: float = 1.5,
                 min_update_s: float = 1.0, max_voices: int = 16) -> None:
        self.threshold, self.weak_threshold = threshold, weak_threshold
        self.min_new_s, self.min_update_s, self.max_voices = min_new_s, min_update_s, max_voices
        self.voices: dict[int, Voice] = {}
        self.aliases: dict[int, int] = {}       # merged voice id -> the voice it was merged into
        self._next_id = 1
        self._next_number = 1
        self._mic_voice: dict[int, int] = {}    # named microphone -> its voice
        self._last_by_mic: dict[int, int] = {}  # who spoke last on each microphone

    # ------------------------------------------------------------------ queries
    def resolve(self, vid: int) -> int:
        while vid in self.aliases:
            vid = self.aliases[vid]
        return vid

    def names(self) -> dict[int, str]:
        return {v.id: v.display() for v in self.voices.values()}

    def public(self) -> list[dict]:
        return [{"id": v.id, "name": v.display(), "mic": v.mic, "detected": bool(v.number),
                 "seconds": round(v.seconds)} for v in self.voices.values()]

    def mic_voice(self, mic: int) -> int | None:
        return self._mic_voice.get(mic)

    def identify(self, emb: np.ndarray | None, mic: int) -> int:
        """Who is saying a sentence still being spoken (changes nothing). 0 = not known (yet): no voiceprint, or
        nobody matches, perhaps a new voice. Never a guess from who spoke last: a live line with the wrong name is
        worse than one without a name."""
        if mic in self._mic_voice:
            return self._mic_voice[mic]
        best, sim = self._best(emb)
        return best if best is not None and sim >= self.threshold else 0

    # ------------------------------------------------------------------ assignment
    def assign_mic(self, mic: int, name: str, emb: np.ndarray | None = None, seconds: float = 0.0) -> int:
        """A sentence from a named microphone (or any mic while speaker detection is off): always that mic's
        voice. Its voiceprint still refines the voice, so the person is recognised on other microphones."""
        vid = self._mic_voice.get(mic)
        if vid is None or vid not in self.voices:
            vid = self._create(mic=mic)
            self._mic_voice[mic] = vid
        self.voices[vid].name = name
        self._add(vid, emb, seconds)
        self._last_by_mic[mic] = vid
        return vid

    def release_mic(self, mic: int) -> None:
        """The microphone lost its name: from now on its sentences are matched like any other."""
        self._mic_voice.pop(mic, None)

    def assign(self, emb: np.ndarray | None, seconds: float, mic: int) -> int:
        """A finished sentence from an unnamed microphone -> voice id."""
        best, sim = self._best(emb)
        if best is not None and sim >= self.threshold:
            vid = best
            self._add(vid, emb, seconds)
        elif emb is not None and (seconds >= self.min_new_s or not self.voices) and len(self.voices) < self.max_voices:
            vid = self._create()  # nobody close enough, and enough speech to be sure: a new voice
            self._add(vid, emb, seconds)
        else:
            last = self._last_by_mic.get(mic)
            if best is not None and sim >= self.weak_threshold:
                vid = best  # a short sentence that is probably this voice; too short to refine it
            elif last in self.voices:
                vid = last  # no usable voiceprint: most likely whoever spoke last on this microphone
            elif best is not None:
                vid = best  # all voices taken (max_voices): the closest one
            else:
                vid = self._create()
            self.voices[vid].seconds += seconds
        self._last_by_mic[mic] = vid
        return vid

    # ------------------------------------------------------------------ lecturer corrections
    def rename(self, vid: int, name: str) -> None:
        self.voices[self.resolve(vid)].name = " ".join(name.split())[:24]

    def merge(self, src: int, dst: int) -> None:
        """Two detected voices were the same person: fold `src` into `dst`."""
        src, dst = self.resolve(src), self.resolve(dst)
        if src == dst:
            return
        a, b = self.voices[src], self.voices[dst]
        if a.centroid is not None:
            b.centroid = a.centroid if b.centroid is None else normalise(
                a.centroid * max(a.seconds, 0.1) + b.centroid * max(b.seconds, 0.1))
        b.seconds += a.seconds
        if not b.name and a.name:
            b.name = a.name
        del self.voices[src]
        self.aliases[src] = dst
        for table in (self._mic_voice, self._last_by_mic):
            for mic, vid in list(table.items()):
                if vid == src:
                    table[mic] = dst

    # ------------------------------------------------------------------ internals
    def _best(self, emb: np.ndarray | None) -> tuple[int | None, float]:
        if emb is None:
            return None, -1.0
        best, sim = None, -1.0
        for v in self.voices.values():
            if v.centroid is None:
                continue
            s = float(v.centroid @ emb)
            if s > sim:
                best, sim = v.id, s
        return best, sim

    def _create(self, mic: int | None = None) -> int:
        vid = self._next_id
        self._next_id += 1
        number = 0
        if mic is None:
            number = self._next_number
            self._next_number += 1
        self.voices[vid] = Voice(vid, None, number=number, mic=mic)
        return vid

    def _add(self, vid: int, emb: np.ndarray | None, seconds: float) -> None:
        v = self.voices[vid]
        if emb is None or (v.centroid is not None and seconds < self.min_update_s):
            v.seconds += seconds
            return
        w_old, w_new = max(v.seconds, 0.0), max(seconds, 0.1)
        v.centroid = emb.copy() if v.centroid is None else normalise(v.centroid * w_old + emb * w_new)
        v.seconds += seconds
