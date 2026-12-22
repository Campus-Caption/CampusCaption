"""Cohere Transcribe (with stand-ins for PyTorch and transformers) and the sentence timing settings."""
import asyncio
import contextlib
import sys
import types

import numpy as np
import pytest
from pydantic import ValidationError

from app.config import Settings
from app.stt.manager import SessionManager
from app.stt.segmenter import Cut
from app.stt.types import FRAME, SessionSettings


@pytest.fixture()
def cohere(monkeypatch):
    seen = {}

    class Inputs(dict):
        def to(self, device, dtype):
            return self

    class Processor:
        def apply_transcription_request(self, audio, language):
            seen.update(samples=len(audio), language=language)
            return Inputs(audio_chunk_index=[0])

        def decode(self, out, skip_special_tokens, audio_chunk_index):
            return [" Guten Morgen. "]

    class Model:
        device, dtype = "cuda", "bf16"

        def to(self, device):
            return self

        def eval(self):
            return self

        def generate(self, **kw):
            return [1]

    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: seen.get("gpu", True)),
                                  bfloat16="bf16", float32="f32", no_grad=contextlib.nullcontext)
    load = lambda cls: types.SimpleNamespace(from_pretrained=lambda repo, **kw: cls())  # noqa: E731
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        AutoProcessor=load(Processor), AutoModelForSpeechSeq2Seq=load(Model)))
    return seen


def test_cohere_transcribes_and_falls_back_to_german(cohere):
    from app.stt.engines.cohere import MIN_SAMPLES, CohereEngine

    engine = CohereEngine("auto")
    assert engine.device == "cuda"
    assert engine.transcribe(np.zeros(100, np.float32), None, ["PyTorch"]) == "Guten Morgen."
    assert cohere["language"] == "de" and cohere["samples"] == MIN_SAMPLES  # very short audio is padded
    engine.transcribe(np.zeros(32000, np.float32), "en")
    assert cohere["language"] == "en" and cohere["samples"] == 32000


def test_cohere_refuses_without_a_gpu(cohere):
    from app.stt.engines.cohere import CohereEngine

    cohere["gpu"] = False
    with pytest.raises(RuntimeError, match="NVIDIA GPU"):
        CohereEngine("auto")


def _silence_frames_until_cut(**settings) -> int:
    async def run():
        manager = SessionManager(Settings(stt_preload=False, **settings))
        session = manager.create(SessionSettings(local_model="cohere", language="de"))
        seg = (await session._build(session.channels[1]))._seg
        frame = np.zeros(FRAME, np.float32)
        for _ in range(40):
            seg.push(frame, 0.9)
        return next(n for n in range(1, 300) if any(isinstance(e, Cut) for e in seg.push(frame, 0.0)))
    return asyncio.run(run())


def test_end_silence_setting_reaches_the_sentence_cutter():
    assert _silence_frames_until_cut() == 20  # 640 ms, the default
    assert _silence_frames_until_cut(stt_end_silence_ms=1200) == 38


def test_timing_settings_are_checked():
    s = Settings(_env_file=None)
    assert (s.stt_end_silence_ms, s.stt_max_sentence_s) == (640, 12.0)
    with pytest.raises(ValidationError):
        Settings(stt_end_silence_ms=0)
