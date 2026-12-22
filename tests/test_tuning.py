"""Test switches for speech-to-text (STT_* settings): defaults keep the original behaviour."""
import asyncio
import os
import time

import numpy as np

from app.core.config import Settings, get_settings
from app.stt import tuning
from app.stt.recognizers import ChunkedRecognizer
from app.stt.textfilter import clean
from app.stt.vad import EnergyVad


def test_defaults_match_original_behaviour():
    s = Settings(_env_file=None)
    assert (s.stt_beam_size, s.stt_preview_beam_size, s.stt_end_silence_ms, s.stt_max_utterance_s) == (1, 1, 640, 12.0)
    assert (s.stt_partial_interval, s.stt_partial_min_s, s.stt_no_speech_max) == (0.6, 0.7, 0.6)
    assert s.stt_terms_file == "" and s.stt_filter_file == "" and not s.stt_context_previous


def test_terms_file_is_reread_when_changed(tmp_path, monkeypatch):
    f = tmp_path / "terms.txt"
    f.write_text("PyTorch\n# comment\nTensorFlow\nPyTorch\n", encoding="utf-8")
    monkeypatch.setattr(get_settings(), "stt_terms_file", str(f))
    assert tuning.terms() == ["PyTorch", "TensorFlow"]
    assert tuning.terms_text() == "PyTorch, TensorFlow."
    time.sleep(0.01)
    f.write_text("scikit-learn\n", encoding="utf-8")
    os.utime(f, (time.time() + 5, time.time() + 5))
    assert tuning.terms() == ["scikit-learn"]


def test_extra_filter_phrases(tmp_path, monkeypatch):
    f = tmp_path / "filter.txt"
    f.write_text("Danke fürs Zuhören\n", encoding="utf-8")
    monkeypatch.setattr(get_settings(), "stt_filter_file", str(f))
    assert clean("Danke fürs Zuhören.") == ""
    assert clean("Danke fürs Zuhören, und jetzt zur Aufgabe.") != ""


def test_recognizer_passes_preview_and_final_flags_and_timings():
    calls = []

    async def transcribe(audio, final=True, context=None):
        calls.append((final, context))
        return "Guten Morgen zusammen"

    async def run():
        events = []
        rec = ChunkedRecognizer(events.append, transcribe, vad=EnergyVad(), partial_min_s=0.3, partial_interval=0.2,
                                segmenter_opts={"end_ms": 320})
        await rec.start()
        sr = 16000
        tone = (0.3 * np.sin(2 * np.pi * 300 * np.arange(int(2.0 * sr)) / sr)).astype(np.float32)
        for chunk in np.split(np.concatenate([tone, np.zeros(sr, np.float32)]), 30):
            await rec.feed(chunk)
            await asyncio.sleep(0.03)
        await rec.stop()
        return events

    events = asyncio.run(run())
    assert any(e["type"] == "final" and e["text"] for e in events)
    assert (False, None) in calls or any(not f for f, _ in calls)  # previews say final=False
    assert any(f for f, _ in calls)  # the sentence itself says final=True


def test_loop_filter_catches_comma_separated_repeats():
    # lab 2, 11 Dec: beam 1 + term list made Whisper read the list out in a loop
    from app.stt.textfilter import clean
    looped = "Batch Size, Learning Rate, Overfitting, " + ", ".join(["Verlustfunktion"] * 8) + "."
    assert clean(looped).count("Verlustfunktion") == 1
    assert clean("Das ist das das ist gut.") == "Das ist das das ist gut."  # normal speech untouched
