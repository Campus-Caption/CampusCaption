"""Which speech model is the best option on this computer?

Transcribes a known recording with every model that is already downloaded, then ranks them by accuracy
(word error rate, WER: lower is better) and speed (real-time factor, RTF: seconds of compute per second of audio;
live captions need well under 1). Never downloads anything: models missing from CC_TEST_MODEL_DIR
(default ./data/models, where the app stores them) are listed as skipped.

    pytest tests/test_model_quality.py -s

Use your own lecture recording (16 kHz mono WAV) and what is said in it:
    CC_BENCH_WAV=lecture.wav CC_BENCH_TEXT="what is said" CC_BENCH_LANG=de pytest tests/test_model_quality.py -s
"""
import importlib.util
import os
import re
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from app.stt.engines import nemotron, parakeet
from app.stt.models import LOCAL_MODELS, THREADS

MODEL_DIR = Path(os.environ.get("CC_TEST_MODEL_DIR", "./data/models")).resolve()
WAV = Path(os.environ.get("CC_BENCH_WAV", Path(__file__).parent / "data" / "speech_en.wav"))
TEXT = os.environ.get("CC_BENCH_TEXT", "The quick brown fox jumps over the lazy dog, "
                                       "this is a test of the live caption system.")
LANG = os.environ.get("CC_BENCH_LANG", "en")
MAX_WER = 0.30       # any model worse than this on a clean sample is broken
LIVE_RTF = 0.5       # partial results re-decode the growing sentence, so live use needs headroom


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate: word-level edit distance / reference length (case and punctuation ignored)."""
    ref, hyp = (re.findall(r"\w+", t.lower()) for t in (reference, hypothesis))
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1] / max(1, len(ref))


def load_engine(key: str):
    """The real engine if its files are already on disk, else (None, reason)."""
    if key in ("parakeet", "nemotron"):
        mod = parakeet if key == "parakeet" else nemotron
        folder = MODEL_DIR / mod.FOLDER
        if not parakeet.model_ready(folder, mod.FILES):
            return None, f"not downloaded ({folder.name})"
        cls = mod.ParakeetEngine if key == "parakeet" else mod.NemotronEngine
        return cls(folder, THREADS), ""
    if key.startswith("whisper"):
        from app.stt.engines.whisper import MODEL_NAMES, WhisperEngine
        if importlib.util.find_spec("faster_whisper") is None:
            return None, "faster-whisper not installed"
        if not list((MODEL_DIR / "whisper").glob(f"models--*faster-whisper-{MODEL_NAMES[key]}")):
            return None, "not downloaded"
        return WhisperEngine(key, str(MODEL_DIR / "whisper"), os.environ.get("STT_DEVICE", "auto"), THREADS), ""
    if key == "voxtral":
        if importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None:
            return None, "optional packages not installed (see requirements.txt)"
        if not list((MODEL_DIR / "hf").rglob("models--mistralai--Voxtral-Mini-4B-Realtime-2602")):
            return None, "not downloaded"
        os.environ.setdefault("HF_HOME", str(MODEL_DIR / "hf"))
        from app.stt.engines.voxtral import VoxtralEngine
        return VoxtralEngine(os.environ.get("STT_DEVICE", "auto")), ""
    return None, "unknown model"


def test_wer():
    assert wer("the quick brown fox", "The quick, brown fox!") == 0
    assert wer("the quick brown fox", "the quick fox") == 0.25
    assert wer("a b", "a x b y") == 1.0


@pytest.mark.timeout(1800)
def test_compare_local_models(capsys):
    if not WAV.exists():
        pytest.skip(f"no sample recording at {WAV}")
    with wave.open(str(WAV)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2), "need a 16 kHz mono WAV"
        audio = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
    seconds = len(audio) / 16000

    results, skipped = [], []
    for key in LOCAL_MODELS:
        try:
            engine, reason = load_engine(key)
        except Exception as exc:  # e.g. Voxtral refusing to run without a GPU
            engine, reason = None, str(exc).splitlines()[0][:90]
        if engine is None:
            skipped.append((key, reason))
            continue
        engine.transcribe(audio[:16000], LANG)  # warm-up: the first call allocates buffers
        t0 = time.perf_counter()
        text = engine.transcribe(audio, LANG)
        rtf = (time.perf_counter() - t0) / seconds
        results.append({"model": key, "wer": wer(TEXT, text), "rtf": rtf, "text": text})
        del engine

    if not results:
        pytest.skip("no speech model downloaded yet: start the app once, or set CC_TEST_MODEL_DIR")

    results.sort(key=lambda r: (r["wer"], r["rtf"]))
    live = [r for r in results if r["rtf"] < LIVE_RTF]
    best = live[0] if live else results[0]
    with capsys.disabled():
        print(f"\n\nSpeech models on {WAV.name} ({seconds:.1f} s, language {LANG}), best first:")
        print(f"  {'model':<14}{'WER':>7}{'RTF':>7}  live?  transcript")
        for r in results:
            print(f"  {r['model']:<14}{r['wer']:>7.1%}{r['rtf']:>7.2f}  {'yes' if r['rtf'] < LIVE_RTF else 'no ':<5}  "
                  f"{r['text'][:70]}")
        for key, reason in skipped:
            print(f"  {key:<14}{'-':>7}{'-':>7}  {'-':<5}  skipped: {reason}")
        print(f"\n  Best option on this computer: {best['model']} "
              f"(WER {best['wer']:.0%}, RTF {best['rtf']:.2f}). Set STT_LOCAL_MODEL={best['model']} in .env.\n")

    broken = [r["model"] for r in results if r["wer"] > MAX_WER]
    assert not broken, f"these models mis-hear a clean recording (WER > {MAX_WER:.0%}): {broken}"
