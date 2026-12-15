"""Who said what in a recording: run speaker detection on a WAV and print one line per sentence.

    python scripts/diarize_smoke.py lecture.wav                     # speaker per sentence
    python scripts/diarize_smoke.py lecture.wav --threshold 0.5      # try another STT_SPEAKER_THRESHOLD
    python scripts/diarize_smoke.py lecture.wav --text               # also transcribe (Parakeet), slower

Use it with a test recording from the team's private folder to tune STT_SPEAKER_THRESHOLD: too many speakers ->
lower it, different people merged -> raise it. It uses the same VAD, sentence cutting, voiceprints and matching
as live captions. Nothing is written anywhere; the voiceprints exist only while the script runs.
(16 kHz mono WAV: ffmpeg -i in.mp3 -ar 16000 -ac 1 lecture.wav)
"""
import argparse
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.stt import diarizer  # noqa: E402
from app.stt.segmenter import Cut, Segmenter  # noqa: E402
from app.stt.types import FRAME, SAMPLE_RATE  # noqa: E402
from app.stt.vad import make_vad  # noqa: E402


def load(path: str) -> np.ndarray:
    with wave.open(path) as w:
        if w.getframerate() != SAMPLE_RATE or w.getnchannels() != 1 or w.getsampwidth() != 2:
            sys.exit("Need a 16 kHz mono 16-bit WAV: ffmpeg -i in.mp3 -ar 16000 -ac 1 out.wav")
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768


def main() -> None:
    cfg = get_settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--threshold", type=float, default=cfg.stt_speaker_threshold)
    ap.add_argument("--model", default=cfg.stt_speaker_model)
    ap.add_argument("--endpoint-ms", type=int, default=cfg.stt_endpoint_ms)
    ap.add_argument("--text", action="store_true", help="also transcribe each sentence with Parakeet")
    args = ap.parse_args()

    audio = load(args.wav)
    embedder = diarizer.SpeakerEmbedder(diarizer.ensure_model(Path(cfg.stt_model_dir), args.model))
    asr = None
    if args.text:
        from app.stt.engines.parakeet import ParakeetEngine, ensure_model
        asr = ParakeetEngine(ensure_model(Path(cfg.stt_model_dir)), cfg.resolved_threads)
    vad, seg = make_vad(), Segmenter(end_ms=args.endpoint_ms, max_utterance_s=12.0)
    reg = diarizer.VoiceRegistry(threshold=args.threshold)

    cuts = []
    for i in range(0, len(audio) - FRAME + 1, FRAME):
        frame = audio[i:i + FRAME]
        cuts += [ev for ev in seg.push(frame, vad.prob(frame)) if isinstance(ev, Cut)]
    cuts += [ev for ev in seg.flush() if isinstance(ev, Cut)]

    spent = 0.0
    for cut in cuts:
        t0 = time.perf_counter()
        emb = embedder.embed(cut.audio)
        spent += time.perf_counter() - t0
        best, sim = reg._best(emb)
        vid = reg.assign(emb, len(cut.audio) / SAMPLE_RATE, mic=1)
        text = asr.transcribe(cut.audio, None) if asr else ""
        start = cut.start / SAMPLE_RATE
        match = f"{sim:.2f}" if best is not None else "  - "
        print(f"{int(start // 60):3d}:{start % 60:04.1f}  {len(cut.audio) / SAMPLE_RATE:4.1f}s  "
              f"best match {match}  -> {reg.names()[reg.resolve(vid)]:<12} {text}")
    print(f"\n{len(cuts)} sentences, {len(reg.voices)} speakers, threshold {args.threshold}, "
          f"voiceprints {spent / max(1, len(cuts)) * 1000:.0f} ms per sentence")
    for v in reg.voices.values():
        print(f"  {v.display():<12} {v.seconds:6.0f} s of speech")


if __name__ == "__main__":
    main()
