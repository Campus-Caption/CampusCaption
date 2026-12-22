"""Compare speech models on the same recordings: word error rate, speed and GPU memory.

    python scripts/stt_bench.py --audio ~/bench-audio --models whisper-turbo whisper-de parakeet parakeet-gpu

--audio is a folder with 16 kHz mono 16-bit WAV files and a references.json that maps each file name (without
.wav) to the text that was actually spoken. Every file is cut into speech pieces ONCE with the app's own
Silero VAD and segmenter (pieces of at most 12 s, like live captions), and every model transcribes exactly those
pieces. The app's hallucination filter is applied, so the text is what students would see.

Model specs (options after commas, e.g. "whisper-turbo,beam=5,prompt=terms.txt"):
  whisper-turbo            Whisper large-v3-turbo via faster-whisper, settings as in the app (GPU, float16, beam 1)
  whisper-de               German fine-tune of Whisper turbo (primeline), CTranslate2 conversion
  whisper:<id or folder>   any faster-whisper / CTranslate2 model
  parakeet                 Parakeet v3 int8 via sherpa-onnx on the CPU, as in the app today
  parakeet-gpu             the same model with provider=cuda (needs the CUDA build of sherpa-onnx)
  qwen3                    Qwen3-ASR-1.7B via the qwen-asr package (transformers backend, bf16, GPU)
  qwen3:<hf id>            another Qwen3-ASR checkpoint
Options: beam=N (Whisper), prompt=<text file> (Whisper initial prompt: term list), device=cpu|cuda.

Writes results.md (tables + per-file errors) and results.json (all text and timings) to --out.
No audio is written anywhere: keep the recordings out of the repository.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import statistics
import subprocess
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from app.stt.segmenter import Cut, Segmenter  # noqa: E402
from app.stt.textfilter import clean  # noqa: E402
from app.stt.types import FRAME, SAMPLE_RATE  # noqa: E402
from app.stt.vad import make_vad  # noqa: E402

MAX_PIECE_S = 12.0  # ChunkedRecognizer default in the app
MIN_SAMPLES = int(0.4 * SAMPLE_RATE)
GERMAN_WHISPER = "jimmymeister/whisper-large-v3-turbo-german-ct2"
LANG_NAMES = {"de": "German", "en": "English"}


# ------------------------------------------------------------------ audio
def load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        if w.getnchannels() != 1 or w.getframerate() != SAMPLE_RATE or w.getsampwidth() != 2:
            sys.exit(f"{path.name}: please convert to 16 kHz mono 16-bit WAV "
                     "(ffmpeg -i in.m4a -ac 1 -ar 16000 -c:a pcm_s16le out.wav)")
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / 32768.0


def cut_pieces(audio: np.ndarray) -> list[Cut]:
    """Same VAD and segmenter settings as live captions."""
    vad, seg, pieces = make_vad(), Segmenter(max_utterance_s=MAX_PIECE_S), []
    n = len(audio) // FRAME * FRAME
    for i in range(0, n, FRAME):
        frame = audio[i:i + FRAME]
        pieces += [ev for ev in seg.push(frame, vad.prob(frame)) if isinstance(ev, Cut)]
    pieces += [ev for ev in seg.flush() if isinstance(ev, Cut)]
    return pieces


def pad(audio: np.ndarray) -> np.ndarray:
    return np.pad(audio, (0, MIN_SAMPLES - len(audio))) if len(audio) < MIN_SAMPLES else audio


# ------------------------------------------------------------------ engines
class WhisperBench:
    def __init__(self, model: str, device: str, beam: int, prompt: str | None, cache: Path) -> None:
        from faster_whisper import WhisperModel

        from app.stt.engines.whisper import _prepare_cuda_libs

        _prepare_cuda_libs()
        self.beam, self.prompt = beam, prompt
        self._m = WhisperModel(model, device=device, compute_type="float16" if device == "cuda" else "int8",
                               download_root=str(cache))

    def transcribe(self, audio: np.ndarray, language: str) -> str:
        segments, _ = self._m.transcribe(
            pad(audio), language=language, beam_size=self.beam, temperature=0.0,
            condition_on_previous_text=False, without_timestamps=True, vad_filter=False,
            initial_prompt=self.prompt,
        )
        return " ".join(s.text.strip() for s in segments if s.no_speech_prob < 0.6).strip()  # as in the app


class ParakeetBench:
    def __init__(self, provider: str, model_dir: Path) -> None:
        import sherpa_onnx

        from app.stt.engines import parakeet
        from app.stt.engines.whisper import _prepare_cuda_libs

        if provider == "cuda":
            # The CUDA build of sherpa-onnx needs cuBLAS/cuDNN of ONE CUDA major version. If PyTorch is installed,
            # importing it loads its matching libraries; loading every pip CUDA library (cu12 and cu13 mixed)
            # crashed the process.
            try:
                import torch  # noqa: F401
            except ImportError:
                _prepare_cuda_libs()
        folder = parakeet.ensure_model(model_dir)
        self._rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(folder / "encoder.int8.onnx"), decoder=str(folder / "decoder.int8.onnx"),
            joiner=str(folder / "joiner.int8.onnx"), tokens=str(folder / "tokens.txt"),
            num_threads=4, model_type="nemo_transducer", provider=provider,
        )

    def transcribe(self, audio: np.ndarray, language: str) -> str:  # Parakeet picks the language itself
        stream = self._rec.create_stream()
        stream.accept_waveform(SAMPLE_RATE, pad(audio))
        self._rec.decode_stream(stream)
        return stream.result.text.strip()


class QwenBench:
    def __init__(self, model: str, device: str) -> None:
        import torch
        from qwen_asr import Qwen3ASRModel

        self._m = Qwen3ASRModel.from_pretrained(
            model, dtype=torch.bfloat16, device_map="cuda:0" if device == "cuda" else "cpu",
            max_inference_batch_size=1, max_new_tokens=256,
        )

    def transcribe(self, audio: np.ndarray, language: str) -> str:
        res = self._m.transcribe(audio=(pad(audio), SAMPLE_RATE), language=LANG_NAMES.get(language))
        return (res[0].text or "").strip()


def parse_spec(spec: str) -> tuple[str, dict]:
    name, *opts = spec.split(",")
    return name, dict(o.split("=", 1) for o in opts)


def build(spec: str, model_dir: Path):
    name, o = parse_spec(spec)
    dev = o.get("device", "cuda")
    prompt = Path(o["prompt"]).read_text(encoding="utf-8").strip() if "prompt" in o else None
    beam = int(o.get("beam", 1))
    if name == "whisper-turbo":
        return WhisperBench("large-v3-turbo", dev, beam, prompt, model_dir / "whisper")
    if name == "whisper-de":
        return WhisperBench(GERMAN_WHISPER, dev, beam, prompt, model_dir / "whisper")
    if name.startswith("whisper:"):
        return WhisperBench(name.split(":", 1)[1], dev, beam, prompt, model_dir / "whisper")
    if name == "parakeet":
        return ParakeetBench(o.get("device", "cpu"), model_dir)
    if name == "parakeet-gpu":
        return ParakeetBench("cuda", model_dir)
    if name == "qwen3" or name.startswith("qwen3:"):
        return QwenBench(name.split(":", 1)[1] if ":" in name else "Qwen/Qwen3-ASR-1.7B", dev)
    sys.exit(f"Unknown model spec: {spec}")


def gpu_mem_mb() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def free_gpu() -> None:
    gc.collect()
    if "torch" in sys.modules:
        try:
            sys.modules["torch"].cuda.empty_cache()
        except Exception:
            pass


# ------------------------------------------------------------------ scoring (same rules as the first live test)
def norm(s: str) -> list[str]:
    s = re.sub(r"([A-Za-z])(\d)", r"\1 \2", s)  # "J1.08" and "J 1.08" are the same room
    s = s.lower().replace("„", "").replace("“", "").replace("”", "").replace("%", " prozent").replace("-", "")
    s = s.replace("…", " ")
    s = re.sub(r"(\d):(\d)", r"\1.\2", s)
    s = re.sub(r"(?<!\d)[.,:;!?](?!\d)", " ", s)
    s = s.replace('"', "").replace("'", "")
    return [w.strip(".,:;!?") for w in s.split() if w.strip(".,:;!?")]


def align(ref: list[str], hyp: list[str]) -> tuple[int, int, int, list[str]]:
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, S, D, I, ops = n, m, 0, 0, 0, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] != hyp[j - 1]:
                S += 1
                ops.append(f"{ref[i - 1]} → {hyp[j - 1]}")
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            D += 1
            ops.append(f"{ref[i - 1]} → (missing)")
            i -= 1
        else:
            I += 1
            ops.append(f"(extra) → {hyp[j - 1]}")
            j -= 1
    return S, D, I, ops[::-1]


# ------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", required=True, type=Path)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--language", default="de")
    ap.add_argument("--out", type=Path, default=Path("bench-results"))
    ap.add_argument("--model-dir", type=Path, default=None, help="default: STT_MODEL_DIR of the app")
    a = ap.parse_args()

    if a.model_dir is None:
        try:
            from app.core.config import get_settings

            a.model_dir = Path(get_settings().stt_model_dir)
        except ImportError:  # e.g. a separate venv just for Qwen3-ASR
            a.model_dir = Path("models")
    refs = json.loads((a.audio / "references.json").read_text(encoding="utf-8"))
    files = sorted(p for p in a.audio.glob("*.wav") if p.stem in refs)
    if not files:
        sys.exit(f"No WAV in {a.audio} has an entry in references.json")

    print("Cutting speech pieces (app VAD + segmenter)…")
    pieces = {}
    for f in files:
        audio = load_wav(f)
        pieces[f.stem] = (len(audio) / SAMPLE_RATE, cut_pieces(audio))
        print(f"  {f.stem}: {pieces[f.stem][0]:.1f} s audio, {len(pieces[f.stem][1])} pieces")

    results = {}
    for spec in a.models:
        print(f"\n=== {spec}")
        free_gpu()
        before = gpu_mem_mb()
        t = time.monotonic()
        try:
            eng = build(spec, a.model_dir)
        except Exception as exc:  # noqa: BLE001 - one broken model must not stop the others
            print(f"  could not load: {exc}")
            results[spec] = {"error": f"load failed: {exc}"}
            write_report(a.out, results, pieces)
            continue
        load_s = time.monotonic() - t
        after = gpu_mem_mb()
        eng.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), a.language)  # warm-up, not timed
        per_file, times = {}, []
        for stem, (dur, cuts) in pieces.items():
            texts, t_file = [], 0.0
            for c in cuts:
                t0 = time.monotonic()
                txt = clean(eng.transcribe(c.audio, a.language))
                dt = time.monotonic() - t0
                times.append(dt)
                t_file += dt
                if txt:
                    texts.append(txt)
            hyp = " ".join(texts)
            ref = norm(refs[stem])
            S, D, I, ops = align(ref, norm(hyp))
            per_file[stem] = {"wer": 100 * (S + D + I) / max(1, len(ref)), "S": S, "D": D, "I": I,
                              "words": len(ref), "compute_s": t_file, "audio_s": dur, "text": hyp, "errors": ops}
            print(f"  {stem}: WER {per_file[stem]['wer']:.1f}%  ({t_file:.1f} s for {dur:.0f} s audio)")
        err = sum(v["S"] + v["D"] + v["I"] for v in per_file.values())
        words = sum(v["words"] for v in per_file.values())
        results[spec] = {
            "wer": 100 * err / max(1, words), "files": per_file, "load_s": load_s,
            "rtf": sum(v["compute_s"] for v in per_file.values()) / sum(v["audio_s"] for v in per_file.values()),
            "piece_median_s": statistics.median(times) if times else 0.0,
            "piece_max_s": max(times) if times else 0.0,
            "gpu_mb": (after - before) if (after is not None and before is not None) else None,
        }
        del eng
        free_gpu()
        write_report(a.out, results, pieces)  # after every model, so a crash later keeps these results

    write_report(a.out, results, pieces)
    print(f"\nWritten: {a.out / 'results.md'} and results.json")
    return 0


def write_report(out: Path, results: dict, pieces: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    ok = {k: v for k, v in results.items() if "error" not in v}
    stems = list(pieces)
    L = ["# Speech model test bench", "",
         "Lower is better everywhere. RTF = compute time / audio length (0.10 = 10x faster than real time). "
         "Slowest piece = longest single decode; live captions re-decode the growing piece, so this drives delay.", "",
         "| Model | WER all | " + " | ".join(stems) + " | RTF | Slowest piece | GPU memory |",
         "|---|---|" + "---|" * len(stems) + "---|---|---|"]
    for k, v in sorted(ok.items(), key=lambda kv: kv[1]["wer"]):
        gpu = f"{v['gpu_mb']} MB" if v["gpu_mb"] is not None else "–"
        L.append(f"| {k} | **{v['wer']:.1f}%** | " + " | ".join(f"{v['files'][s]['wer']:.1f}%" for s in stems)
                 + f" | {v['rtf']:.2f} | {v['piece_max_s']:.2f} s | {gpu} |")
    for k, v in results.items():
        if "error" in v:
            L.append(f"| {k} | {v['error']} |" + " |" * (len(stems) + 3))
    L += ["", "## Errors every model made the same way", "",
          "If all models 'misheard' the same word, the reference is probably wrong (a reading slip). "
          "Check these against the recording and fix references.json, then run again.", ""]
    for s in stems:
        sets = [set(v["files"][s]["errors"]) for v in ok.values()]
        common = sorted(set.intersection(*sets)) if len(sets) > 1 else []
        more = f" … and {len(common) - 25} more" if len(common) > 25 else ""
        L.append(f"- **{s}:** " + ("; ".join(common[:25]) + more if common else "none"))
    for s in stems:
        L += ["", f"## {s}", ""]
        for k, v in ok.items():
            f = v["files"][s]
            L += [f"**{k}**: WER {f['wer']:.1f}% (S{f['S']} D{f['D']} I{f['I']} of {f['words']} words)", "",
                  f"> {f['text']}", "", "Errors: " + ("; ".join(f["errors"]) or "none"), ""]
    (out / "results.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
