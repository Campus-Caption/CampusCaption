"""How good are the live captions in a real lecture hall? Real speakers, real time, realistic rooms.

    python scripts/benchmark_data.py                                   # once: real German talks (TEDx)
    python scripts/benchmark.py --model parakeet --room clean --room hall --room hard
    python scripts/benchmark.py --model whisper-turbo --lecturers 10   # ten lectures at the same time

Every talk is played at normal speed through the real pipeline (voice detection, previews, sentence ends, model),
as a microphone would. Rooms:

  clean   the recording as it is: a headset microphone on a real stage
  hall    lecture hall: echo (RT60 0.8 s) plus other people talking, 15 dB below the speaker
  hard    microphone far from the speaker: long echo (RT60 1.2 s) and loud chatter, only 5 dB below the speaker

Reported per model and room, over every word of every talk:

  word delay   word spoken -> word on screen (median and slowest 10 %): what a reader experiences
  final delay  last word of a caption spoken -> caption finished (median and slowest 10 %)
  WER          wrong words against the human transcript (lower is better)
  rewrites     words that were on screen and then changed or vanished, per 100 words (lower is calmer)
  bad cuts     captions that end in the middle of a phrase
  terms        with --terms: how many of the talk's rare words came out right

When each word was spoken comes from an offline Whisper alignment of the clean recording (cached next to it).
"""
import argparse
import asyncio
import json
import re
import sys
import time
import wave
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

SR, BLOCK = 16000, 640  # 40 ms blocks, like the browser
ROOMS = {"clean": None, "hall": (0.8, 15.0), "hard": (1.2, 5.0)}  # RT60 in s, speech-to-chatter ratio in dB


def words(text: str) -> list[str]:
    text = re.sub(r"\([^)]*\)", " ", text)  # (Lachen), (Applaus)
    return re.findall(r"\w+", text.lower())


def load(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (SR, 1, 2), f"{path}: need 16 kHz mono 16-bit"
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768


def errors(ref: list[str], hyp: list[str]) -> int:
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


# ------------------------------------------------------------------ rooms
def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x[np.abs(x) > 0.005] ** 2))) if np.any(np.abs(x) > 0.005) else 1e-6


def in_room(x: np.ndarray, others: list[np.ndarray], room: str) -> np.ndarray:
    if ROOMS[room] is None:
        return x
    rt60, snr = ROOMS[room]
    rng = np.random.default_rng(7)  # the same room every time

    def echo(sig: np.ndarray, direct: float) -> np.ndarray:
        n = int(rt60 * SR)
        tail = rng.normal(size=n) * 10 ** (-3 * np.arange(n) / n)
        tail[: int(0.004 * SR)] = 0
        tail /= np.sqrt(np.sum(tail ** 2))
        tail[0] = direct
        size = len(sig) + n
        return np.fft.irfft(np.fft.rfft(sig, size) * np.fft.rfft(tail, size), size)[: len(sig)]

    chatter = sum(np.roll(np.resize(o, len(x)), int(rng.integers(len(x)))) / rms(o) for o in others)
    speech = echo(x, 1.5 if room == "hall" else 0.8)
    noise = echo(chatter, 0.0)
    mix = speech / rms(speech) + noise / rms(noise) * 10 ** (-snr / 20)
    return (mix * 0.07).astype(np.float32)


# ------------------------------------------------------------------ when was each word spoken?
def spoken_times(folder: Path, talks: list[dict]) -> None:
    cache = folder / "word_times.json"
    known = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    if any(t["wav"] not in known for t in talks):
        from app.config import Settings
        from app.stt.engines.whisper import WhisperEngine

        cfg = Settings()
        model = WhisperEngine("whisper-turbo", str(Path(cfg.stt_model_dir) / "whisper"), cfg.stt_device, 8)._model
        for t in talks:
            segs, _ = model.transcribe(t["audio"], language=t.get("lang", "de"), beam_size=5, word_timestamps=True)
            known[t["wav"]] = [[w.word.strip(), w.start, w.end] for s in segs for w in s.words]
        cache.write_text(json.dumps(known, ensure_ascii=False), encoding="utf-8")
    for t in talks:
        t["times"] = known[t["wav"]]


# ------------------------------------------------------------------ one talk through the real pipeline
async def stream(session, x: np.ndarray) -> float:
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    t0 = time.monotonic()
    for i in range(0, len(pcm), BLOCK):
        await asyncio.sleep(max(0.0, t0 + (i + BLOCK) / SR - time.monotonic()))  # a block exists once it was spoken
        await session.feed(pcm[i:i + BLOCK].tobytes(), 1)
    return t0


async def caption(mgr, model: str, talk: dict, audio: np.ndarray, terms: list[str]) -> dict:
    from app.stt.types import SessionSettings

    extra = {"terms": terms} if terms else {}
    session = mgr.create(SessionSettings(local_model=model, language=talk.get("lang", "de"), **extra))
    events: list[tuple[float, dict]] = []
    session.broadcast = lambda ev: events.append((time.monotonic(), ev))
    await session.begin(1)
    t0 = await stream(session, np.concatenate([audio, np.zeros(int(1.5 * SR), np.float32)]))
    await session.end()

    shown: dict[int, list[tuple[float, list[str]]]] = {}  # caption -> every version that was on screen
    finals: list[tuple[int, float, str]] = []
    for t, e in events:
        if e["type"] == "partial":
            shown.setdefault(e["utterance"], []).append((t - t0, words(f"{e['committed']} {e['tentative']}")))
        elif e["type"] == "final":
            shown.setdefault(e["utterance"], []).append((t - t0, words(e["text"])))
            if e["text"]:
                finals.append((e["utterance"], t - t0, e["text"]))

    spoken = [(w, end, raw) for raw, _, end in talk["times"] for w in words(raw)[-1:]]
    hyp = [(w, u, j) for u, _, text in finals for j, w in enumerate(words(text))]
    said: dict[tuple[int, int], int] = {}  # (caption, position) -> index of the spoken word
    for m in SequenceMatcher(None, [w for w, *_ in spoken], [w for w, *_ in hyp], autojunk=False).get_matching_blocks():
        for k in range(m.size):
            said[hyp[m.b + k][1:]] = m.a + k

    word_delay, final_delay, cuts = [], [], 0
    for u, t_final, text in finals:
        ws = words(text)
        for j, w in enumerate(ws):
            if (u, j) in said:
                first = next(t for t, v in shown[u] if w in v[max(0, j - 1): j + 2])
                word_delay.append(first - spoken[said[(u, j)]][1])
        last = said.get((u, len(ws) - 1))
        if last is not None:
            final_delay.append(t_final - spoken[last][1])
            cuts += not re.search(r"[.?!,;:…–-]$", spoken[last][2]) and last + 1 < len(spoken)
    rewrites = 0
    for versions in shown.values():
        for (_, a), (_, b) in zip(versions, versions[1:]):
            rewrites += len(a) - sum(m.size for m in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())
    return {"word": word_delay, "final": final_delay, "cuts": cuts, "n": len(finals), "rewrites": rewrites,
            "hyp": [w for w, *_ in hyp], "text": " ".join(t for *_, t in finals)}


def rare_words(talks: list[dict]) -> list[list[str]]:
    """Words only one talk uses, 8+ letters and capitalised (names, nouns, technical terms): what slides would hold."""
    sets = [set(re.findall(r"\b[A-ZÄÖÜ][\w-]{7,}\b", t["text"])) for t in talks]
    return [sorted(s - set().union(*(o for o in sets if o is not s)))[:20] for s in sets]


async def run(model: str, room: str, talks: list[dict], use_terms: bool, lecturers: int = 1) -> tuple[dict, list[dict]]:
    from app.config import Settings
    from app.stt.manager import SessionManager

    mgr = SessionManager(Settings(stt_preload=False, stt_max_sessions=0))
    await mgr.models.ensure(model)
    await mgr.models.transcribe(model, talks[0]["audio"][:3 * SR], "de")  # the first decode is always slow
    rare = rare_words(talks)
    seats = asyncio.Semaphore(lecturers)

    async def lecture(i: int, t: dict) -> dict:
        audio = in_room(t["audio"], [o["audio"] for o in talks if o is not t], room)
        # the list also holds the words of two other talks: real slides are full of terms nobody says
        terms = rare[i] + rare[(i + 1) % len(talks)] + rare[(i + 2) % len(talks)] if use_terms else []
        async with seats:
            return await caption(mgr, model, t, audio, terms)

    # with more lecturers than talks, some talks are given twice, a little later
    everyone = [(i % len(talks), talks[i % len(talks)]) for i in range(max(len(talks), lecturers))]
    out = await asyncio.gather(*(lecture(i, t) for i, t in everyone))
    await mgr.close()
    talks, rare = [t for _, t in everyone], [rare[i] for i, _ in everyone]
    refs = [words(t["text"]) for t in talks]
    n = sum(map(len, refs))
    word, final = (np.array(sum((r[k] for r in out), [])) for k in ("word", "final"))
    heard = sum(w.lower() in r["text"].lower() for ws, r in zip(rare, out) for w in ws)
    return {"word": float(np.median(word)), "word90": float(np.percentile(word, 90)), "final": float(np.median(final)),
            "final90": float(np.percentile(final, 90)),
            "wer": sum(errors(a, r["hyp"]) for a, r in zip(refs, out)) / n,
            "rewrites": 100 * sum(r["rewrites"] for r in out) / n,
            "cuts": sum(r["cuts"] for r in out) / sum(r["n"] for r in out),
            "terms": f"{heard}/{sum(map(len, rare))}"}, out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    here = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("talks", nargs="?", type=Path, default=here / "data/benchmark/talks.json",
                    help='[{"wav": "file.wav", "text": "human transcript", "lang": "de"}, ...], 16 kHz mono 16-bit')
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--room", action="append", choices=list(ROOMS))
    ap.add_argument("--pick", default="", help="only these talks, e.g. 0,3,5 (default: all)")
    ap.add_argument("--lecturers", type=int, default=1, help="lectures at the same time on one server")
    ap.add_argument("--terms", action="store_true", help="give the model each talk's rare words, mixed with others")
    ap.add_argument("--app", type=Path, default=here, help="CampusCaption folder to test, e.g. an older version")
    ap.add_argument("--show", action="store_true", help="print the captions")
    a = ap.parse_args()
    sys.path.insert(0, str(a.app.resolve()))
    talks = json.loads(a.talks.read_text(encoding="utf-8"))
    if a.pick:
        talks = [talks[int(i)] for i in a.pick.split(",")]
    for t in talks:
        t["audio"] = load(a.talks.parent / t["wav"])
    spoken_times(a.talks.parent, talks)
    print(f"{len(talks)} talks, {sum(len(t['audio']) for t in talks) / SR:.0f} s, "
          f"{sum(len(words(t['text'])) for t in talks)} words\n"
          f"{'model':<15}{'room':<7}{'word delay':>11}{'slow 10%':>10}{'final':>8}{'slow 10%':>10}{'WER':>8}{'rewrites':>10}{'bad cuts':>10}{'terms':>9}")
    for model in a.model:
        for room in a.room or ["clean"]:
            r, out = asyncio.run(run(model, room, talks, a.terms, a.lecturers))
            print(f"{model:<15}{room:<7}{r['word']:>9.2f} s{r['word90']:>8.2f} s{r['final']:>6.2f} s{r['final90']:>8.2f} s{r['wer']:>8.1%}"
                  f"{r['rewrites']:>10.1f}{r['cuts']:>10.0%}{r['terms']:>9}", flush=True)
            if a.show:
                print("\n".join("    " + o["text"] for o in out))


if __name__ == "__main__":
    main()
