"""Download real German talks for scripts/benchmark.py:   python scripts/benchmark_data.py [folder]

Takes consecutive sentences of TEDx talks from the Multilingual TEDx corpus (test split, human transcripts) and
puts them back on their original timeline, so pauses, hesitations and speaking pace are the speaker's own. The talks
are CC BY-NC-ND 4.0 (Salesky et al., 2021): use them for testing, don't redistribute them. Default folder:
data/benchmark (not part of the repository).
"""
import io
import json
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import httpx
import numpy as np

API = "https://datasets-server.huggingface.co/rows"
SR = 16000
SECONDS = 32        # per talk: many different speakers matter more than long recordings
MAX_GAP_S = 2.0     # the corpus leaves out applause and videos; shorten those holes


def rows(client: httpx.Client, offset: int) -> list[dict]:
    r = client.get(API, params={"dataset": "deepdml/mtedx", "config": "de", "split": "test", "offset": offset, "length": 100})
    r.raise_for_status()
    return [x["row"] for x in r.json()["rows"]]


def decode(data: bytes) -> np.ndarray:
    with av.open(io.BytesIO(data)) as c:
        res = av.AudioResampler(format="s16", layout="mono", rate=SR)
        parts = [f.to_ndarray().ravel() for frame in c.decode(audio=0) for f in res.resample(frame)]
        parts += [f.to_ndarray().ravel() for f in res.resample(None)]
    return np.concatenate(parts)


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/benchmark")
    out.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        talks: dict[str, list[dict]] = {}
        offset = 0
        while page := rows(client, offset):
            for r in page:
                talks.setdefault(r["talk_id"], []).append(r)
            offset += len(page)
            if len(page) < 100:
                break
        index = []
        for talk, segs in talks.items():
            segs.sort(key=lambda r: r["start"])
            segs = segs[3:]  # skip the greeting
            t0 = segs[0]["start"]
            pick = [r for r in segs if r["end"] - t0 <= SECONDS]
            with ThreadPoolExecutor(6) as pool:
                audio = list(pool.map(lambda r: decode(client.get(r["audio"][0]["src"]).raise_for_status().content), pick))
            track, prev_end = [], pick[0]["start"]
            for r, x in zip(pick, audio):
                gap = min(max(0.0, r["start"] - prev_end), MAX_GAP_S)
                track += [np.zeros(int(gap * SR), np.int16), x]
                prev_end = r["end"]
            pcm = np.concatenate(track)
            with wave.open(str(out / f"{talk}.wav"), "wb") as w:
                w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR)
                w.writeframes(pcm.astype("<i2").tobytes())
            text = " ".join(r["transcript"] for r in pick)
            index.append({"wav": f"{talk}.wav", "text": text})
            print(f"{talk}: {len(pcm) / SR:.0f} s, {len(text.split())} words", flush=True)
    (out / "talks.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
