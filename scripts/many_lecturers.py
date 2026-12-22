"""Do several lecturers and their students get along on one running server? Real sockets, real audio, real model.

    python scripts/many_lecturers.py http://127.0.0.1:8080 --lecturers 6 --students 5

Every lecturer opens an own session and streams a different talk (from scripts/benchmark_data.py) in real time, while
the students of that session listen. Checks that every room gets its own captions and nobody else's, that all students
see the same, and that no lecturer can stop another one's session. The sessions are ended afterwards.
"""
import argparse
import asyncio
import json
import os
import re
import statistics
import time
from pathlib import Path

import httpx
import websockets

from benchmark import BLOCK, SR, errors, load, words


async def student(ws_url: str, sid: str, out: list) -> None:
    async with websockets.connect(f"{ws_url}/api/captions/ws/listen/{sid}?words=100") as ws:
        async for msg in ws:
            for ev in (lambda m: m if isinstance(m, list) else [m])(json.loads(msg)):
                out.append(ev)
                if ev["type"] == "ended":
                    return


async def lecture(http: httpx.AsyncClient, ws_url: str, talk: dict, a, secret: dict) -> dict:
    s = (await http.post("/api/captions/session", json={"language": "de", "local_model": a.model})).raise_for_status().json()
    sid, seen = s["session_id"], [[] for _ in range(a.students)]
    rooms = [asyncio.create_task(student(ws_url, sid, o)) for o in seen]
    async with websockets.connect(f"{ws_url}/api/captions/ws/ingest/{sid}?mic=1") as ws:
        await ws.send(json.dumps({"type": "auth", "key": s["key"], **secret}))
        assert json.loads(await ws.recv())["type"] == "ready"
        await ws.send('{"type":"start"}')
        while (m := json.loads(await ws.recv()))["type"] != "started":
            assert m["type"] != "start_failed", m
        pcm = (talk["audio"] * 32767).astype("<i2")
        t0 = time.monotonic()
        for i in range(0, len(pcm), BLOCK):
            await asyncio.sleep(max(0.0, t0 + (i + BLOCK) / SR - time.monotonic()))
            await ws.send(pcm[i:i + BLOCK].tobytes())
        await ws.send('{"type":"stop"}')
        while json.loads(await ws.recv())["type"] != "stopped":
            pass
    return {"sid": sid, "key": s["key"], "seen": seen, "rooms": rooms, "talk": talk}


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("server", nargs="?", default="http://127.0.0.1:8080")
    ap.add_argument("--lecturers", type=int, default=6)
    ap.add_argument("--students", type=int, default=5)
    ap.add_argument("--model", default="whisper-turbo")
    a = ap.parse_args()
    folder = Path(__file__).resolve().parent.parent / "data/benchmark"
    talks = json.loads((folder / "talks.json").read_text(encoding="utf-8"))
    for t in talks:
        t["audio"] = load(folder / t["wav"])
    password = os.environ.get("LECTURER_SECRET", "")
    headers = {"X-Lecturer-Secret": password} if password else {}
    async with httpx.AsyncClient(base_url=a.server, headers=headers, timeout=60) as http:
        ws_url = a.server.replace("http", "ws", 1)
        out = await asyncio.gather(*(lecture(http, ws_url, talks[i % len(talks)], a, {"secret": password})
                                     for i in range(a.lecturers)))
        other = (await http.delete(f"/api/captions/session/{out[0]['sid']}", headers={"X-Session-Key": out[-1]["key"]}))
        assert a.lecturers == 1 or other.status_code == 403, "a lecturer could end somebody else's session"
        for r in out:
            (await http.delete(f"/api/captions/session/{r['sid']}", headers={"X-Session-Key": r["key"]})).raise_for_status()
            await asyncio.wait_for(asyncio.gather(*r["rooms"]), 10)
    delays = []
    for n, r in enumerate(out, 1):
        texts = [" ".join(e["text"] for e in o if e["type"] == "final" and e["text"]) for o in r["seen"]]
        assert len(set(texts)) == 1, f"room {n}: the students saw different captions"
        hyp = words(texts[0])
        wer = {t["wav"]: errors(words(t["text"]), hyp) / len(words(t["text"])) for t in talks}
        assert min(wer, key=wer.get) == r["talk"]["wav"], f"room {n} got the captions of another lecture"
        lat = [e["latency"] for e in r["seen"][0] if e["type"] == "final" and e["text"]]
        problems = [e["message"] for e in r["seen"][0] if e["type"] == "error"]
        delays += lat
        print(f"room {n}: {len(hyp):>3} words, {wer[r['talk']['wav']]:.0%} wrong, sentence finished after "
              f"{statistics.median(lat):.2f} s (worst {max(lat):.2f} s) {re.sub(chr(10), ' ', '; '.join(problems))}")
    print(f"OK: {a.lecturers} lecturers, {a.lecturers * a.students} students, sentence finished after "
          f"{statistics.median(delays):.2f} s (worst {max(delays):.2f} s)")


if __name__ == "__main__":
    asyncio.run(main())
