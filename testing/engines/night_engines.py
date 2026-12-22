"""Night lab helper: ONE speech model, loaded once, transcribes the app's cuts of every recording.

Runs inside the model's own Python environment (~/night/venv-hf or ~/night/venv-qwen), so nothing clashes with the
app or the test copy. The cuts come from the app's own voice detector + segmenter (night_lab.py prepares them), so
every model hears exactly the same pieces of audio that Whisper hears in the app.

  python night_engines.py ENGINE REPO CUTS_DIR OUT.json CONFIGS.json TERMS.txt
  python night_engines.py ENGINE REPO --smoke CLIP.wav
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

SR = 16000


class Peak:
    def __init__(self):
        self.peak, self._stop = 0, threading.Event()

    def __enter__(self):
        def poll():
            while not self._stop.is_set():
                try:
                    v = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                       capture_output=True, text=True, timeout=5).stdout.split()
                    self.peak = max(self.peak, int(v[0]))
                except Exception:
                    pass
                time.sleep(0.25)
        self._t = threading.Thread(target=poll, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()


def read_wav(p: Path) -> np.ndarray:
    import wave
    with wave.open(str(p)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768


def pad(a: np.ndarray, n: int = 6400) -> np.ndarray:
    return np.pad(a, (0, n - len(a))) if len(a) < n else a


# ---------------------------------------------------------------- engines: load once, return transcribe(audio, terms, prev, cfg)
def load_qwen(repo: str):
    import torch
    from qwen_asr import Qwen3ASRModel
    m = Qwen3ASRModel.from_pretrained(repo, dtype=torch.bfloat16, device_map="cuda:0",
                                      max_inference_batch_size=1, max_new_tokens=256)

    def tr(a, terms, prev, cfg):
        ctx = []
        if terms:
            ctx.append("Fachbegriffe: " + ", ".join(terms))
        if prev:
            ctx.append(prev)
        return (m.transcribe(audio=(pad(a), SR), context=" ".join(ctx), language="German")[0].text or "").strip()
    return tr


def load_granite(repo: str):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    proc = AutoProcessor.from_pretrained(repo)
    tok = proc.tokenizer
    model = AutoModelForSpeechSeq2Seq.from_pretrained(repo, device_map="cuda", dtype=torch.bfloat16)

    def tr(a, terms, prev, cfg):
        instr = ("transcribe the speech to text. Keywords: " + ", ".join(terms)) if terms else \
            "transcribe the speech with proper punctuation and capitalization."
        chat = [{"role": "user", "content": "<|audio|>" + instr}]
        prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        wav = torch.from_numpy(pad(a)).unsqueeze(0)
        inputs = proc(prompt, wav, device="cuda", return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=300, do_sample=False, num_beams=cfg.get("beams", 1))
        new = out[:, inputs["input_ids"].shape[1]:]
        return tok.batch_decode(new, add_special_tokens=False, skip_special_tokens=True)[0].strip()
    return tr


def load_cohere(repo: str):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    proc = AutoProcessor.from_pretrained(repo)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(repo, device_map="cuda", dtype=torch.bfloat16)

    def tr(a, terms, prev, cfg):
        inputs = proc.apply_transcription_request(pad(a), language="de").to(model.device, dtype=model.dtype)
        with torch.no_grad():
            out = model.generate(**inputs, num_beams=cfg.get("beams", 1))
        return proc.decode(out, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])[0].strip()
    return tr


def load_nemotron(repo: str):
    import torch
    from transformers import AutoModelForRNNT, AutoProcessor
    proc = AutoProcessor.from_pretrained(repo)
    model = AutoModelForRNNT.from_pretrained(repo, device_map="cuda")

    def tr(a, terms, prev, cfg):
        inputs = proc(pad(a), sampling_rate=SR, language="de-DE", return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs)
        seq = out.sequences if hasattr(out, "sequences") else out
        return proc.batch_decode(seq, skip_special_tokens=True)[0].strip()
    return tr


def load_qwen_vllm(repo: str):
    from qwen_asr import Qwen3ASRModel
    # 8 GB card: a short context and no CUDA-graph capture, otherwise vLLM reserves memory for 65,536 tokens
    m = Qwen3ASRModel.LLM(model=repo, gpu_memory_utilization=0.8, max_inference_batch_size=1, max_new_tokens=256,
                          max_model_len=4096, enforce_eager=True)

    def tr(a, terms, prev, cfg):
        ctx = []
        if terms:
            ctx.append("Fachbegriffe: " + ", ".join(terms))
        if prev:
            ctx.append(prev)
        return (m.transcribe(audio=(pad(a), SR), context=" ".join(ctx), language="German")[0].text or "").strip()
    return tr


LOADERS = {"qwen_vllm": load_qwen_vllm, "qwen": load_qwen, "granite": load_granite, "cohere": load_cohere, "nemotron": load_nemotron}


def serve(engine: str, repo: str, post: str, terms_file: str) -> int:
    """Worker for the app: load once, then answer requests on stdin.
    Request: one JSON line {"n": samples, "final": bool, "context": str|null} followed by n float32 samples.
    Answer:  one line '@@RESULT {"text": ..., "ms": ...}' on stdout (other output from libraries is ignored)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import postfix
    terms = [t.strip() for t in Path(terms_file).read_text(encoding="utf-8").splitlines()
             if t.strip() and not t.startswith("#")] if terms_file and Path(terms_file).exists() else []
    limit = float(os.environ.get("STT_GPU_LIMIT_MB") or 0)
    if limit:  # shared card (gpu-1): never take the memory the team's app needs; too big = this model fails, not theirs
        import torch
        torch.cuda.set_per_process_memory_fraction(min(1.0, limit * 2**20 / torch.cuda.get_device_properties(0).total_memory))
    tr = LOADERS[engine](repo)
    print("@@READY", flush=True)
    inp = sys.stdin.buffer
    while True:
        head = inp.readline()
        if not head:
            return 0
        req = json.loads(head)
        a = np.frombuffer(inp.read(4 * req["n"]), dtype="<f4").copy()
        t0 = time.monotonic()
        try:
            text = tr(a, terms if engine.startswith("qwen") and terms else None, req.get("context"), {})
            if "digits" in post:
                text = postfix.to_digits(text)
            if "fix" in post and terms:
                text = postfix.term_fix(text, terms)
            out = {"text": text, "ms": round((time.monotonic() - t0) * 1000)}
        except Exception as exc:
            out = {"text": "", "error": str(exc)[:300]}
        sys.stdout.write("@@RESULT " + json.dumps(out, ensure_ascii=False) + "\n")
        sys.stdout.flush()


def main() -> int:
    engine, repo = sys.argv[1], sys.argv[2]
    if sys.argv[3] == "--serve":
        return serve(engine, repo, sys.argv[4] if len(sys.argv) > 4 else "", sys.argv[5] if len(sys.argv) > 5 else "")
    if sys.argv[3] == "--smoke":
        with Peak() as g:
            t0 = time.monotonic()
            tr = LOADERS[engine](repo)
            t1 = time.monotonic()
            a = read_wav(Path(sys.argv[4]))[: 7 * SR]
            text = tr(a, None, None, {})
            t2 = time.monotonic()
        print(json.dumps({"text": text, "gpu_mb": g.peak, "load_s": round(t1 - t0, 1), "run_s": round(t2 - t1, 2)},
                         ensure_ascii=False))
        return 0
    cuts_dir, out, configs = Path(sys.argv[3]), Path(sys.argv[4]), json.loads(Path(sys.argv[5]).read_text())
    if engine == "qwen_vllm":
        import multiprocessing
        multiprocessing.set_start_method("spawn", force=True)
    terms = [t.strip() for t in Path(sys.argv[6]).read_text(encoding="utf-8").splitlines()
             if t.strip() and not t.startswith("#")]
    keys = json.loads(sys.argv[7]) if len(sys.argv) > 7 else None
    res = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"configs": {}}
    with Peak() as g:
        tr = LOADERS[engine](repo)
        for cfg in configs:
            if cfg["id"] in res["configs"]:
                continue
            t0, cuts_s, texts, lat = time.monotonic(), 0.0, {}, []
            for f in sorted(cuts_dir.glob("*.npz")):
                ds, name = f.stem.split("__", 1)
                if keys and ds not in keys:
                    continue
                z = np.load(f)
                pieces, prev = [], None
                for i in range(len(z.files)):
                    a = z[f"arr_{i}"]
                    cuts_s += len(a) / SR
                    tp = time.monotonic()
                    try:
                        t = tr(a, terms if cfg.get("terms") else None, prev if cfg.get("prev") else None, cfg)
                    except Exception as exc:  # one bad piece must not stop the night
                        print(f"  {f.stem} piece {i}: {exc}", flush=True)
                        t = ""
                    lat.append(round(time.monotonic() - tp, 3))
                    pieces.append(t)
                    if t:
                        prev = t
                texts[f"{ds}/{name}"] = pieces
            res["configs"][cfg["id"]] = {"pieces": texts, "seconds": round(time.monotonic() - t0, 1),
                                         "audio_s": round(cuts_s, 1), "latency": lat}
            res["gpu_peak_mb"] = max(res.get("gpu_peak_mb", 0), g.peak)
            out.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
            print(f"  {cfg['id']} done in {res['configs'][cfg['id']]['seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
