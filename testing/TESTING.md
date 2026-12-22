# Sarv's test copy of CampusCaption

A second, separate copy of the app on the GPU machine: own folder (`~/CampusCaption-test`), own branch
(`sarv-test`), own Python environment, own port (**8081**). The team's app in `~/CampusCaption` on port 8080 is not
touched. This branch keeps the test work safe and visible. It is NOT meant to be merged: it is based on the app of
4 December. What should go into the app is in pull request #51.

## What this branch adds
All switches are in `.env` (template: `.env.test.example`). Their defaults are the original values.

| Switch | What it tests |
|---|---|
| `STT_BEAM_SIZE`, `STT_PREVIEW_BEAM_SIZE` | beam search for finished sentences / for live previews |
| `STT_TERMS_FILE`, `STT_TERMS_AS` | course term list (re-read while running), as Whisper hotwords or prompt |
| `STT_CONTEXT_PREVIOUS` | previous sentence as context |
| `STT_NO_SPEECH_MAX`, `STT_HALLUCINATION_SILENCE`, `STT_FILTER_FILE` | invented text in pauses |
| `STT_VAD_THRESHOLD`, `STT_VAD_NEG_THRESHOLD`, `STT_START_MS` | voice detector strictness |
| `STT_END_SILENCE_MS`, `STT_MAX_UTTERANCE_S`, `STT_PARTIAL_INTERVAL`, `STT_PARTIAL_MIN_S` | delay |
| `STT_LATENCY_LOG` | prints the delay of each finished sentence |

Plus the model test bench (`scripts/stt_bench.py`) from 2-3 Dec.

## Test routine
1. Change ONE switch in `.env`.
2. Restart (Ctrl+C, then the start command).
3. Read the same text (test kit parts 1-6) with the same microphone, or replay a recording.
4. Write down: delay from the console log, wrong words, invented sentences.
5. Change it back or keep it, then the next switch.

Suggested order: `STT_BEAM_SIZE=5` → `STT_TERMS_FILE=testing/terms-example.txt` → `STT_END_SILENCE_MS=450`
→ `STT_MAX_UTTERANCE_S=8` → `STT_PARTIAL_INTERVAL=0.4` + `STT_PARTIAL_MIN_S=0.5` → `STT_CONTEXT_PREVIOUS=true`.

## Test models (22 December)
Cohere Transcribe 2.0, Cohere Nano and Qwen3-ASR run as separate processes. Set `STT_WORKER_SCRIPT` to
`testing/engines/night_engines.py` and the `STT_WORKER_PYTHON_*` / `STT_WORKER_MODELS` paths (see `.env.test.example`).
The model list then also shows "TEST" entries: the same model with different sentence timing.
