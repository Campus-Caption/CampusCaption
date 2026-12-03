# CampusCaption

Live captions for campus lectures or events. Speak into a microphone, captions appear on a beamer or any screen.
Speech recognition runs only on local models: audio never leaves this computer.

| Model | Best for | Needs |
|---|---|---|
| NVIDIA Nemotron 3.5 ASR Streaming 0.6B | fastest and lightest | CPU is enough (~475 MB) |
| Parakeet v3 (default) | fast, 25 European languages | CPU is enough (~465 MB), much faster on an NVIDIA GPU |
| Whisper large-v3-turbo / small | 99 languages | GPU recommended for turbo |
| Mistral Voxtral Mini 4B Realtime | best accuracy | NVIDIA GPU (~16 GB), `pip install -r requirements-voxtral.txt`, ~9 GB download from Hugging Face |

**Lecturer password.** Set `LECTURER_SECRET` in `.env` whenever other people can reach the server. Then starting,
changing, clearing, exporting and ending captions (and streaming the microphone) need that password; the console asks
for it once per browser tab. Viewers (overlay, caption feed) never need it. If it is empty, anyone who can reach the
server can control captions, so only leave it empty on your own machine (127.0.0.1).

**Lecture analysis.** With `ANTHROPIC_API_KEY` set, ending a session sends the transcript (text only) once to
Claude (`CLAUDE_ANALYSIS_MODEL`, default Claude Opus 5.5). The professor gets a report: summary, topic timeline,
where students may get lost, open audience questions, key terms, likely caption errors, review questions and ideas
for the next lecture, plus exact numbers (duration, speaking pace, questions). It can be switched off in the
console, is downloadable as Markdown, and is not stored on the server. Clear this with your data protection
officer before using it with real lectures.

**No audio on disk.** Audio only lives in RAM. `tests/test_no_audio_on_disk.py` streams audio through the whole
pipeline and fails if any file is written or any audio shows up in the logs.

## Quick start (Windows)

1. Double-click `run.bat` (first run installs everything).
2. Optional: edit `.env` (created automatically), e.g. `LECTURER_SECRET=` or `STT_LOCAL_MODEL=`.
3. Open http://127.0.0.1:8080/, choose a speech model, press **Start captions**, allow the microphone.
   `run.bat` downloads the Parakeet model (~465 MB) once during setup and loads it at startup, so the first caption is instant.
4. **Open overlay** shows the captions for the beamer.

Manual start: `pip install -r requirements-local.txt` then `python main.py`. Docker: `docker compose up --build`.

## Students on their phones

Students can follow the captions on their own phones, with no app and no account. They can choose the text size
and colours, and scroll back to the start of the lecture.

1. In `.env` set `HOST=0.0.0.0` and a `LECTURER_SECRET` (the server refuses to listen on the network without one),
   then restart. Windows asks once whether to allow Python through the firewall: allow it for private networks.
2. In the console, **Share with students** shows a room code (e.g. `K7P-42Q`) and a QR code. The caption screen
   on the projector shows them in a corner too (press `j` to hide it).
3. Students scan the QR code, or open `http://<this computer>:8080/watch` and type the code.

Phones must be able to reach this computer (same Wi-Fi, and no client isolation on that network). If the address in the join
link is wrong, for example in Docker or behind a reverse proxy, set `PUBLIC_URL`. **Clear screen** and **End session**
remove the text from the phones as well.

## Several microphones

Under **Microphones** in the console, **Add a microphone** adds up to `STT_MAX_MICS` (default 4), for example a
clip-on microphone for the lecturer plus microphones in the room. Each one is captioned on its own. Give a
microphone a name (e.g. "Lecturer") and its captions show that name; on an unnamed one the speakers are detected by
their voices (see below), or it shows as "Mic 2", "Mic 3" … when speaker detection is off.
When one microphone also picks up what another one captioned a moment ago, the copy is dropped. Turn off **Noise
suppression and automatic volume** for a clip-on microphone: the browser's clean-up is meant for distant voices.

## Who is speaking (speaker detection)

On a microphone **without a name**, the captions say who is talking: "Speaker 1", "Speaker 2", … So one room
microphone is enough to tell the lecturer and the students asking questions apart. A microphone **with a name**
(e.g. "Lecturer") always shows that name, and its voice is recognised on the other microphones too.

- **How:** every caption sentence gets a voiceprint from a small speaker model (3D-Speaker CAM++, ~30 MB,
  downloaded once, ~0.1 s per sentence on a CPU), which is compared with the voices heard so far in the session.
- **Correct it live:** under **Microphones → Speakers** the lecturer can give a speaker a name ("Speaker 2" → "Anna")
  or merge two entries that are the same person. The change applies to everything already captioned, on every
  screen, in the transcript and in the lecture analysis.
- **Limits:** a sentence gets one speaker, so two people talking without a pause between them share a label. Very
  short replies ("Ja.", "Okay.") are given to the closest voice instead of starting a new one. A live line shows
  its speaker once about 1.5 s of it has been heard.
- **Tuning:** `STT_SPEAKER_THRESHOLD` (default 0.45). Check it on a test recording with
  `python scripts/diarize_smoke.py recording.wav`, which prints the speaker of every sentence.
- **Privacy:** voiceprints are biometric data. They exist only in the server's memory, are never written to disk,
  logged or sent to viewers, and are deleted with the session (`tests/test_no_audio_on_disk.py` also checks this
  with speaker detection on). Lecturers can switch detection off in the console, admins with `STT_DIARIZATION=false`.
  Clear its use with your data protection officer, as with the lecture analysis.

## Lecture server with an NVIDIA GPU

Captions appear sooner when the model runs on a GPU: a live preview re-reads the sentence spoken so far, which takes
a CPU seconds for long sentences but a GPU a few hundredths of a second. With several microphones, the GPU also
decodes their sentences together in one batch.

1. **Virtual machine:** the GPU must be passed through to the VM (PCIe passthrough or vGPU). Check with `nvidia-smi`
   inside the VM.
2. **Parakeet / Nemotron on Linux:** `pip install -r requirements-local.txt -r requirements-gpu.txt`. Whisper uses the
   GPU without this. With 8 GB of VRAM, Parakeet, Nemotron and Whisper fit; Voxtral (~16 GB) does not.
3. Run `python scripts/check_gpu.py`: it says whether the GPU is used and times one decode on GPU and CPU.
4. In `.env` set `ENVIRONMENT=production` (no auto-restart when files change) and keep `STT_DEVICE=auto`, or set
   `cuda` to refuse to start without the GPU.
5. **Microphones from other computers need HTTPS:** browsers only allow the microphone on `https://` pages or on
   `localhost`. If the lecturer console runs on a lecture-hall PC, put the server behind a reverse proxy with a TLS
   certificate and set `PUBLIC_URL` to that `https://` address.

The console shows how fast captions are under the microphones: **first words** (speech starts until the first words
show) and **sentence done** (pause until the finished sentence shows). The knobs are `STT_PARTIAL_INTERVAL`,
`STT_PARTIAL_MIN_S` and `STT_ENDPOINT_MS` in `.env`.

## Layout

- `main.py` - run locally
- `app/api/routes/captions.py` - REST + WebSocket API
- `app/stt/` - speech pipeline: VAD, segmenter, local engines (Nemotron / Parakeet / Whisper / Voxtral), speaker detection (`diarizer.py`), optional Claude cleanup, session manager
- `app/templates/`, `frontend/static/` - console (`/`), overlay (`/overlay`) and the students' phone view (`/watch`, `/j/<code>`)
- `scripts/stt_smoke.py` - run a WAV through a real local model and report speed
- `scripts/check_gpu.py` - can the models use the NVIDIA GPU, and how fast is it
- `scripts/diarize_smoke.py` - which speaker said each sentence of a WAV (to tune speaker detection)
- `tests/` - `pip install -r requirements-dev.txt && pytest`

## How we work

Backlog, sprints and code are all here on GitHub: see the [Issues](https://github.com/Campus-Caption/CampusCaption/issues) and the organization's project board. Read [CONTRIBUTING.md](CONTRIBUTING.md) before your first pull request.

## Docker

```bash
docker compose up --build
```

Stop with `Ctrl+C` or `docker compose down`.

## Smoke test

```bash
python scripts/stt_smoke.py sample.wav --language de --realtime
python scripts/stt_smoke.py sample.wav --model whisper-turbo
```
(16 kHz mono WAV: `ffmpeg -i in.mp3 -ar 16000 -ac 1 sample.wav`.)

## Tests

`pytest` never downloads a model. To also run the real-Parakeet test, set `CC_TEST_MODEL_DIR` to a folder that holds
the model.
