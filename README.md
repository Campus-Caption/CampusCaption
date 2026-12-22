<p align="center">
  <img src="docs/images/banner.png?v=5" alt="CampusCaption: live captions on the lecturer's laptop and on a student's phone" width="100%">
</p>

# CampusCaption

Live captions for lectures, on the projector and on every student's phone.

In most lecture halls, students who hear badly, sit far back or are still learning the language miss part of what is
said. Human captioners are expensive, and the captions built into video tools send the lecture to somebody else's
cloud. CampusCaption is a student project that tries to do this locally: a speech model on the lecturer's laptop or a
university server turns speech into text while it is spoken, and no audio is stored or passed on.

It works, but it is not finished. This page also says what was hard and what we did about it.
More about that, and about what is still open, is in the [wiki](https://github.com/Campus-Caption/CampusCaption/wiki/Challenges).

---

## What it looks like

**In the lecture hall.** The captions float over whatever is on the screen.

<img src="docs/images/overlay.png?v=2" alt="Live captions floating over slides, a program window and a web browser" width="100%">

**For the lecturer.** Choose a sound source and a speech model and press *Start captions*. Words the model is not sure
about yet are shown in grey.

<img src="docs/images/console.png?v=4" alt="Lecturer console showing the current caption" width="100%">

**For the students.** Scan the QR code and read. No app, no account.

<p align="center">
  <img src="docs/images/phone.png?v=4" alt="Phone view, dark theme" width="300">
  &nbsp;&nbsp;&nbsp;
  <img src="docs/images/phone-light.png?v=4" alt="Phone view with reading settings: light theme, large text" width="300">
</p>

<img src="docs/images/share.png?v=4" alt="Share dialog with QR code and room code" width="100%">

---

## What was hard

| Problem | What we do about it |
|---|---|
| **Captions come too late.** Most of the delay is not computing, it is waiting for silence to be sure a sentence is over. | The pause is used: the sentence is recognised as soon as the speaker pauses, so the text is ready when the pause is long enough. |
| **Whisper wastes time on short sentences.** It always processes 30 seconds, even if somebody spoke for four. | We give the large model 15 seconds, which is faster and still accurate. Shorter windows made more mistakes. |
| **Text that jumps while you read it.** | A word is only fixed once two recognitions in a row agree on it. Fixed words don't change until the sentence is finished. |
| **Technical terms.** *PyTorch* becomes "pie torch", most of all in German lectures. | *Add your slides* picks the terms out of a PowerPoint or PDF and gives them to the model. |
| **Nobody tells the lecturer that captions are failing.** | Students can press *Can't follow*. The lecturer sees how many did, never who. The console also says when a microphone is muted, too quiet or distorted. |
| **One bad microphone ends everything.** | Quiet speech is raised automatically. Videos and online guests can be captioned from the computer's own sound, and a line can be typed by hand. |
| **Graphics card crashes.** | Whisper runs in a process of its own. If the card fails, it is restarted and the same sentence is tried again. |

---

## Getting started

### On Windows (the easy way)

1. Download or clone this repository.
2. Double-click **`run.bat`**.
   The first start takes a few minutes: it sets up Python packages and downloads the default speech model (~465 MB).
   After that it starts in seconds.
3. Open **http://127.0.0.1:8080/** in Chrome or Edge.
4. Press **Start captions** and allow the microphone. Say something: the text appears under *Live captions*.

To let students follow along, click **Share with students** and show the QR code.

> **Windows firewall:** the first time, Windows asks whether Python may use the network. Allow it for
> *private networks*, otherwise phones can't connect.

### On macOS / Linux, or by hand

You need Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # optional settings, see below
python main.py
```

Then open http://127.0.0.1:8080/.

### Settings

Everything works without changing anything. If you want to, edit `.env` (created on the first start):

| Setting | What it does |
|---|---|
| `LECTURER_SECRET` | Password for the lecturer controls. Empty = no password. |
| `STT_LOCAL_MODEL` | Which speech model starts by default (see below). |
| `STT_DEFAULT_LANGUAGE` | `de`, `en`, … or `auto`. |
| `HOST` | `0.0.0.0` lets phones connect (default); `127.0.0.1` keeps it to this computer. |
| `PUBLIC_URL` | Only if the join link shows the wrong address, e.g. behind a reverse proxy. |
| `STT_DEVICE` | `auto`, `cuda` or `cpu` for the Whisper, Voxtral and Cohere models. |
| `STT_END_SILENCE_MS` | Pause that ends a sentence which does not sound complete (default 640). Longer = fewer torn sentences, but later captions. |
| `STT_MAX_SENTENCE_S` | Longest sentence before it is cut (default 12). |

---

## Which speech model should I use?

You can switch models in the console, even during a lecture.

| Model | Good for | Needs |
|---|---|---|
| **Parakeet v3** (default) | Fast and accurate, 25 European languages | Any modern laptop (~465 MB) |
| **Nemotron 3.5 Streaming** | The fastest and lightest | Any laptop (~475 MB) |
| **Whisper large-v3-turbo** | 99 languages | An NVIDIA GPU is recommended |
| **Whisper small** | 99 languages on modest hardware | Any laptop, lower accuracy |
| **Voxtral Mini 4B** | The most accurate | NVIDIA GPU with ~16 GB, ~9 GB download, plus the optional lines in `requirements.txt` |
| **Cohere Transcribe 2.0** | Fewest mistakes in our German tests; choose the language, it can't detect it | NVIDIA GPU with ~5 GB free, ~4.5 GB download, plus the optional lines in `requirements.txt` |

To see which one suits your computer, run every downloaded model on a short test recording:

```bash
pytest tests/test_model_quality.py -s
```

```
Speech models on speech_en.wav (5.4 s, language en), best first:
  model             WER    RTF  live?  transcript
  whisper-small    0.0%   0.03  yes    The quick brown fox jumps over the lazy dog, this is a test of ...
  parakeet         0.0%   0.06  yes    The quick brown fox jumps over the lazy dog, this is a test of ...
  nemotron            -      -  -      skipped: not downloaded

  Best option on this computer: whisper-small (WER 0%, RTF 0.03). Set STT_LOCAL_MODEL=whisper-small in .env.
```

*WER* is the share of wrong words; *RTF* is the computing time per second of audio. This sample is short and clean, so
it only shows whether a model works and is fast enough. For a realistic comparison run
`python scripts/benchmark_data.py` once and then `python scripts/benchmark.py --model parakeet --room hall`.

---

## Tips and troubleshooting

- **Phones can't open the link.** Phones and the lecturer's computer must be on the same Wi-Fi, and some campus
  networks block devices from seeing each other. A phone hotspot or the lecture-hall network usually works.
- **Captions lag behind.** The console shows the delay under the captions. If it says the model is too slow,
  switch to Parakeet or Nemotron, or use a computer with an NVIDIA GPU.
- **Wrong words for technical terms.** Use *Add your slides*, and choose the language instead of *Detect
  automatically*.
- **Several lecturers share one server.** Each one opens the page and gets their own session, room code and QR code.
  They can't see or end each other's sessions.
- **The server runs on another machine** (e.g. a GPU server reached through SSH). Each laptop is set up once (needs
  Python), then the *Desktop overlay* button opens the caption bar as usual:

  ```
  powershell -ExecutionPolicy Bypass -File setup-overlay-link.ps1
  ```

  The bar runs straight from the server through the SSH tunnel, without saving a file, and shows your own lecture. The first time, the browser asks whether it may open Python: tick *Always allow*. Without the setup,
  this command does the same:
  `python -c "import urllib.request as u; exec(u.urlopen('http://localhost:8080/api/captions/overlay.py').read())"`

## Privacy

Audio lives only in memory while it is being turned into text and is never saved. An automated test
(`tests/test_app.py`) streams audio through the whole pipeline and fails if a single file is written or any audio
ends up in the logs. This is a live caption tool, not a
transcript: the server only remembers the last 50 sentences, for phones that join or reconnect, never writes them to a
file, and deletes them when the session ends. Slides are read in memory and forgotten; only the list of terms is kept,
in the lecturer's browser. The pages load nothing from other servers.

---

## For developers

```
main.py                 start the server (downloads the default model first)
app/main.py             FastAPI app and the two pages
app/api.py              REST + WebSocket API
app/config.py           settings from .env
app/desktop_overlay.py  the floating caption bar (tkinter)
app/stt/                speech pipeline: voice detection -> sentence cutting -> recognizer -> sessions, plus model engines
frontend/               index.html (console), watch.html (phones), static/ (CSS, app.js, icons)
tests/                  pytest: app + pipeline with fake models, and the real-model comparison
scripts/                the benchmark and its download script
```

Run the tests with `pytest`. They use stand-in models, so they are fast and never download anything; only
`test_model_quality.py` uses the real models you have on disk.

Work is planned in the [Issues](https://github.com/Campus-Caption/CampusCaption/issues) and the organization's
project board. Pull requests welcome.
