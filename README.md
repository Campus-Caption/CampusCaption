<p align="center">
  <img src="docs/images/banner.png?v=c624e58" alt="CampusCaption: live captions on the lecturer's laptop and on a student's phone" width="100%">
</p>

# CampusCaption

**Live captions for lectures and campus events: on the projector, on the desktop and on every student's phone.**

Think of the student in the back row who can't hear the lecturer, the exchange student following in their second
language, or the person with a hearing impairment who usually has to ask a friend for notes. CampusCaption turns what
the lecturer says into text a second or two later, and everyone in the room can read along.

It runs on your own computer. Speech recognition happens locally, the audio is never recorded, never written to disk
and never sent anywhere. Students don't need an app or an account: they scan a QR code and read.

---

## What it looks like

**In the lecture hall.** The captions float over whatever you are showing (slides, any program or a web page), so
everyone can read along without looking away from it.

<img src="docs/images/overlay.png?v=2" alt="Live captions floating over slides, a program window and a web browser" width="100%">

**The lecturer's console.** Pick a microphone and a speech model, press *Start captions*, and the captions appear
live. The sentence being spoken is shown in lighter grey until the model is sure.

<img src="docs/images/console.png" alt="Lecturer console showing the current caption" width="100%">

**On the students' phones.** Large, readable text that follows the lecture. Students choose their own text size and
colours (dark, light or high contrast), can scroll back to re-read, and jump back to live with one tap.

<p align="center">
  <img src="docs/images/phone.png" alt="Phone view, dark theme" width="300">
  &nbsp;&nbsp;&nbsp;
  <img src="docs/images/phone-light.png" alt="Phone view with reading settings: light theme, large text" width="300">
</p>

**Joining takes five seconds.** *Share with students* shows a room code and a QR code. Put it on the projector and
students are in.

<img src="docs/images/share.png" alt="Share dialog with QR code and room code" width="100%">

### Also in the box

- **Desktop overlay:** a transparent caption bar that floats above your slides, so captions appear on the projector
  in any app (PowerPoint, PDF, browser). Drag to move, hover for size and colour.
- **Two microphones:** one for the lecturer, one for audience questions. Each line is labelled, e.g.
  *[Lecturer]* / *[Audience]*, and a question picked up by both mics is only shown once.
- **No transcripts:** the text is for reading along live. It can't be downloaded and is deleted when the session ends.
- **Optional password:** so only the lecturer can start, clear or end the captions. Students never need it.

---

## Getting started

### On Windows (the easy way)

1. Download or clone this repository.
2. Double-click **`run.bat`**.
   The first start takes a few minutes: it sets up Python packages and downloads the default speech model (~465 MB).
   After that it starts in seconds.
3. Open **http://127.0.0.1:8080/** in Chrome or Edge.
4. Press **Start captions** and allow the microphone. Say something: the text appears under *Live captions*.

That's it. To let students follow along, click **Share with students** and show the QR code.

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
| `STT_DEVICE` | `auto`, `cuda` or `cpu` for the Whisper and Voxtral models. |

---

## Which speech model should I use?

All models run on your own computer. You can switch between them in the console, even during a lecture.

| Model | Good for | Needs |
|---|---|---|
| **Parakeet v3** (default) | Fast and accurate, 25 European languages | Any modern laptop (~465 MB) |
| **Nemotron 3.5 Streaming** | The fastest and lightest | Any laptop (~475 MB) |
| **Whisper large-v3-turbo** | 99 languages | An NVIDIA GPU is recommended |
| **Whisper small** | 99 languages on modest hardware | Any laptop, lower accuracy |
| **Voxtral Mini 4B** | The most accurate | NVIDIA GPU with ~16 GB, ~9 GB download, plus the optional lines in `requirements.txt` |

**Not sure?** Let your computer decide. This command tries every model you have downloaded on a test recording and
tells you which one is the best fit, by accuracy and by speed:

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

*WER* is the share of words the model got wrong (lower is better); *RTF* is how long it needs per second of audio
(well under 1 is needed for live captions). The built-in sample is short and clear, so for a real decision use a
minute of one of your own lectures (16 kHz mono WAV, e.g. `ffmpeg -i lecture.mp3 -ar 16000 -ac 1 lecture.wav`):

```bash
CC_BENCH_WAV=lecture.wav CC_BENCH_TEXT="what is said in the recording" CC_BENCH_LANG=de pytest tests/test_model_quality.py -s
```

---

## Tips and troubleshooting

- **Phones can't open the link.** Phones and the lecturer's computer must be on the same Wi-Fi, and some campus
  networks block devices from seeing each other. A phone hotspot or the lecture-hall network usually works.
- **Captions lag behind.** The console shows the delay under the captions. If it says the model is too slow,
  switch to Parakeet or Nemotron, or use a computer with an NVIDIA GPU.
- **Wrong words for technical terms.** Speak a little slower at the start of a term, and choose the right language
  instead of *Detect automatically*.
- **The server runs on another machine** (e.g. a GPU server reached through SSH). Set up your laptop once (needs
  Python), then the *Desktop overlay* button opens the caption bar as usual:

  ```
  powershell -ExecutionPolicy Bypass -File setup-overlay-link.ps1
  ```

  The bar runs straight from the server through the SSH tunnel, without saving a file, and follows whichever session
  is running. The first time, the browser asks whether it may open Python: tick *Always allow*. Without the setup,
  this command does the same:
  `python -c "import urllib.request as u; exec(u.urlopen('http://localhost:8080/api/captions/overlay.py').read())"`

## Privacy

Audio lives only in memory while it is being turned into text and is never saved. An automated test
(`tests/test_app.py`) streams audio through the whole pipeline and fails if a single file is written or any audio
ends up in the logs. The captions are never saved to a file and
there is no transcript download. When a session ends, its captions are deleted from the server.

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
```

Run the tests with `pytest`. They use stand-in models, so they are fast and never download anything; only
`test_model_quality.py` uses the real models you have on disk.

Work is planned in the [Issues](https://github.com/Campus-Caption/CampusCaption/issues) and the organization's
project board. Pull requests welcome.
