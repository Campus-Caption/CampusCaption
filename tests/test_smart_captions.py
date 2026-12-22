"""Smart sentence ends, the model queue, weak microphones, slide terms, typed captions and the students' signal."""
import asyncio
import io
import threading
import time
import zipfile

import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect

from app import api
from app.stt import recognizers
from app.stt.audio_level import AudioLevel
from app.stt.engines.worker import WorkerEngine
from app.stt.recognizers import ChunkedRecognizer, sounds_complete
from app.stt.scheduler import InferenceScheduler, Job
from app.stt import terms as terms_module
from app.stt.terms import TermFixer, UnreadableSlides, pick_terms, slide_terms
from app.stt.types import FRAME, SessionSettings
from tests.fakes import silence, speech
from tests.test_app import EnergyVad, final, new_session, protected, session_obj  # noqa: F401
from tests.test_pipeline import ThresholdVad


# ------------------------------------------------------------------ smart sentence end
async def _caption(text, audio, delay=0.0, fail_first=False):
    """Stream `audio` at 10x speed; the model always hears `text`."""
    events, calls = [], []

    async def transcribe(a):
        calls.append(len(a))
        if fail_first and len(calls) == 1:
            raise RuntimeError("hiccup")
        await asyncio.sleep(delay)
        return text

    async def no_preview(a):
        return ""

    rec = ChunkedRecognizer(events.append, transcribe, preview=no_preview, vad=ThresholdVad())
    await rec.start()
    for i in range(0, len(audio), FRAME):
        await rec.feed(audio[i:i + FRAME])
        await asyncio.sleep(0.003)
    in_time = [e["text"] for e in events if e["type"] == "final"]
    await rec.stop()
    return in_time, [e["text"] for e in events if e["type"] == "final"], calls


async def test_complete_sentence_ends_after_a_short_pause_and_is_decoded_once():
    audio = np.concatenate([speech(2.0), silence(0.55)])  # shorter than the normal 0.64 s
    done, _, calls = await _caption("Das ist ein ganzer Satz.", audio)
    assert done == ["Das ist ein ganzer Satz."] and len(calls) == 1


async def test_unfinished_sentence_survives_the_same_pause():
    audio = np.concatenate([speech(2.0), silence(0.55), speech(1.0), silence(1.0)])
    _, all_, _ = await _caption("Das ist ein Satz, der", audio)
    assert len(all_) == 1  # one caption, not cut at the hesitation


async def test_failed_draft_is_decoded_again():
    _, all_, calls = await _caption("Das ist ein ganzer Satz.", np.concatenate([speech(2.0), silence(1.0)]), fail_first=True)
    assert all_ == ["Das ist ein ganzer Satz."] and len(calls) == 2


@pytest.mark.parametrize("text,done", [
    ("Das ist ein Test.", True), ("Was passiert hier jetzt?", True), ("Das ist ein Test", False),
    ("Und dann kommt ...", False), ("Wir sehen uns am 3.", False), ("Ja.", False),
])
def test_sounds_complete(text, done):
    assert sounds_complete(text) is done


class Recorder:
    """An engine that notes what it decodes; the first job waits until the test opens the gate."""

    def __init__(self):
        self.calls = []
        self.gate, self.busy = threading.Event(), threading.Event()

    def transcribe(self, audio, language):
        self.calls.append(audio)
        if len(self.calls) == 1:
            self.busy.set()
            self.gate.wait(5)
        return audio


def test_queue_runs_finished_sentences_first_and_only_the_newest_preview():
    q, eng = InferenceScheduler(), Recorder()
    q.submit(Job(eng, "block", "de"))
    assert eng.busy.wait(5)
    old, new = q.submit(Job(eng, "old preview", "de"), "mic1"), q.submit(Job(eng, "new preview", "de"), "mic1")
    q.submit(Job(eng, "cancelled", "de")).cancel()
    sentence = q.submit(Job(eng, "sentence", "de"))
    eng.gate.set()
    assert (sentence.result(5), new.result(5), old.result(5)) == ("sentence", "new preview", "")
    assert eng.calls == ["block", "sentence", "new preview"]
    q.shutdown()
    assert q.submit(Job(eng, "late", "de")).cancelled()


# ------------------------------------------------------------------ graphics card failures
class BrokenGpu:
    """Child process stand-in: the GPU works `good` times, then fails for good in this process."""

    def __init__(self, key, root, device, threads):
        self.device, self.left = device, int(key)

    def transcribe(self, audio, language, terms=None):
        if self.device == "cuda":
            if not self.left:
                raise RuntimeError("CUDA failed with error unknown error")
            self.left -= 1
        elif language == "bad":
            raise ValueError("broken audio")
        return f"{self.device} {len(audio)}"


@pytest.mark.timeout(60)
def test_whisper_survives_a_graphics_card_failure_without_losing_the_sentence():
    eng = WorkerEngine("1", "", "cuda", 1, build=BrokenGpu)
    try:
        audio = np.zeros(5, np.float32)
        first = eng._proc.pid
        assert eng.transcribe(audio, "de") == "cuda 5"
        assert eng.transcribe(audio, "de") == "cuda 5" and eng._proc.pid != first  # failed, restarted, asked again
        eng._proc.kill()  # the process dies
        eng._proc.join()
        assert eng.transcribe(audio, "de") == "cuda 5"
        eng._args = ("0", "", 1)  # from now on the card never works again
        assert eng.transcribe(audio, "de") == "cpu 5"
        pid = eng._proc.pid
        with pytest.raises(RuntimeError, match="broken audio"):  # not a GPU problem: no restart
            eng.transcribe(audio, "bad")
        assert eng._proc.pid == pid
    finally:
        eng.close()


# ------------------------------------------------------------------ many lecturers on one server
def test_lecturers_cannot_touch_each_others_sessions(client):
    a, b = new_session(client), new_session(client)
    assert a["code"] != b["code"]  # starting b did not remove a
    url, key_a, key_b = f"/api/captions/session/{a['session_id']}", {"X-Session-Key": a["key"]}, {"X-Session-Key": b["key"]}
    for headers in (key_b, {"X-Session-Key": ""}):  # another lecturer, or a student who saw the id in the link
        assert client.delete(url, headers=headers).status_code == 403
        assert client.post(f"{url}/say", headers=headers, json={"text": "hi"}).status_code == 403
        assert client.patch(f"{url}/settings", headers=headers, json={"language": "en"}).status_code == 403
    with client.websocket_connect(f"/api/captions/ws/ingest/{a['session_id']}") as ws:
        ws.send_json({"type": "auth", "key": b["key"]})
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
        assert exc.value.code == 4403
    assert "key" not in client.get(url).json()
    assert client.post(f"{url}/say", headers=key_a, json={"text": "Only for a."}).status_code == 200
    assert client.get(url).json()["history"][-1]["text"] == "Only for a."
    assert client.get(f"/api/captions/session/{b['session_id']}").json()["history"] == []


def test_caption_bar_is_tied_to_the_lecturers_own_session(client):
    sid = new_session(client)["session_id"]
    assert f'REMOTE_SESSION = "{sid}"' in client.get(f"/api/captions/overlay.py?session={sid}").text
    assert client.get('/api/captions/overlay.py?session="+evil').status_code == 422


def test_a_laptop_with_the_old_setup_gets_the_lecture_whose_button_was_clicked(client):
    mine, other = new_session(client), new_session(client)
    url = f"/api/captions/session/{mine['session_id']}/remote-overlay"
    assert client.post(url, headers={"X-Session-Key": other["key"]}).status_code == 403
    assert client.post(url, headers={"X-Session-Key": mine["key"]}).status_code == 200
    # a colleague with the new setup in between keeps their own lecture and does not use up the click
    assert f'REMOTE_SESSION = "{other["session_id"]}"' in client.get(f"/api/captions/overlay.py?session={other['session_id']}").text
    assert f'REMOTE_SESSION = "{mine["session_id"]}"' in client.get("/api/captions/overlay.py").text
    assert 'REMOTE_SESSION = ""' in client.get("/api/captions/overlay.py").text  # one click, one bar


# ------------------------------------------------------------------ weak microphones
def _level(amp, noise=0.0, seconds=6.0):
    rng, lv = np.random.default_rng(0), AudioLevel()
    for x, p in ((silence(seconds), 0.0), (speech(seconds, amp), 0.9)):
        x = np.clip(x + rng.normal(0, noise, len(x)).astype(np.float32), -1, 1)
        for i in range(0, len(x) - FRAME, FRAME):
            lv.observe(x[i:i + FRAME], p)
    return lv


def test_microphone_problems_are_named():
    assert _level(0.3, 0.001).problem() == ""
    assert _level(0.003, 0.0002).problem() == "quiet"
    assert _level(5.0, 0.001).problem() == "clipping"
    assert _level(0.1, 0.05).problem() == "noisy"
    dead = AudioLevel()
    for _ in range(int(9 * 16000 / FRAME)):
        dead.observe(np.zeros(FRAME, np.float32), 0.0)
    assert dead.problem() == "silent"


def test_quiet_speech_is_raised_and_normal_speech_untouched():
    quiet, normal = speech(1.0, 0.003), speech(1.0, 0.3)
    boosted = _level(0.003).boost(quiet)
    assert np.abs(boosted).max() > 5 * np.abs(quiet).max() and np.abs(boosted).max() < 1
    assert _level(0.3).boost(normal) is normal


# ------------------------------------------------------------------ slides -> terms -> captions
def pptx(*slides: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for i, s in enumerate(slides, 1):
            z.writestr(f"ppt/slides/slide{i}.xml", f"<p:sld><a:p>{s}</a:p></p:sld>")
    return buf.getvalue()


def test_terms_from_slides():
    deck = pptx("<a:r><a:t>Einführung in Py</a:t></a:r><a:r><a:t>Torch &amp; Scikit-learn</a:t></a:r>",
                "<a:t>WAS IST Backpropagation? Die GPU rechnet ReLU.</a:t>")
    terms = slide_terms(deck)
    assert {"PyTorch", "Scikit-learn", "GPU", "ReLU", "Backpropagation"} <= set(terms)
    assert not {"WAS", "IST", "Die", "rechnet"} & set(terms)
    footer = [f"Hochschule-Augsburg Thema{i}x Kernel-Trick{i}" for i in range(6)]
    assert "Hochschule-Augsburg" not in pick_terms(footer)  # on every slide: not a term of the lecture
    for bad in (b"hello", b"PK\x03\x04broken", b"%PDF-broken", pptx("<a:t>so ist es</a:t>")):
        with pytest.raises(UnreadableSlides):
            slide_terms(bad)


def test_slides_that_unpack_to_gigabytes_are_refused(monkeypatch):
    monkeypatch.setattr(terms_module, "MAX_UNPACKED", 1000)
    slide = "<a:t>PyTorch</a:t>" + " " * 500
    assert slide_terms(pptx(slide)) == ["PyTorch"]
    with pytest.raises(UnreadableSlides):
        slide_terms(pptx(slide, slide))  # each slide is small enough, together they are not


def test_slides_packed_in_an_unusual_way_are_refused():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_BZIP2) as z:
        z.writestr("ppt/slides/slide1.xml", "<a:t>PyTorch</a:t>")
    with pytest.raises(UnreadableSlides):
        slide_terms(buf.getvalue())


def _hangs(pipe):
    pipe.recv_bytes()
    time.sleep(60)


def _dies(pipe):
    raise SystemExit(1)


@pytest.mark.parametrize("child", [_hangs, _dies])
def test_a_slide_file_that_never_finishes_is_given_up(child):
    t0 = time.monotonic()
    with pytest.raises(UnreadableSlides):
        terms_module.read_slides(b"x" * 1_000_000, timeout=3, child=child)
    assert time.monotonic() - t0 < 15


def test_only_one_slide_file_is_read_at_a_time(client, monkeypatch):
    class Busy:
        locked = staticmethod(lambda: True)

    assert client.post("/api/captions/terms", content=pptx("<a:t>PyTorch</a:t>")).json() == {"terms": ["PyTorch"]}
    monkeypatch.setattr(api, "_reading_slides", Busy)
    assert client.post("/api/captions/terms", content=b"x").status_code == 429


@pytest.mark.parametrize("heard,shown", [
    ("Wir nutzen pie torch, und dann", "Wir nutzen PyTorch, und dann"),
    ("die soft max Funktion.", "die Softmax-Funktion."),
    ("mit back propagation", "mit Backpropagation"),
    ("Gradienten und der gradient", "Gradienten und der gradient"),  # an inflected word is not a mistake
    ("it is a bitte in C", "it is a bitte in C"),
    ("Das ist back. Propagation ist", "Das ist back. Propagation ist"),  # never across a sentence end
])
def test_terms_are_spelled_right_and_nothing_else_changes(heard, shown):
    fix = TermFixer(["PyTorch", "Softmax-Funktion", "Backpropagation", "Gradient", "IT", "Byte", "C++"])
    assert fix(heard) == shown


def test_terms_setting_is_cleaned_and_limited():
    s = SessionSettings(terms=["  PyTorch ", "PyTorch", "<b>x</b>", "a", "C++"] + [f"Term{i}" for i in range(99)])
    assert s.terms[:3] == ["PyTorch", "b x b", "C++"] and len(s.terms) == 60


def test_slides_endpoint_and_terms_reach_the_captions(client, fake_local_models, monkeypatch):
    monkeypatch.setattr(recognizers, "SileroVad", EnergyVad)
    from tests.fakes import pcm16
    from tests.test_app import stream

    monkeypatch.setattr(fake_local_models, "transcribe", lambda audio, language: "wir nutzen heute pie torch")
    terms = client.post("/api/captions/terms", content=pptx("<a:t>PyTorch</a:t>")).json()["terms"]
    assert client.post("/api/captions/terms", content=b"nope").status_code == 422
    sid = new_session(client)["session_id"]
    assert client.patch(f"/api/captions/session/{sid}/settings", json={"terms": terms}).status_code == 200
    stream(client, sid, pcm16(np.concatenate([silence(0.3), speech(2.0), silence(1.5)])))
    assert session_obj(client, sid).history[-1].text == "wir nutzen heute PyTorch"
    assert "terms" not in client.get(f"/api/captions/session/{sid}").json()["settings"]  # not for students


# ------------------------------------------------------------------ typed captions and "Can't follow"
def test_typed_caption_reaches_students_without_a_microphone(client):
    sid = new_session(client)["session_id"]
    with client.websocket_connect(f"/api/captions/ws/listen/{sid}?words=100") as phone:
        phone.receive_json()
        assert client.post(f"/api/captions/session/{sid}/say", json={"text": " The mic  is broken. "}).status_code == 200
        ev = phone.receive_json()
        assert (ev["type"], ev["text"]) == ("final", "The mic is broken.")
    assert client.post(f"/api/captions/session/{sid}/say", json={"text": "   "}).status_code == 422
    s = session_obj(client, sid)
    s._on_event(final("Spoken again.", 1), s.channels[1], 1)
    assert [u.id for u in s.history] == [1, 2]


def test_cant_follow_is_a_count_for_the_lecturer_only(client, protected):  # noqa: F811
    ok = {"X-Lecturer-Secret": "s3cret-for-tests"}
    sid = new_session(client, ok)["session_id"]
    url = f"/api/captions/session/{sid}/audience"

    def wait_for(expected):
        deadline = time.monotonic() + 2
        while (got := client.get(url, headers=ok).json()) != expected and time.monotonic() < deadline:
            time.sleep(0.02)
        assert got == expected

    with client.websocket_connect(f"/api/captions/ws/listen/{sid}?words=100") as a, \
            client.websocket_connect(f"/api/captions/ws/listen/{sid}?words=100"), \
            client.websocket_connect(f"/api/captions/ws/listen/{sid}") as console:
        a.send_text("cant_follow")
        a.send_text("cant_follow")  # pressing twice counts once
        console.send_text("cant_follow")  # not a student
        wait_for({"students": 2, "cant_follow": 1})
        a.send_text("following")
        wait_for({"students": 2, "cant_follow": 0})
    assert client.get(url).status_code == 401
    assert client.post(f"/api/captions/session/{sid}/say", json={"text": "x"}).status_code == 401
    assert client.post("/api/captions/terms", content=b"x").status_code == 401


def test_pages_never_contact_another_server(client):
    for page in ("/", "/watch", "/static/css/watch.css", "/static/css/console.css"):
        text = client.get(page).text
        assert "//fonts." not in text and 'src="http' not in text and 'href="http' not in text, page
