"""Speaker detection: voiceprints per sentence, matched to the voices of the session."""
import asyncio
import json

import numpy as np
import pytest

from app.stt import recognizers
from app.stt.diarizer import VoiceRegistry, normalise
from app.stt.recognizers import ChunkedRecognizer
from tests.fakes import FakeSpeakerModel, fake_voiceprint, pcm16, silence, speech


def voice(seed: int, noise: float = 0.0, rng=np.random.default_rng(7)) -> np.ndarray:
    """A speaker's voiceprint; `noise` makes each sentence a little different, like real ones."""
    v = np.random.default_rng(seed).standard_normal(64)
    if noise:
        v = v + noise * rng.standard_normal(64) * np.linalg.norm(v) / 8
    return normalise(v.astype(np.float32))


# ------------------------------------------------------------------ VoiceRegistry
def test_two_people_on_one_microphone_become_two_voices():
    reg = VoiceRegistry()
    seq = [reg.assign(voice(s, noise=0.5), 3.0, mic=1) for s in (1, 1, 2, 1, 2, 2)]
    assert seq == [1, 1, 2, 1, 2, 2]
    assert reg.names() == {1: "Speaker 1", 2: "Speaker 2"}


def test_short_sentence_never_starts_a_new_voice():
    reg = VoiceRegistry()
    a = reg.assign(voice(1), 3.0, mic=1)
    # "Okay." from someone else: too short to be sure, so it stays with whoever spoke last on this mic
    assert reg.assign(voice(2), 0.8, mic=1) == a
    assert reg.assign(None, 0.4, mic=1) == a  # no voiceprint at all (too short)
    assert len(reg.voices) == 1
    # the same person with enough speech does become a new voice
    assert reg.assign(voice(2), 2.5, mic=1) != a


def test_very_first_sentence_starts_a_voice_even_when_short():
    reg = VoiceRegistry()
    assert reg.assign(voice(1), 0.8, mic=1) == 1


def test_named_microphone_is_one_voice_and_is_recognised_elsewhere():
    reg = VoiceRegistry()
    lec = reg.assign_mic(1, "Lecturer", voice(1, noise=0.3), 4.0)
    assert reg.assign_mic(1, "Lecturer", voice(9), 4.0) == lec  # whatever it sounds like: the mic decides
    # the lecturer's voice reaching an unnamed room microphone is still the lecturer
    assert reg.assign(voice(1, noise=0.3), 3.0, mic=2) == lec
    student = reg.assign(voice(2), 3.0, mic=2)
    assert reg.names() == {lec: "Lecturer", student: "Speaker 1"}
    assert reg.identify(None, 1) == lec  # a sentence still being spoken on the named mic


def test_rename_and_merge():
    reg = VoiceRegistry()
    a = reg.assign(voice(1), 3.0, mic=1)
    b = reg.assign(voice(2), 3.0, mic=1)
    reg.rename(b, "  Anna  ")
    assert reg.names()[b] == "Anna"
    reg.merge(b, a)  # detection split one person in two
    assert list(reg.voices) == [a] and reg.resolve(b) == a
    assert reg.names()[a] == "Anna"  # the name given by the lecturer survives
    assert reg.assign(voice(2), 3.0, mic=1) == a  # the merged voiceprint is part of the voice now


def test_number_of_voices_is_capped():
    reg = VoiceRegistry(max_voices=3)
    ids = {reg.assign(voice(s), 3.0, mic=1) for s in range(10)}
    assert len(reg.voices) == 3 and ids <= set(reg.voices)


def test_identify_changes_nothing():
    reg = VoiceRegistry()
    a = reg.assign(voice(1), 3.0, mic=1)
    assert reg.identify(voice(1), 1) == a
    assert reg.identify(voice(5), 2) == 0  # nobody known for this voice/mic yet
    assert len(reg.voices) == 1


# ------------------------------------------------------------------ recognizer
class ThresholdVad:
    def prob(self, frame):
        return 0.9 if float(np.sqrt(np.mean(frame ** 2))) > 0.05 else 0.0


@pytest.mark.asyncio
async def test_finals_carry_a_voiceprint_and_backlog_never_mixes_voices():
    model = FakeSpeakerModel()
    gate = asyncio.Event()

    async def transcribe(a):
        await gate.wait()  # a slow model: the three sentences queue up
        return "Satz"

    events = []
    rec = ChunkedRecognizer(events.append, transcribe, embed=model.embed, vad=ThresholdVad(), partial_interval=100)
    await rec.start()
    for hz in (220, 220, 330):
        for chunk in np.array_split(np.concatenate([speech(2.0, hz=hz), silence(1.0)]), 30):
            await rec.feed(chunk)
    gate.set()
    await rec.stop()
    finals = [e for e in events if e["type"] == "final" and e["text"]]
    # the two 220 Hz sentences may share one decode, the 330 Hz one must not join them
    assert len(finals) == 2
    a, b = finals
    assert a["speech_s"] > 3.5 and 1.5 < b["speech_s"] < 2.6
    assert float(a["embedding"] @ fake_voiceprint(speech(2.0, hz=220))) > 0.9
    assert float(b["embedding"] @ fake_voiceprint(speech(2.0, hz=330))) > 0.9


# ------------------------------------------------------------------ session
@pytest.fixture()
def detecting(client):
    from app.main import app
    mgr = app.state.captions
    old = mgr.speakers
    mgr.speakers = FakeSpeakerModel()
    sid = client.post("/api/captions/session").json()["session_id"]
    yield sid, mgr.get(sid)
    mgr.speakers = old


def final(utt, text, emb, start=0.0, end=3.0):
    return {"type": "final", "utterance": utt, "text": text, "start": start, "end": end, "latency": 0.1,
            "embedding": emb, "speech_s": end - start}


def test_session_labels_each_voice_and_tells_the_viewers(client, detecting):
    sid, s = detecting
    events = []
    sub = s.subscribe()
    s._on_event(final(1, "Good morning.", voice(1)), s.channel(1), 1)
    assert not s.show_speakers  # one voice so far: no tags
    s._on_event(final(2, "Can you repeat that?", voice(2)), s.channel(1), 1)
    s._on_event(final(3, "Of course.", voice(1)), s.channel(1), 1)
    events = asyncio.run(sub.batch())
    assert [u.speaker for u in s.history] == [1, 2, 1]
    assert s.show_speakers
    voices_ev = [e for e in events if e["type"] == "voices"]
    assert voices_ev and [v["name"] for v in voices_ev[-1]["voices"]] == ["Speaker 1", "Speaker 2"]
    # the new name reaches viewers before the sentence that needs it
    i_voice = events.index(voices_ev[-1])
    i_final = next(i for i, e in enumerate(events) if e["type"] == "final" and e.get("speaker") == 2)
    assert i_voice < i_final
    assert client.get(f"/api/captions/session/{sid}/transcript").text == (
        "Speaker 1: Good morning.\nSpeaker 2: Can you repeat that?\nSpeaker 1: Of course.\n")


def test_named_microphone_keeps_its_name(client, detecting):
    sid, s = detecting
    client.patch(f"/api/captions/session/{sid}/settings", json={"mic_labels": ["Lecturer", ""]})
    s._on_event(final(1, "Welcome.", voice(1)), s.channel(1), 1)
    s._on_event(final(2, "Next slide.", voice(3)), s.channel(1), 1)  # sounds different, still the lecturer mic
    s._on_event(final(1, "A question please.", voice(2)), s.channel(2), 1)
    assert [s.speaker_name(u.speaker) for u in s.history] == ["Lecturer", "Lecturer", "Speaker 1"]


def test_detection_off_falls_back_to_microphones(client, detecting):
    sid, s = detecting
    client.patch(f"/api/captions/session/{sid}/settings", json={"diarize": False})
    s._on_event(final(1, "One.", voice(1)), s.channel(1), 1)
    s._on_event(final(2, "Two.", voice(2)), s.channel(1), 1)
    s._on_event(final(1, "Three.", voice(3)), s.channel(2), 1)
    assert [s.speaker_name(u.speaker) for u in s.history] == ["Mic 1", "Mic 1", "Mic 2"]


def test_partial_shows_a_first_guess_of_the_voice(detecting):
    _, s = detecting
    s._on_event(final(1, "Hello.", voice(1)), s.channel(1), 1)
    s._on_event(final(2, "Hi there.", voice(2)), s.channel(1), 1)
    s._on_event({"type": "partial", "utterance": 3, "committed": "so", "tentative": "", "embedding": voice(2)},
                s.channel(1), 1)
    assert s.live[1]["speaker"] == 2
    s._on_event({"type": "partial", "utterance": 3, "committed": "so what", "tentative": ""}, s.channel(1), 1)
    assert s.live[1]["speaker"] == 2  # the guess sticks for the rest of the sentence
    # a new sentence: until its voiceprint is known, no name rather than "whoever spoke last"
    s._on_event({"type": "partial", "utterance": 4, "committed": "and", "tentative": ""}, s.channel(1), 1)
    assert s.live[1]["speaker"] == 0
    s._on_event({"type": "partial", "utterance": 4, "committed": "and you", "tentative": "", "embedding": voice(8)},
                s.channel(1), 1)
    assert s.live[1]["speaker"] == 0  # a voice nobody matches (yet): still no name


def test_lecturer_renames_and_merges_speakers(client, detecting):
    sid, s = detecting
    for utt, seed in ((1, 1), (2, 2), (3, 3)):
        s._on_event(final(utt, f"Sentence {utt}.", voice(seed)), s.channel(1), 1)
    r = client.patch(f"/api/captions/session/{sid}/voices/2", json={"name": "Anna"})
    assert r.status_code == 200 and {v["name"] for v in r.json()["voices"]} == {"Speaker 1", "Anna", "Speaker 3"}
    r = client.post(f"/api/captions/session/{sid}/voices/3/merge", json={"into": 2})
    assert r.status_code == 200
    assert [s.speaker_name(u.speaker) for u in s.history] == ["Speaker 1", "Anna", "Anna"]
    assert client.post(f"/api/captions/session/{sid}/voices/99/merge", json={"into": 2}).status_code == 404


def test_microphone_voice_is_renamed_through_the_microphone(client, detecting):
    sid, s = detecting
    client.patch(f"/api/captions/session/{sid}/settings", json={"mic_labels": ["Lecturer"]})
    s._on_event(final(1, "Welcome.", voice(1)), s.channel(1), 1)
    vid = s.history[-1].speaker
    assert client.patch(f"/api/captions/session/{sid}/voices/{vid}", json={"name": "X"}).status_code == 409
    client.patch(f"/api/captions/session/{sid}/settings", json={"mic_labels": ["Prof. Weber"]})
    assert s.speaker_name(vid) == "Prof. Weber"


def test_voices_need_the_lecturer(client, detecting, monkeypatch):
    from app.core.config import get_settings
    sid, s = detecting
    s._on_event(final(1, "Hello.", voice(1)), s.channel(1), 1)
    monkeypatch.setattr(get_settings(), "lecturer_secret", "pw", raising=False)
    assert client.patch(f"/api/captions/session/{sid}/voices/1", json={"name": "A"}).status_code == 401


def test_voiceprints_never_leave_the_server(client, detecting):
    """Biometric data: never in the feed, the snapshot, the API or the transcript."""
    sid, s = detecting
    sub = s.subscribe(words=10_000)  # a late phone's snapshot with everything said so far
    s._on_event({"type": "partial", "utterance": 1, "committed": "a", "tentative": "", "embedding": voice(1)},
                s.channel(1), 1)
    s._on_event(final(1, "First.", voice(1)), s.channel(1), 1)
    s._on_event(final(2, "Second.", voice(2)), s.channel(1), 1)
    sent = json.dumps(asyncio.run(sub.batch())) + json.dumps(s.snapshot(10_000)) + json.dumps(s.transcript())
    sent += client.get(f"/api/captions/session/{sid}").text + client.get("/api/captions/engines").text
    assert "embedding" not in sent and "centroid" not in sent


def test_two_voices_stream_through_one_microphone(client, detecting, monkeypatch):
    """End to end over the WebSockets: one unnamed mic, two people (two pitches) taking turns."""
    from tests.test_two_microphones import EnergyVad
    monkeypatch.setattr(recognizers, "make_vad", EnergyVad)
    sid, s = detecting
    audio = np.concatenate([silence(0.3), speech(2.0, hz=220), silence(1.2), speech(2.0, hz=330), silence(1.5)])
    data = pcm16(audio)
    with client.websocket_connect(f"/api/captions/ws/listen/{sid}") as lis:
        assert lis.receive_json()["type"] == "snapshot"
        with client.websocket_connect(f"/api/captions/ws/ingest/{sid}?mic=1") as m1:
            assert m1.receive_json()["type"] == "ready"
            m1.send_json({"type": "start"})
            assert m1.receive_json()["type"] == "started"
            for i in range(0, len(data), 1280):
                m1.send_bytes(data[i:i + 1280])
            m1.send_json({"type": "stop"})
            while m1.receive_json()["type"] != "stopped":
                pass
        finals = []
        for _ in range(300):
            ev = lis.receive_json()
            if ev.get("type") == "final" and ev["text"]:
                finals.append(ev)
                if len(finals) == 2:
                    break
    assert [f["speaker"] for f in finals] == [1, 2] and all(f["mic"] == 1 for f in finals)
    assert [i["label"] for i in s.transcript()] == ["Speaker 1", "Speaker 2"]
