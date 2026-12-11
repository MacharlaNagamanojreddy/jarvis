"""Scripted end-to-end runs of the real Assistant loop with stand-ins for mic, Whisper,
the LLM and the speakers. Proves the wiring; real audio quality needs a real Mac."""

import sys
import threading
import time

import pytest

from conftest import FakeMic, silence, speech
from test_core import make_files
from test_voice_brain import FakeClient
from jarvis_core.assistant import Assistant, StdinFeeder
from jarvis_core.llm import Brain
from jarvis_core.voice import Speaker


class FakeTranscriber:
    def __init__(self, texts):
        self.texts = list(texts)

    def transcribe(self, audio):
        return self.texts.pop(0) if self.texts else ""


class FakeWake:
    """Feeds the next scripted utterance(s) into the mic each time it 'hears' the wake word."""

    def __init__(self, mic, script, detect_at=None):
        self.mic, self.script, self.calls = mic, list(script), 0
        self.detect_at, self.seen = detect_at, 0

    def wait(self, mic, noise, abort):
        if not self.script:
            raise KeyboardInterrupt
        self.mic.feed(self.script.pop(0))
        self.calls += 1
        return ""

    def detect(self, block, threshold=None):
        self.seen += 1
        return self.detect_at is not None and self.seen >= self.detect_at


def utterance(seed=0):
    return speech(10, seed=seed) + silence(16)


def build(parts, cfg, texts, script, llm="Machine learning lets computers learn from data. It powers many apps.",
          delay=0.0, feeder=None, detect_at=None):
    router = parts[0]
    spoken, out = [], []
    cfg.barge_in = detect_at is not None  # a real mic only hears the *present*; the fake holds future speech

    def play(text, path, stop):
        t0 = time.monotonic()
        while time.monotonic() - t0 < delay and not stop.is_set():
            time.sleep(0.005)
        if not stop.is_set():
            spoken.append(text)

    speaker = Speaker(cfg, synth=lambda t: None, play=play, out=lambda *_: None)
    mic = FakeMic()
    client = FakeClient(llm)
    brain = Brain(cfg, parts[1], client=client)
    chimes = []
    a = Assistant(cfg, router, brain, speaker, transcriber=FakeTranscriber(texts), mic=mic,
                  wake=FakeWake(mic, script, detect_at), feeder=feeder, out=out.append,
                  chime_fn=lambda: chimes.append(1))
    return a, spoken, out, client, chimes


def test_full_wake_conversation(parts, cfg, runner, monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    a, spoken, out, client, chimes = build(
        parts, cfg,
        texts=["Open VS Code", "What is machine learning?", "Goodbye Jarvis"],
        script=[utterance(1) + utterance(2), utterance(3)])
    a.run_wake_mode()                      # returns once the user says goodbye
    assert spoken[0].startswith("Hello. JARVIS is online")
    assert "Opening Visual Studio Code." in spoken                      # fast command, no LLM
    assert runner.calls[0][0] == ["open", "-a", "Visual Studio Code"]
    assert len(client.calls) == 1                                       # only the question hit the LLM
    assert "Machine learning lets computers learn from data." in spoken and "It powers many apps." in spoken
    assert spoken[-1] == "Shutting down. Goodbye."
    assert any(l == "You: Open VS Code" for l in out) and len(chimes) >= 3


def test_voice_confirmation_flow_and_follow_up_without_wake_word(parts, cfg, runner):
    runner.result = (0, "5 passed in 0.2s", "")
    a, spoken, *_ = build(parts, cfg, texts=["Run my tests", "Yes", "go to sleep", "goodbye"],
                          script=[utterance(1) + utterance(2) + utterance(3), utterance(4)])
    a.run_wake_mode()
    assert any(s.startswith("Run python3 -m pytest -q") for s in spoken)
    assert "Tests passed. 5 passed in 0.2s" in spoken
    assert "Going to sleep. Say hey Jarvis when you need me." in spoken
    assert a.wake.calls == 2               # slept, then needed the wake word again for "goodbye"


def test_memory_by_voice_persists_and_is_used_by_llm(parts, cfg):
    a, spoken, out, client, _ = build(
        parts, cfg, texts=["remember that the ChangeGuard launch is in March", "yes",
                           "when is the ChangeGuard launch", "goodbye"],
        script=[utterance(1) + utterance(2) + utterance(3) + utterance(4)], llm="In March.")
    a.run_wake_mode()
    assert any("Should I save this to memory" in s for s in spoken) and "Saved as memory 1." in spoken
    assert "launch is in March" in client.calls[0]["messages"][0]["content"]
    assert "In March." in spoken


def test_read_file_then_llm_summary_with_untrusted_wrapper(parts, cfg):
    make_files(cfg)
    a, spoken, out, client, _ = build(parts, cfg, texts=["read the file Project Report 2026.txt", "goodbye"],
                                      script=[utterance(1) + utterance(2)], llm="It is a redesign plan.")
    a.run_wake_mode()
    assert "Reading Project Report 2026.txt." in spoken and "It is a redesign plan." in spoken
    assert "<untrusted_data>" in client.calls[0]["messages"][-1]["content"]


def test_llm_failure_is_spoken_not_fatal(parts, cfg):
    a, spoken, out, client, _ = build(parts, cfg, texts=["tell me a joke", "goodbye"],
                                      script=[utterance(1) + utterance(2)])
    def boom(**kw): raise ConnectionError("ollama is down")
    client.chat = boom
    a.run_wake_mode()
    assert any("couldn't get an answer" in s for s in spoken) and spoken[-1] == "Shutting down. Goodbye."


def test_barge_in_by_wake_word_cuts_speech_and_listens(parts, cfg):
    long_answer = " ".join(f"Sentence number {i} is here." for i in range(8))
    a, spoken, out, client, chimes = build(parts, cfg, texts=[], script=[], llm=long_answer,
                                           delay=0.2, detect_at=3)
    a.mic.feed(silence(60))                # blocks for the barge-in listener to consume
    a.handle_text("tell me a long story")
    assert a.interrupted is True and 0 <= len(spoken) < 8


def test_enter_key_interrupts_speech(parts, cfg):
    feeder = StdinFeeder()
    long_answer = " ".join(f"Sentence number {i} is here." for i in range(8))
    a, spoken, *_ = build(parts, cfg, texts=[], script=[], llm=long_answer, delay=0.2, feeder=feeder)
    threading.Timer(0.3, feeder.enter.set).start()
    a.handle_text("tell me a long story")
    assert a.interrupted and len(spoken) < 8 and not feeder.enter.is_set()   # flag consumed, next reply plays


def test_typed_text_and_enter_to_talk_while_idle(parts, cfg):
    feeder = StdinFeeder()
    a, spoken, *_ = build(parts, cfg, texts=["goodbye"], script=[], feeder=feeder)
    feeder.lines.put("what time is it")
    assert a._idle() == "what time is it"
    feeder.enter.set()
    assert a._idle() == "" and not feeder.enter.is_set()   # Enter = push-to-talk
    a.mic.feed(utterance(1))
    assert a._conversation("") == "exit"                   # transcribed 'goodbye'


def test_nothing_heard_goes_back_to_idle(parts, cfg):
    a, spoken, out, *_ = build(parts, cfg, texts=[], script=[])
    assert a._conversation("") is None
    assert any("nothing heard" in o for o in out)


def test_cloud_mode_client_headers(cfg):
    from jarvis_core.config import Config
    from jarvis_core.llm import make_client
    c = Config.from_env({"OLLAMA_API_KEY": "abc", "JARVIS_DATA_DIR": str(cfg.data_dir)})
    client = make_client(c)
    assert client._client.headers["authorization"] == "Bearer abc"
    assert str(client._client.base_url).startswith("https://ollama.com")


def test_agent_work_is_announced_then_spoken(cfg):
    """'research X': announce first, do the slow work, then speak sources and the streamed summary."""
    from conftest import make_router
    from test_agents import fake_web

    hits = [("A", "https://a.example/solar"), ("B", "https://www.b.example/pv")]
    router, client, *_ = fake_web(cfg, ["Solar panels turn light into power. They last decades."], hits)
    spoken = []
    speaker = Speaker(cfg, synth=lambda t: None, play=lambda t, p, s: spoken.append(t), out=lambda *_: None)
    a = Assistant(cfg, router, router.brain, speaker, out=lambda *_: None)
    assert a.handle_text("research solar panels") is None
    assert spoken == ["Researching solar panels. This can take a minute.",
                      "I read 2 sources: a.example, b.example.",
                      "Solar panels turn light into power.", "They last decades."]
    assert "<untrusted_data>" in client.calls[0]["messages"][-1]["content"]


def test_smart_home_by_voice(cfg, ha_server=None):
    from conftest import make_router
    from jarvis_core.config import parse_ha_entities
    from test_smarthome import FakeHA, TOKEN
    import http.server

    FakeHA.calls, FakeHA.states = [], {"light.desk_lamp": {"entity_id": "light.desk_lamp", "state": "off", "attributes": {}}}
    srv = http.server.HTTPServer(("127.0.0.1", 0), FakeHA)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        cfg.ha_url, cfg.ha_token = f"http://127.0.0.1:{srv.server_address[1]}", TOKEN
        cfg.ha_entities = parse_ha_entities("desk light=light.desk_lamp")
        router, *_ = make_router(cfg)
        spoken = []
        speaker = Speaker(cfg, synth=lambda t: None, play=lambda t, p, s: spoken.append(t), out=lambda *_: None)
        a = Assistant(cfg, router, router.brain, speaker, out=lambda *_: None)
        a.handle_text("Hey Jarvis, turn on the desk light")
        assert spoken == ["Turning on the desk light."] and FakeHA.states["light.desk_lamp"]["state"] == "on"
    finally:
        srv.shutdown()
