import http.client
import json
import threading
import time

import numpy as np
import pytest

from conftest import FakeMic, make_router
from jarvis_core.assistant import Assistant, StdinFeeder
from jarvis_core.dashboard import Dashboard
from jarvis_core.events import EventBus
from jarvis_core.voice import MicStream


class FakeSpeaker:
    def __init__(self):
        self.said, self.stopped = [], 0

    def say(self, t): self.said.append(t)
    def stop(self): self.stopped += 1
    def reset(self): pass

    def say_stream(self, sentences, reset=True):
        for s in sentences:
            self.said.append(s)


class MuteMic(FakeMic):
    muted = False
    on_level = None


@pytest.fixture
def dash(cfg):
    router, client, audit, _ = make_router(cfg, ["Hello there."])
    bus = EventBus()
    mic = MuteMic()
    speaker = FakeSpeaker()
    assistant = Assistant(cfg, router, router.brain, speaker, mic=mic, bus=bus, out=lambda s: None)
    d = Dashboard(cfg, bus, router, assistant, speaker, port=0, token="tok-123")
    d.start()
    yield d
    d.stop()


def call(d, method, path, body=None, token="tok-123", headers=None, host=None):
    c = http.client.HTTPConnection("127.0.0.1", d.port, timeout=5)
    h = {"Host": host or f"127.0.0.1:{d.port}"}
    if token is not None:
        h["X-Jarvis-Token"] = token
    if body is not None or method != "GET":
        h["Content-Type"] = "application/json"
    h.update(headers or {})
    c.request(method, path, body=json.dumps(body) if body is not None else None, headers=h)
    r = c.getresponse()
    raw = r.read()
    try:
        return r.status, json.loads(raw)
    except ValueError:
        return r.status, raw


# ------------------------------------------------------------------ event bus
def test_bus_history_levels_and_subscribers():
    bus = EventBus(history=3)
    q = bus.subscribe()
    for i in range(5):
        bus.publish("user", text=str(i))
    bus.level_update(0.5)
    assert [e["text"] for e in bus.history()] == ["2", "3", "4"]  # ring buffer, levels excluded
    assert q.qsize() == 6 and bus.subscribers == 1
    bus.set_state("speaking"); bus.set_state("speaking")
    assert bus.state == "speaking" and q.qsize() == 7  # duplicate state not re-sent
    bus.unsubscribe(q)
    assert bus.subscribers == 0


def test_stalled_subscriber_never_blocks():
    bus = EventBus()
    bus.subscribe()
    for i in range(1200):
        bus.publish("user", text="x")  # queue (500) fills; publish must keep returning


# ------------------------------------------------------------------ security
def test_page_served_without_token_but_api_needs_it(dash):
    status, body = call(dash, "GET", "/", token=None)
    assert status == 200 and b"J.A.R.V.I.S" in body
    assert call(dash, "GET", "/api/status", token=None)[0] == 401
    assert call(dash, "GET", "/api/status", token="wrong")[0] == 401
    assert call(dash, "GET", "/api/status")[0] == 200


def test_token_in_query_works_for_event_stream_path(dash):
    assert call(dash, "GET", f"/api/status?t=tok-123", token=None)[0] == 200


def test_bad_host_rejected_dns_rebinding(dash):
    assert call(dash, "GET", "/api/status", host="evil.example")[0] == 403
    assert call(dash, "GET", "/", host="evil.example:80", token=None)[0] == 403


def test_cross_origin_post_rejected(dash):
    s, _ = call(dash, "POST", "/api/stop", {}, headers={"Origin": "http://evil.example"})
    assert s == 403
    s, _ = call(dash, "POST", "/api/stop", {}, headers={"Origin": f"http://127.0.0.1:{dash.port}"})
    assert s == 200


def test_post_needs_json_and_size_limit(dash):
    s, _ = call(dash, "POST", "/api/stop", {}, headers={"Content-Type": "text/plain"})
    assert s == 415
    s, _ = call(dash, "POST", "/api/command", {"text": "x" * 40000})
    assert s == 413


def test_server_binds_loopback_only(dash):
    assert dash.server.server_address[0] == "127.0.0.1"


def test_config_never_exposes_secrets(cfg, dash):
    dash.cfg.ollama_api_key = "key-SECRET-1"
    dash.cfg.github_token = "ghp_SECRET2"
    dash.cfg.ha_token = "ha-SECRET3"
    _, body = call(dash, "GET", "/api/config")
    text = json.dumps(body)
    for secret in ("key-SECRET-1", "ghp_SECRET2", "ha-SECRET3"):
        assert secret not in text
    assert body["secrets"]["OLLAMA_API_KEY"] is True and body["secrets"]["CHANGEGUARD_TOKEN"] is False
    assert "key-SECRET-1" not in json.dumps(call(dash, "GET", "/api/status")[1])


# ------------------------------------------------------------------ memory + tasks
def test_memory_crud_with_audit(dash):
    s, b = call(dash, "POST", "/api/memories", {"text": "I like tea", "project": "home"})
    assert s == 201
    mid = b["id"]
    assert call(dash, "GET", "/api/memories")[1][0]["text"] == "I like tea"
    assert call(dash, "PUT", f"/api/memories/{mid}", {"text": "I like coffee"})[0] == 200
    assert call(dash, "GET", "/api/memories")[1][0]["text"] == "I like coffee"
    assert call(dash, "DELETE", f"/api/memories/{mid}", {})[0] == 200
    assert call(dash, "DELETE", f"/api/memories/{mid}", {})[0] == 404
    actions = [e["action"] for e in call(dash, "GET", "/api/audit")[1]]
    assert actions.count("memory_add") == 1 and "memory_delete" in actions
    assert call(dash, "POST", "/api/memories", {"text": "  "})[0] == 400


def test_delete_all_requires_explicit_flag(dash):
    call(dash, "POST", "/api/memories", {"text": "a"}); call(dash, "POST", "/api/memories", {"text": "b"})
    assert call(dash, "DELETE", "/api/memories", {})[0] == 404
    s, b = call(dash, "DELETE", "/api/memories", {"all": True})
    assert s == 200 and b["deleted"] == 2 and call(dash, "GET", "/api/status")[1]["memories"] == 0


def test_tasks_flow(dash):
    tid = call(dash, "POST", "/api/tasks", {"text": "buy milk"})[1]["id"]
    assert call(dash, "GET", "/api/tasks")[1][0]["text"] == "buy milk"
    assert call(dash, "POST", f"/api/tasks/{tid}/done", {})[0] == 200
    assert call(dash, "GET", "/api/tasks")[1] == []
    assert call(dash, "POST", "/api/tasks/999/done", {})[0] == 404


# ------------------------------------------------------------------ control
def test_mute_stops_the_mic_and_is_broadcast(dash):
    q = dash.bus.subscribe()
    s, b = call(dash, "POST", "/api/mic", {"muted": True})
    assert s == 200 and b["muted"] is True and dash.assistant.mic.muted is True
    assert call(dash, "GET", "/api/status")[1]["muted"] is True
    kinds = []
    while not q.empty():
        kinds.append(q.get()["kind"])
    assert "mic" in kinds and "audit" in kinds
    call(dash, "POST", "/api/mic", {"muted": False})
    assert dash.assistant.mic.muted is False


def test_voice_command_mutes_mic_and_dashboard_can_unmute(dash):
    a = dash.assistant
    a.handle_text("mute the microphone")
    assert a.mic.muted
    a.handle_text("unmute the microphone")
    assert not a.mic.muted


def test_mic_endpoint_without_mic(cfg):
    router, *_ = make_router(cfg)
    bus = EventBus()
    a = Assistant(cfg, router, router.brain, FakeSpeaker(), bus=bus, out=lambda s: None)
    d = Dashboard(cfg, bus, router, a, None, port=0, token="t")
    d.start()
    try:
        assert call(d, "POST", "/api/mic", {"muted": True}, token="t")[0] == 409
    finally:
        d.stop()


def test_stop_calls_speaker(dash):
    call(dash, "POST", "/api/stop", {})
    assert dash.speaker.stopped == 1


def test_command_reaches_assistant_and_events_flow(dash):
    q = dash.bus.subscribe()
    s, _ = call(dash, "POST", "/api/command", {"text": "what time is it"})
    assert s == 202
    seen = []
    deadline = time.time() + 5
    while time.time() < deadline and not any(e["kind"] == "assistant" for e in seen):
        try:
            seen.append(q.get(timeout=0.5))
        except Exception:
            pass
    kinds = [e["kind"] for e in seen]
    assert "user" in kinds and "assistant" in kinds
    states = [e["state"] for e in seen if e["kind"] == "state"]
    assert "thinking" in states and "speaking" in states
    assert call(dash, "POST", "/api/command", {"text": ""})[0] == 400


def test_command_queues_for_voice_loop_when_feeder_present(cfg):
    router, *_ = make_router(cfg)
    feeder = StdinFeeder()
    a = Assistant(cfg, router, router.brain, FakeSpeaker(), feeder=feeder, bus=EventBus(), out=lambda s: None)
    d = Dashboard(cfg, a.bus, router, a, None, port=0, token="t")
    d.start()
    try:
        call(d, "POST", "/api/command", {"text": "hello"}, token="t")
        assert feeder.lines.get(timeout=1) == "hello"
    finally:
        d.stop()


def test_confirm_buttons_answer_pending_action(dash, cfg):
    r = dash.router
    dash.assistant.feeder = StdinFeeder()
    r.handle("remember that my cat is Tom")
    assert r.pending is not None
    assert call(dash, "GET", "/api/status")[1]["pending"]
    assert call(dash, "POST", "/api/confirm", {"answer": "yes"})[0] == 202
    assert dash.assistant.feeder.lines.get(timeout=1) == "yes"


def test_confirm_refuses_explicit_delete_by_button(dash):
    r = dash.router
    from jarvis_core.permissions import Risk
    r._ask("Delete it?", Risk.EXPLICIT, lambda: "gone", "delete_file")
    assert call(dash, "POST", "/api/confirm", {"answer": "yes"})[0] == 409
    assert r.pending is not None
    assert call(dash, "POST", "/api/confirm", {"answer": "no"})[0] == 202


def test_confirm_without_pending(dash):
    assert call(dash, "POST", "/api/confirm", {"answer": "yes"})[0] == 409


def test_sse_stream_snapshot_and_live_event(dash):
    c = http.client.HTTPConnection("127.0.0.1", dash.port, timeout=5)
    c.request("GET", "/events?t=tok-123", headers={"Host": f"127.0.0.1:{dash.port}"})
    r = c.getresponse()
    assert r.status == 200 and r.getheader("Content-Type") == "text/event-stream"

    def read_event():
        line = r.fp.readline().decode()
        while not line.startswith("data:"):
            line = r.fp.readline().decode()
        return json.loads(line[5:])

    assert read_event()["kind"] == "snapshot"
    dash.bus.publish("assistant", text="live hello")
    ev = read_event()
    assert ev["kind"] == "assistant" and ev["text"] == "live hello"
    c.close()
    assert call(dash, "GET", "/events", token="bad")[0] == 401


def test_audit_events_are_streamed_without_details(dash):
    q = dash.bus.subscribe()
    dash.router.audit.record("open_app", "executed", app="notes", secret="shh")
    ev = q.get(timeout=1)
    assert ev["kind"] == "audit" and ev["action"] == "open_app" and "shh" not in json.dumps(ev)


# ------------------------------------------------------------------ mic hooks
def test_mic_muted_delivers_silence_and_reports_level():
    mic = MicStream.__new__(MicStream)
    import queue
    mic.q = queue.Queue(); mic.muted = False; mic.on_level = None
    levels = []
    mic.on_level = levels.append
    loud = (np.ones((1280, 1), dtype=np.int16) * 8000)
    mic._callback(loud, 1280, None, None)
    assert mic.q.get().max() == 8000 and levels[-1] > 0.5
    mic.muted = True
    mic._callback(loud, 1280, None, None)
    assert mic.q.get().max() == 0 and levels[-1] == 0.0


def test_dashboard_page_has_no_innerhtml():
    from jarvis_core.dashboard import PAGE
    html = PAGE.read_text()
    assert "innerHTML" not in html and "eval(" not in html and "document.write" not in html


def test_intro_flag_and_launch_id_are_injected_and_logo_is_optional(dash, tmp_path):
    s, html = call(dash, "GET", "/", token=None)
    assert b'name="intro" content="1"' in html and b"__LAUNCH__" not in html and dash.launch_id.encode() in html
    from jarvis_core import dashboard as D
    if not D.LOGO.exists():
        assert call(dash, "GET", "/m8c-logo.png", token=None)[0] == 404
    assert call(dash, "GET", "/m8c-logo.png", token=None, host="evil.example")[0] == 403
    dash.cfg.dashboard_intro = False
    assert b'name="intro" content="0"' in call(dash, "GET", "/", token=None)[1]


def test_dashboard_token_is_stable_across_restarts_and_private(cfg):
    import os, stat
    a = Dashboard._stable_token(cfg)
    assert a == Dashboard._stable_token(cfg) and len(a) >= 20
    mode = stat.S_IMODE(os.stat(cfg.data_dir / "dashboard.token").st_mode)
    assert mode == 0o600
