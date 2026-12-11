"""Regression tests for bugs found in review."""

import os
import shutil
import subprocess
import sys
import threading
import types
from pathlib import Path

import pytest

from conftest import make_router
from jarvis_core import main as jarvis_main
from jarvis_core.assistant import Assistant
from jarvis_core.permissions import Risk, interpret_reply
from jarvis_core.tools import ToolError

ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------ screenshots
@pytest.mark.parametrize("keep", [False, True])
def test_interrupted_screenshot_is_still_deleted(cfg, monkeypatch, keep):
    monkeypatch.setattr(sys, "platform", "darwin")
    cfg.vision_keep_images = keep
    taken = []

    def capture(argv, **_):
        Path(argv[-1]).write_bytes(b"x" * 2000)
        taken.append(Path(argv[-1]))
        return types.SimpleNamespace(returncode=0)

    router, client, *_ = make_router(cfg)
    router.vision._run = capture
    speaker = types.SimpleNamespace(say=lambda t: None, stop=lambda: None)
    assistant = Assistant(cfg, router, router.brain, speaker, out=lambda *_: None)

    def cut_off(sentences):  # the user interrupts "Got it. Looking now."
        list(sentences)
        assistant.interrupted = bool(taken)

    assistant._speak = cut_off
    assistant.handle_text("what's on my screen")
    assistant.handle_text("yes")
    assert client.calls == []  # analysis was skipped
    assert taken[0].exists() is keep
    taken[0].unlink(missing_ok=True)


# ------------------------------------------------------------------ app launcher
def run_launcher(tmp_path, exit_codes: str, **env):
    """Run app_runner.sh with a stand-in python that exits with the given codes in turn."""
    app, tools = tmp_path / "app", tmp_path / "tools"
    (app / ".venv" / "bin").mkdir(parents=True)
    tools.mkdir()
    (app / "codes").write_text("\n".join(exit_codes.split()) + "\n")
    stubs = {
        app / ".venv" / "bin" / "python":
            'echo run >> runs; code=$(sed -n "$(wc -l < runs | tr -d " ")p" codes); exit ${code:-1}',
        tools / "osascript": f'echo alert >> "{tmp_path}/alerts"',
    }
    for path, body in stubs.items():
        path.write_text(f"#!/bin/bash\n{body}\n")
        path.chmod(0o755)
    env = {**os.environ, "PATH": f"{tools}:{os.environ['PATH']}", "JARVIS_RETRY_S": "0", **env}
    proc = subprocess.run(["bash", str(ROOT / "scripts" / "app_runner.sh"), str(app), str(tmp_path / "data")],
                          env=env, capture_output=True, text=True, timeout=30)
    runs = len((app / "runs").read_text().splitlines())
    return proc.returncode, runs, (tmp_path / "alerts").exists()


needs_bash = pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")


@needs_bash
def test_launcher_gives_up_and_says_so(tmp_path):
    assert run_launcher(tmp_path, "1 1 1 1 1") == (1, 3, True)


@needs_bash
def test_launcher_exits_quietly_on_a_normal_quit(tmp_path):
    assert run_launcher(tmp_path, "1 0") == (0, 2, False)


@needs_bash
def test_launcher_keeps_restarting_after_long_runs(tmp_path):
    # every run counts as "stable", so occasional crashes never add up
    assert run_launcher(tmp_path, "1 1 1 1 1 0", JARVIS_STABLE_S="0") == (0, 6, False)


# ------------------------------------------------------------------ app window
def fake_webview(monkeypatch):
    closed = threading.Event()
    window = types.SimpleNamespace(destroy=closed.set)
    module = types.SimpleNamespace(
        create_window=lambda *a, **k: window,
        start=lambda: closed.wait(5),  # a real window loop returns once the window is destroyed
    )
    monkeypatch.setitem(sys.modules, "webview", module)
    return closed


def test_window_closes_when_the_assistant_says_goodbye(monkeypatch):
    closed = fake_webview(monkeypatch)
    jarvis_main.launch(lambda: None, "http://127.0.0.1/", True, False)
    assert closed.is_set()


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_window_closes_and_reports_failure_if_the_assistant_crashes(monkeypatch):
    closed = fake_webview(monkeypatch)

    def boom():
        raise RuntimeError("microphone failed")

    with pytest.raises(SystemExit) as stop:
        jarvis_main.launch(boom, "http://127.0.0.1/", True, False)
    assert closed.is_set() and stop.value.code == 1


# ------------------------------------------------------------------ command matching
@pytest.mark.parametrize("sentence", [
    "what time is it in Tokyo",
    "what day is my dentist appointment",
    "what day is the team meeting",
    "start a timer for five minutes",
    "open source software is great",
    "remove the background noise from calls",
    "can you remember what I said yesterday",
    "could you please remember my name",
    "can you explain recursion",
])
def test_ordinary_sentences_go_to_the_chat_model(cfg, sentence):
    router, *_ = make_router(cfg)
    assert router.handle(sentence) is None
    assert router.pending is None


@pytest.mark.parametrize("sentence, starts", [
    ("can you open notes", "Opening Notes"),
    ("Could you please open notes for me?", "Opening Notes"),
    ("would you launch the chrome app", "Opening Google Chrome"),
    ("could you remember that I like tea", "Should I save this"),
    ("can you tell me what time it is", "It's "),
    ("what's the time right now", "It's "),
    ("what day is it today", "Today is "),
    ("what is today's date", "Today is "),
    ("open Photoshop", "I'm not set up to open Photoshop"),
    ("delete holiday photos", "I can only delete files"),
])
def test_requests_are_understood(cfg, monkeypatch, sentence, starts):
    monkeypatch.setattr(sys, "platform", "darwin")
    router, *_ = make_router(cfg)
    assert router.handle(sentence).text.startswith(starts)


# ------------------------------------------------------------------ confirmations
@pytest.mark.parametrize("words", ["please open notes", "ok what time is it", "sure but how do it work",
                                   "yes and also email bob"])
def test_a_new_sentence_never_counts_as_yes(words):
    assert interpret_reply(words, Risk.CONFIRM) != "yes"


@pytest.mark.parametrize("words", ["yes", "yes please", "please do", "ok go ahead", "yes save it", "do it"])
def test_plain_approvals_still_work(words):
    assert interpret_reply(words, Risk.CONFIRM) == "yes"


def test_new_command_while_waiting_is_answered_and_cancels(cfg, monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    router, *_ = make_router(cfg)
    router.handle("remember that I like tea")
    reply = router.handle("please open notes")
    assert reply.text == "I've cancelled that. Opening Notes." and router.pending is None
    assert router.memory.count() == 0


def test_new_question_while_waiting_reaches_the_chat_model(cfg):
    router, *_ = make_router(cfg)
    router.handle("remember that I like tea")
    reply = router.handle("explain how rainbows form")
    assert reply.chat == "explain how rainbows form" and router.memory.count() == 0


def test_never_mind_is_acknowledged(cfg):
    router, *_ = make_router(cfg)
    assert router.handle("never mind").text == "Okay."


# ------------------------------------------------------------------ chat history
def test_file_text_leaves_the_history_after_one_follow_up(cfg):
    router, client, *_ = make_router(cfg)
    brain = router.brain
    list(brain.explain("Summarise notes.txt", "SECRET-BODY " * 20))
    list(brain.stream_reply("and what else"))
    assert "SECRET-BODY" in str(client.calls[-1]["messages"])
    list(brain.stream_reply("tell me a joke"))
    assert "SECRET-BODY" not in str(client.calls[-1]["messages"])
    assert "Summarise notes.txt" in str(client.calls[-1]["messages"])
    assert all(set(m) == {"role", "content"} for m in client.calls[-1]["messages"])


# ------------------------------------------------------------------ commands stay inside approved folders
@pytest.mark.parametrize("command", ["ls /Users", "ls ..", "ls ~", "git diff --no-index a b", "git log ../../secret"])
def test_commands_cannot_look_outside(cfg, command):
    router, *_ = make_router(cfg)
    with pytest.raises(ToolError):
        router.tools.validate_command(command)


@pytest.mark.parametrize("command", ["ls", "ls src", "git log origin/main..HEAD", "git diff --stat"])
def test_normal_commands_still_allowed(cfg, command):
    router, *_ = make_router(cfg)
    router.tools.validate_command(command)


# ------------------------------------------------------------------ one instance
def test_only_one_voice_assistant_at_a_time(tmp_path):
    first = jarvis_main.single_instance(tmp_path)
    assert first and jarvis_main.single_instance(tmp_path) is None
    first.close()
    again = jarvis_main.single_instance(tmp_path)
    assert again
    again.close()
