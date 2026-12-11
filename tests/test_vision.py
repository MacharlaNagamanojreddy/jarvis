import sys

import pytest

from conftest import FakeRunner, make_router
from test_agents import run_then


class ScreenRunner:
    """Stands in for `screencapture`: writes a fake PNG to the requested path."""

    def __init__(self, rc=0, size=5000):
        self.calls, self.rc, self.size = [], rc, size

    def __call__(self, argv, **kw):
        self.calls.append(argv)
        if self.rc == 0:
            open(argv[-1], "wb").write(b"\x89PNG" + b"0" * self.size)

        class P:
            returncode = self.rc
        return P()


@pytest.fixture
def mac(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr("jarvis_core.vision.shutil.which", lambda name: None)  # no tesseract


def build(cfg, replies, runner=None):
    runner = runner or ScreenRunner()
    router, client, audit, _ = make_router(cfg, replies, vision_runner=runner)
    return router, client, audit, runner


def confirm_and_run(router, ask, answer="yes"):
    """ask -> (confirmation prompt) -> yes -> screenshot -> analysis. Returns all replies."""
    prompt = router.handle(ask)
    assert "screenshot of your screen" in prompt.text
    return [prompt] + run_then(router.handle(answer))


def test_never_captures_without_a_yes(cfg, mac):
    router, client, audit, runner = build(cfg, ["unused"])
    router.handle("what's on my screen")
    assert runner.calls == []                       # asked, not captured
    assert router.handle("no").text == "Okay, cancelled." and runner.calls == [] and client.calls == []
    router.handle("describe my screen")
    assert "cancelled" in router.handle("what time is it").text and runner.calls == []
    outcomes = [(e["action"], e["outcome"]) for e in audit.tail()]
    assert ("screenshot", "confirmation_requested") in outcomes and ("screenshot", "executed") not in outcomes


def test_describe_screen_end_to_end(cfg, mac):
    router, client, audit, runner = build(cfg, ["You have VS Code open with a Python file."])
    replies = confirm_and_run(router, "What's on my screen?")
    assert runner.calls[0][:4] == ["screencapture", "-x", "-t", "png"]
    assert replies[-1].text == "You have VS Code open with a Python file."
    call = client.calls[0]
    assert call["model"] == cfg.vision_model and call["keep_alive"] == "0" and call["stream"] is False
    image = call["messages"][0]["images"][0]
    assert image.endswith(".png")
    import os
    assert not os.path.exists(image)                # screenshot deleted after analysis
    assert any(e["action"] == "vision" and e["outcome"] == "executed" for e in audit.tail())


def test_visual_question_passes_the_users_question(cfg, mac):
    router, client, *_ = build(cfg, ["It means the file is missing."])
    confirm_and_run(router, "Look at my screen and tell me what this error means")
    assert "what this error means" in client.calls[0]["messages"][0]["content"]
    router2, client2, *_ = build(cfg, ["Two tabs."])
    confirm_and_run(router2, "how many tabs are open on my screen")
    assert "how many tabs are open" in client2.calls[0]["messages"][0]["content"]


def test_ocr_short_and_long_text(cfg, mac):
    router, client, *_ = build(cfg, ["Total due: 42 dollars"])
    assert confirm_and_run(router, "read my screen")[-1].text == "It says: Total due: 42 dollars"
    assert "Transcribe" in client.calls[0]["messages"][0]["content"]
    long_text = "Line of text. " * 60
    router, client, *_ = build(cfg, [long_text])
    last = confirm_and_run(router, "read the text on my screen")[-1]
    assert last.llm_task and last.llm_data == long_text.strip()       # summarised by the chat model as untrusted data
    router, *_ = build(cfg, ["   "])
    assert "couldn't find any readable text" in confirm_and_run(router, "what does my screen say")[-1].text


def test_screenshot_failures_are_explained(cfg, mac, monkeypatch):
    router, *_ = build(cfg, [], ScreenRunner(rc=1))
    router.handle("what's on my screen")
    assert "Screen Recording" in router.handle("yes").text
    router, *_ = build(cfg, [], ScreenRunner(size=10))           # blank/tiny capture
    router.handle("what's on my screen")
    assert "Screen Recording" in router.handle("yes").text
    monkeypatch.setattr(sys, "platform", "linux")
    router, *_ = build(cfg, [])
    router.handle("what's on my screen")
    assert "only supported on macOS" in router.handle("yes").text


def test_vision_model_missing_and_cleanup_on_error(cfg, mac):
    router, client, *_ = build(cfg, [Exception("model 'qwen2.5vl:3b' not found (status code: 404)")])
    last = confirm_and_run(router, "describe my screen")[-1]
    assert "ollama pull qwen2.5vl:3b" in last.text
    import os
    assert not os.path.exists(client.calls[0]["messages"][0]["images"][0])   # deleted even on error
    router, *_ = build(cfg, [ConnectionError("refused")])
    assert "couldn't analyse" in confirm_and_run(router, "describe my screen")[-1].text


def test_keep_images_option(cfg, mac):
    cfg.vision_keep_images = True
    router, client, *_ = build(cfg, ["A desktop."])
    confirm_and_run(router, "describe my screen")
    import os
    assert os.path.exists(client.calls[0]["messages"][0]["images"][0])
    os.remove(client.calls[0]["messages"][0]["images"][0])


# ------------------------------------------------------------------ image files
def test_describe_image_file_in_approved_folder(cfg, mac):
    d = cfg.allowed_dirs[0]
    (d / "holiday_beach.png").write_bytes(b"\x89PNG" + b"1" * 3000)
    (d / "beach_notes.txt").write_text("not an image")
    router, client, *_ = build(cfg, ["A sunny beach with palm trees."])
    reply = router.handle("describe the image holiday beach")
    assert reply.text == "A sunny beach with palm trees."
    assert client.calls[0]["messages"][0]["images"][0].endswith("holiday_beach.png")
    assert (d / "holiday_beach.png").exists()                     # the user's own file is never deleted
    assert "couldn't find an image" in router.handle("describe the picture unicorn").text


def test_image_files_outside_approved_folders_or_sensitive_are_invisible(cfg, mac, tmp_path):
    (tmp_path / "outside.png").write_bytes(b"\x89PNG" + b"1" * 3000)
    (cfg.allowed_dirs[0] / "secret_token.png").write_bytes(b"\x89PNG" + b"1" * 3000)
    router, client, *_ = build(cfg, ["x"])
    assert "couldn't find an image" in router.handle("describe the image outside").text
    assert "couldn't find an image" in router.handle("describe the image secret token").text
    assert client.calls == []


def test_vision_without_brain(cfg, mac):
    router, *_ = build(cfg, [])
    router.brain = None
    assert "language model isn't connected" in router.handle("what's on my screen").text
