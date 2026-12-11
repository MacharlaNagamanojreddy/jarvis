import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jarvis_core.audit import AuditLog  # noqa: E402
from jarvis_core.commands import CommandRouter  # noqa: E402
from jarvis_core.config import Config  # noqa: E402
from jarvis_core.memory import Memory  # noqa: E402
from jarvis_core.tools import Tools  # noqa: E402


@pytest.fixture
def cfg(tmp_path):
    docs = tmp_path / "Documents"
    docs.mkdir()
    proj = tmp_path / "project"
    proj.mkdir()
    return Config.from_env({
        "JARVIS_DATA_DIR": str(tmp_path / "data"),
        "JARVIS_ALLOWED_DIRS": str(docs),
        "JARVIS_WORKSPACE": str(tmp_path / "workspace"),
        "JARVIS_PROJECT_DIR": str(proj),
    })


class FakeRunner:
    """Stands in for subprocess.run and records every call."""

    def __init__(self, returncode=0, stdout="", stderr=""):
        self.calls = []
        self.result = (returncode, stdout, stderr)

    def __call__(self, argv, **kw):
        self.calls.append((argv, kw))
        rc, out, err = self.result

        class P:
            returncode, stdout, stderr = rc, out, err
        return P()


@pytest.fixture
def runner():
    return FakeRunner()


@pytest.fixture
def urls():
    return []


@pytest.fixture
def parts(cfg, runner, urls):
    memory = Memory(cfg.db_path)
    audit = AuditLog(cfg.audit_path)
    tools = Tools(cfg, runner=runner, url_opener=urls.append)
    router = CommandRouter(cfg, memory, tools, audit)
    return router, memory, audit, tools


def speech(n=15, amp=3000, seed=0):
    rng = np.random.default_rng(seed)
    return [(rng.standard_normal(1280) * amp).astype(np.int16) for _ in range(n)]


def silence(n=20, amp=15, seed=1):
    rng = np.random.default_rng(seed)
    return [(rng.standard_normal(1280) * amp).astype(np.int16) for _ in range(n)]


class FakeMic:
    def __init__(self, blocks=()):
        self.blocks = list(blocks)
        self.flushed = 0

    def feed(self, blocks):
        self.blocks.extend(blocks)

    def read(self, timeout=1.0):
        return self.blocks.pop(0) if self.blocks else None

    def flush(self):
        # Real mics would drop JARVIS's own echo here. The scripted fake keeps its queued
        # "future" speech, so we only count the call.
        self.flushed += 1

    def start(self): pass
    def stop(self): pass


class ScriptClient:
    """Fake Ollama client. Non-streaming calls pop scripted replies; streaming calls too."""

    def __init__(self, replies=()):
        self.replies = list(replies)
        self.calls = []

    def chat(self, **kw):
        self.calls.append(kw)
        text = self.replies.pop(0) if self.replies else "ok."
        if isinstance(text, Exception):
            raise text
        if kw.get("stream"):
            return ({"message": {"content": w + " "}} for w in text.split(" "))
        return {"message": {"content": text}}


def make_router(cfg, replies=(), runner=None, urls=None, **kw):
    """Router wired to a scripted LLM, for agent / vision / smart-home tests."""
    from jarvis_core.llm import Brain

    memory = Memory(cfg.db_path)
    audit = AuditLog(cfg.audit_path)
    runner = runner or FakeRunner()
    tools = Tools(cfg, runner=runner, url_opener=(urls if urls is not None else []).append)
    client = ScriptClient(replies)
    brain = Brain(cfg, memory, client=client)
    router = CommandRouter(cfg, memory, tools, audit, brain=brain, **kw)
    return router, client, audit, runner
