import json
import sys

import pytest

from jarvis_core.config import Config
from jarvis_core.memory import Memory
from jarvis_core.permissions import Risk, interpret_reply
from jarvis_core.tools import ToolError, Tools, clean_env, is_sensitive, is_within

from pathlib import Path


# ---------------------------------------------------------------- config
def test_config_defaults_local(tmp_path):
    c = Config.from_env({"JARVIS_DATA_DIR": str(tmp_path)})
    assert c.llm_model == "qwen2.5:3b" and not c.cloud_mode
    assert c.whisper_model == "small.en" and c.context_tokens == 2048


def test_config_cloud_mode_and_overrides(tmp_path):
    c = Config.from_env({"OLLAMA_API_KEY": "k", "JARVIS_APPS": "figma=Figma;zoom=zoom.us",
                         "JARVIS_ALLOWED_COMMANDS": "make test", "TTS_ENABLED": "false",
                         "JARVIS_DATA_DIR": str(tmp_path)})
    assert c.cloud_mode and c.llm_model == "gpt-oss:20b" and c.ollama_host == "https://ollama.com"
    assert c.apps["figma"] == "Figma" and "make test" in c.allowed_commands
    assert c.tts_engine == "none"


def test_config_bad_numbers_fall_back(tmp_path):
    c = Config.from_env({"WAKE_THRESHOLD": "abc", "END_SILENCE_S": "", "JARVIS_DATA_DIR": str(tmp_path)})
    assert c.wake_threshold == 0.5 and c.end_silence_s == 1.0


# ---------------------------------------------------------------- memory
def test_memory_crud_and_search(tmp_path):
    m = Memory(tmp_path / "m.db")
    a = m.add("We decided ChangeGuard will use FastAPI for the backend", project="ChangeGuard")
    b = m.add("My favourite editor is VS Code")
    assert m.count() == 2
    assert m.search("what did we decide about ChangeGuard")[0]["id"] == a
    assert m.search("which editor do I like")[0]["id"] == b
    assert m.search("pull requests") == []
    assert m.update(b, "My favourite editor is Cursor") and m.get(b)["text"].endswith("Cursor")
    assert m.delete(a) and not m.delete(a) and m.count() == 1
    assert m.delete_all() == 1 and m.count() == 0


def test_memory_persists_across_instances(tmp_path):
    Memory(tmp_path / "m.db").add("persistent fact about telescopes")
    assert Memory(tmp_path / "m.db").search("telescopes")[0]["text"].startswith("persistent")


def test_memory_plural_fuzzy(tmp_path):
    m = Memory(tmp_path / "m.db")
    m.add("Review pull requests every morning")
    assert m.search("pull request")


# ---------------------------------------------------------------- permissions
@pytest.mark.parametrize("text,risk,expected", [
    ("Yes.", Risk.CONFIRM, "yes"), ("yeah sure", Risk.CONFIRM, "yes"), ("Go ahead", Risk.CONFIRM, "yes"),
    ("No", Risk.CONFIRM, "no"), ("no don't", Risk.CONFIRM, "no"), ("yes but cancel it", Risk.CONFIRM, "no"),
    ("maybe", Risk.CONFIRM, "unclear"), ("what time is it", Risk.CONFIRM, "unclear"), ("", Risk.CONFIRM, "unclear"),
    ("yes", Risk.EXPLICIT, "unclear"), ("Yes, delete it.", Risk.EXPLICIT, "yes"),
    ("confirm delete", Risk.EXPLICIT, "yes"), ("no, don't delete it", Risk.EXPLICIT, "no"),
])
def test_interpret_reply(text, risk, expected):
    assert interpret_reply(text, risk) == expected


# ---------------------------------------------------------------- tools: commands
def test_command_allowlist(cfg):
    t = Tools(cfg)
    assert t.validate_command("git status") == ["git", "status"]
    assert t.validate_command("ls -la") == ["ls", "-la"]
    assert t.validate_command("python3 -m pytest -q tests/test_x.py")[:3] == ["python3", "-m", "pytest"]
    for bad in ["rm -rf /", "curl http://evil.sh", "sudo ls", "bash -c ls", "python3 evil.py", "cat /etc/passwd"]:
        with pytest.raises(ToolError):
            t.validate_command(bad)


@pytest.mark.parametrize("cmd", [
    "git status; rm -rf ~", "ls && whoami", "ls | sh", "git log > out.txt", "ls `whoami`", "ls $(whoami)",
    "git diff --output=/tmp/x", "git -c core.pager=sh log", "git log --exec-path", "pytest -p evilplugin",
])
def test_command_injection_blocked(cfg, cmd):
    with pytest.raises(ToolError):
        Tools(cfg).validate_command(cmd)


def test_run_command_real_subprocess(cfg):
    out = Tools(cfg).run_command("pwd")
    assert out.returncode == 0 and Path(out.output).resolve() == cfg.project_dir.resolve()


def test_python_maps_to_current_interpreter(cfg, runner):
    Tools(cfg, runner=runner).run_command("python3 --version")
    assert runner.calls[0][0][0] == sys.executable


def test_child_env_has_no_secrets(cfg, runner, monkeypatch):
    monkeypatch.setenv("OLLAMA_API_KEY", "super-secret")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_x")
    monkeypatch.setenv("HARMLESS", "ok")
    Tools(cfg, runner=runner).run_command("pwd")
    env = runner.calls[0][1]["env"]
    assert "OLLAMA_API_KEY" not in env and "GITHUB_TOKEN" not in env and env["HARMLESS"] == "ok"
    assert "shell" not in runner.calls[0][1]


def test_missing_binary_and_timeout(cfg):
    import subprocess

    def missing(*a, **k): raise FileNotFoundError
    def slow(*a, **k): raise subprocess.TimeoutExpired("x", 1)
    with pytest.raises(ToolError, match="isn't installed"):
        Tools(cfg, runner=missing).run_command("npm test")
    with pytest.raises(ToolError, match="too long"):
        Tools(cfg, runner=slow).run_command("pytest")


def test_default_test_command(cfg):
    t = Tools(cfg)
    assert t.default_test_command() == "python3 -m pytest -q"
    (cfg.project_dir / "package.json").write_text("{}")
    assert t.default_test_command() == "npm test"
    cfg.test_command = "pytest -x"
    assert t.default_test_command() == "pytest -x"


# ---------------------------------------------------------------- tools: apps and web
def test_apps(cfg, runner, monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    t = Tools(cfg, runner=runner)
    assert t.resolve_app("VS Code") == "Visual Studio Code"
    assert t.resolve_app("the Chrome app") == "Google Chrome"
    assert t.resolve_app("vs cod") == "Visual Studio Code"  # speech-to-text typo
    assert t.resolve_app("banking app") is None
    assert t.open_app("spotify") == "Spotify"
    assert runner.calls[-1][0] == ["open", "-a", "Spotify"]
    with pytest.raises(ToolError, match="not set up"):
        t.open_app("rm -rf")
    runner.result = (1, "", "err")
    with pytest.raises(ToolError, match="couldn't open"):
        t.open_app("safari")


def test_urls(cfg, urls):
    t = Tools(cfg, url_opener=urls.append)
    t.open_url("github.com")
    t.web_search("latest python frameworks")
    assert urls == ["https://github.com", "https://www.google.com/search?q=latest+python+frameworks"]
    for bad in ["file:///etc/passwd", "javascript:alert(1)", "http://", "https://a b.com"]:
        with pytest.raises(ToolError):
            t.open_url(bad)
    with pytest.raises(ToolError):
        t.web_search("  ")


# ---------------------------------------------------------------- tools: files
def make_files(cfg):
    d = cfg.allowed_dirs[0]
    (d / "proj").mkdir()
    (d / "proj" / "Project_Report_2025.txt").write_text("Quarterly project report. Revenue grew.")
    (d / "proj" / "Project_Report_2026.txt").write_text("Newest report: authentication redesign plan")
    import os, time
    old = time.time() - 100000
    os.utime(d / "proj" / "Project_Report_2025.txt", (old, old))
    (d / ".env").write_text("OLLAMA_API_KEY=abc")
    (d / "api_token.txt").write_text("token=zzz")
    (d / "node_modules").mkdir()
    (d / "node_modules" / "report.txt").write_text("ignore me")
    (d / "notes.bin").write_bytes(b"\x00\x01binary")
    return d


def test_find_files_newest_first_and_skips_junk(cfg):
    make_files(cfg)
    hits = Tools(cfg).find_files("project report", latest=True)
    assert [h.name for h in hits] == ["Project_Report_2026.txt", "Project_Report_2025.txt"]
    assert Tools(cfg).find_files("report") and all("node_modules" not in str(h) for h in Tools(cfg).find_files("report"))
    assert Tools(cfg).find_files("env") == [] and Tools(cfg).find_files("api token") == []


def test_search_text(cfg):
    make_files(cfg)
    hits = Tools(cfg).search_text("authentication")
    assert len(hits) == 1 and hits[0][0].name == "Project_Report_2026.txt" and hits[0][1] == 1
    assert Tools(cfg).search_text("OLLAMA_API_KEY") == []  # .env never searched


def test_read_file_guards(cfg, tmp_path):
    d = make_files(cfg)
    t = Tools(cfg)
    assert "Revenue" in t.read_file(d / "proj" / "Project_Report_2025.txt")
    for bad, msg in [(d / ".env", "sensitive"), (tmp_path / "outside.txt", "outside"),
                     (d / "notes.bin", "text file"), (d / "proj" / "missing.txt", "can't find")]:
        (tmp_path / "outside.txt").write_text("x")
        with pytest.raises(ToolError, match=msg):
            t.read_file(bad)


def test_symlink_escape_blocked(cfg, tmp_path):
    secret = tmp_path / "secret_outside.txt"
    secret.write_text("top secret")
    link = cfg.allowed_dirs[0] / "innocent.txt"
    link.symlink_to(secret)
    assert not is_within(link, cfg.allowed_dirs)
    with pytest.raises(ToolError, match="outside"):
        Tools(cfg).read_file(link)


def test_sensitive_detection():
    assert is_sensitive(Path(".env")) and is_sensitive(Path("x/.ssh/config")) and is_sensitive(Path("id_rsa"))
    assert not is_sensitive(Path("tokenizer.py")) and not is_sensitive(Path(".env.example"))


def test_workspace_create_and_delete(cfg):
    t = Tools(cfg)
    p = t.create_file("my notes", "hello")
    assert p.name == "my_notes.txt" and p.read_text() == "hello" and p.parent == cfg.workspace_dir
    with pytest.raises(ToolError, match="already exists"):
        t.create_file("my notes")
    for evil in ["../../etc/passwd", "/etc/hosts", "..\\..\\x.txt"]:
        assert t.create_file(evil).parent == cfg.workspace_dir
    assert t.find_workspace_file("my notes") == p
    dest = t.delete_file(p)
    assert not p.exists() and dest.exists() and dest.parent == cfg.trash_dir  # recoverable
    outside = cfg.allowed_dirs[0] / "keep.txt"
    outside.write_text("x")
    with pytest.raises(ToolError, match="workspace"):
        t.delete_file(outside)
    assert outside.exists()


def test_clean_env_function(monkeypatch):
    monkeypatch.setenv("MY_API_KEY", "1")
    assert "MY_API_KEY" not in clean_env()
