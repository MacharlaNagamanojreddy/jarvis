"""Configuration, loaded from environment variables (.env)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_RATE = 16000  # fixed: Whisper and openWakeWord both expect 16 kHz mono

# Spoken name -> real macOS application name. Only apps listed here can be opened.
DEFAULT_APPS = {
    "vs code": "Visual Studio Code",
    "vscode": "Visual Studio Code",
    "visual studio code": "Visual Studio Code",
    "code": "Visual Studio Code",
    "cursor": "Cursor",
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "safari": "Safari",
    "firefox": "Firefox",
    "terminal": "Terminal",
    "finder": "Finder",
    "notes": "Notes",
    "calendar": "Calendar",
    "mail": "Mail",
    "messages": "Messages",
    "music": "Music",
    "spotify": "Spotify",
    "slack": "Slack",
    "postman": "Postman",
    "calculator": "Calculator",
    "preview": "Preview",
    "textedit": "TextEdit",
    "system settings": "System Settings",
    "settings": "System Settings",
}

# Terminal commands JARVIS may run (after you confirm). Matched as an argument prefix.
DEFAULT_COMMANDS = [
    "git status",
    "git log",
    "git diff",
    "git branch",
    "ls",
    "pwd",
    "date",
    "python --version",
    "python3 --version",
    "node --version",
    "npm test",
    "npm run test",
    "pytest",
    "python -m pytest",
    "python3 -m pytest",
]


def _bool(value: str | None, default: bool) -> bool:
    if value is None or value == "":
        return default
    return value.strip().lower() not in ("0", "false", "no", "off")


def _float(value: str | None, default: float) -> float:
    try:
        return float(value) if value not in (None, "") else default
    except ValueError:
        return default


def _int(value: str | None, default: int) -> int:
    try:
        return int(value) if value not in (None, "") else default
    except ValueError:
        return default


def _paths(value: str | None, default: list[Path]) -> list[Path]:
    if not value:
        return default
    return [Path(p).expanduser() for p in re.split(r"[:;]", value) if p.strip()]


HA_ENTITY_RE = re.compile(r"^[a-z_]+\.[a-z0-9_]+$")


def parse_ha_entities(value: str | None) -> dict[str, str]:
    """'desk light=light.desk;fan=fan.bedroom' -> {'desk light': 'light.desk', ...}"""
    out: dict[str, str] = {}
    for item in (value or "").split(";"):
        if "=" not in item:
            continue
        spoken, entity = item.split("=", 1)
        spoken, entity = spoken.strip().lower(), entity.strip().lower()
        if spoken and HA_ENTITY_RE.match(entity):
            out[spoken] = entity
    return out


REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


def parse_repos(value: str | None) -> dict[str, str]:
    """'changeguard=acme/changeguard;jarvis=me/jarvis' (or bare 'acme/changeguard') -> alias map."""
    out: dict[str, str] = {}
    for item in (value or "").split(";"):
        item = item.strip()
        alias, _, repo = item.partition("=") if "=" in item else (item.split("/")[-1], "", item)
        alias, repo = alias.strip().lower(), repo.strip()
        if alias and REPO_RE.match(repo):
            out[alias] = repo
    return out


@dataclass
class Config:
    # --- LLM ---
    llm_model: str = "qwen2.5:3b"
    ollama_host: str = "http://localhost:11434"
    ollama_api_key: str = field(default="", repr=False)
    max_history_turns: int = 10
    context_tokens: int = 2048
    llm_keep_alive: str = "30m"   # keep the model in RAM between turns (Ollama default unloads after 5 min)
    llm_max_tokens: int = 220      # cap spoken answers; long answers are slow to generate and to hear
    whisper_beam: int = 1          # 1 = greedy decoding, the fastest
    # --- speech ---
    whisper_model: str = "small.en"
    whisper_device: str = "auto"
    whisper_compute: str = "int8"
    whisper_language: str | None = "en"
    input_device: str | None = None
    voice: str = "af_heart"
    tts_engine: str = "kokoro"  # kokoro | piper | edge | say | none
    piper_model: str = ""
    # --- wake word / listening ---
    wake_engine: str = "auto"  # auto | openwakeword | whisper
    wake_threshold: float = 0.5
    barge_in: bool = True
    bargein_threshold: float = 0.7
    end_silence_s: float = 1.0
    max_record_s: float = 20.0
    no_speech_timeout_s: float = 6.0
    followup_window_s: float = 8.0
    vad_min_rms: float = 0.012
    vad_ratio: float = 3.0
    # --- memory & data ---
    data_dir: Path = ROOT / "data"
    memory_top_k: int = 4
    # --- computer control ---
    allowed_dirs: list[Path] = field(default_factory=list)
    workspace_dir: Path = Path("~/Documents/JARVIS_workspace").expanduser()
    project_dir: Path = ROOT
    apps: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_APPS))
    allowed_commands: list[str] = field(default_factory=lambda: list(DEFAULT_COMMANDS))
    test_command: str | None = None
    command_timeout_s: int = 120
    search_url: str = "https://www.google.com/search?q={query}"
    confirm_timeout_s: float = 60.0
    # --- agents (v0.5) ---
    code_model: str | None = None   # e.g. qwen2.5-coder:3b; defaults to the chat model
    web_timeout_s: float = 10.0
    web_max_bytes: int = 400_000
    web_allow_private: bool = False  # tests only: lets the stand-in web server on localhost through
    research_max_sources: int = 3
    brave_api_key: str = field(default="", repr=False)   # optional: free tier at brave.com/search/api
    tavily_api_key: str = field(default="", repr=False)  # optional: free tier at tavily.com
    # --- vision (v0.6) ---
    vision_model: str = "qwen2.5vl:3b"
    vision_keep_alive: str = "0"    # unload the vision model right after use (saves RAM on 8 GB)
    vision_keep_images: bool = False
    # --- smart home (v0.7) ---
    ha_url: str = ""
    ha_token: str = field(default="", repr=False)
    ha_entities: dict[str, str] = field(default_factory=dict)  # spoken name -> entity_id
    ha_confirm_domains: set[str] = field(default_factory=lambda: {"climate", "cover"})
    ha_confirm_all: bool = False
    ha_temp_min: float = 10.0
    ha_temp_max: float = 30.0
    ha_timeout_s: float = 5.0
    # --- ChangeGuard / GitHub (v0.8) ---
    github_token: str = field(default="", repr=False)
    github_api_url: str = "https://api.github.com"
    github_repos: dict[str, str] = field(default_factory=dict)  # spoken name -> owner/repo
    github_user: str = ""
    changeguard_url: str = ""
    changeguard_token: str = field(default="", repr=False)
    # --- dashboard (v1.0) ---
    dashboard_port: int = 8765
    dashboard_intro: bool = True   # play the M8C logo animation once per launch

    @property
    def cloud_mode(self) -> bool:
        return bool(self.ollama_api_key)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "jarvis.db"

    @property
    def audit_path(self) -> Path:
        return self.data_dir / "audit.log"

    @property
    def trash_dir(self) -> Path:
        return self.data_dir / "trash"

    @classmethod
    def from_env(cls, env: dict | None = None) -> "Config":
        e = os.environ if env is None else env
        home = Path("~").expanduser()
        cfg = cls()

        cfg.ollama_api_key = (e.get("OLLAMA_API_KEY") or "").strip()
        if cfg.cloud_mode:
            cfg.llm_model = e.get("JARVIS_CLOUD_MODEL") or "gpt-oss:20b"
            cfg.ollama_host = e.get("OLLAMA_CLOUD_HOST") or "https://ollama.com"
        else:
            cfg.llm_model = e.get("JARVIS_MODEL") or cfg.llm_model
            cfg.ollama_host = e.get("OLLAMA_HOST") or cfg.ollama_host
        cfg.max_history_turns = _int(e.get("MAX_HISTORY_TURNS"), cfg.max_history_turns)
        cfg.context_tokens = _int(e.get("CONTEXT_TOKENS"), cfg.context_tokens)
        cfg.llm_keep_alive = (e.get("LLM_KEEP_ALIVE") or cfg.llm_keep_alive).strip()
        cfg.llm_max_tokens = _int(e.get("LLM_MAX_TOKENS"), cfg.llm_max_tokens)
        cfg.whisper_beam = max(1, _int(e.get("WHISPER_BEAM"), cfg.whisper_beam))

        cfg.whisper_model = e.get("WHISPER_MODEL") or cfg.whisper_model
        cfg.whisper_device = e.get("WHISPER_DEVICE") or cfg.whisper_device
        cfg.whisper_compute = e.get("WHISPER_COMPUTE_TYPE") or cfg.whisper_compute
        cfg.whisper_language = (e.get("WHISPER_LANGUAGE", "en") or None)
        cfg.input_device = e.get("INPUT_DEVICE") or None
        cfg.voice = e.get("JARVIS_VOICE") or cfg.voice
        cfg.piper_model = e.get("PIPER_MODEL") or ""
        engine = (e.get("TTS_ENGINE") or "").strip().lower()
        if not _bool(e.get("TTS_ENABLED"), True):
            engine = "none"
        cfg.tts_engine = engine if engine in ("kokoro", "piper", "edge", "say", "none") else "kokoro"

        wake = (e.get("WAKE_ENGINE") or "auto").strip().lower()
        cfg.wake_engine = wake if wake in ("auto", "openwakeword", "whisper") else "auto"
        cfg.wake_threshold = _float(e.get("WAKE_THRESHOLD"), cfg.wake_threshold)
        cfg.barge_in = _bool(e.get("BARGE_IN"), cfg.barge_in)
        cfg.bargein_threshold = _float(e.get("BARGE_IN_THRESHOLD"), cfg.bargein_threshold)
        cfg.end_silence_s = _float(e.get("END_SILENCE_S"), cfg.end_silence_s)
        cfg.max_record_s = _float(e.get("MAX_RECORD_S"), cfg.max_record_s)
        cfg.no_speech_timeout_s = _float(e.get("NO_SPEECH_TIMEOUT_S"), cfg.no_speech_timeout_s)
        cfg.followup_window_s = _float(e.get("FOLLOWUP_WINDOW_S"), cfg.followup_window_s)
        cfg.vad_min_rms = _float(e.get("VAD_MIN_RMS"), cfg.vad_min_rms)
        cfg.vad_ratio = _float(e.get("VAD_RATIO"), cfg.vad_ratio)

        cfg.data_dir = Path(e.get("JARVIS_DATA_DIR") or cfg.data_dir).expanduser()
        if not cfg.data_dir.is_absolute():
            cfg.data_dir = ROOT / cfg.data_dir  # relative paths are relative to the JARVIS folder
        cfg.memory_top_k = _int(e.get("MEMORY_TOP_K"), cfg.memory_top_k)

        cfg.workspace_dir = Path(e.get("JARVIS_WORKSPACE") or cfg.workspace_dir).expanduser()
        cfg.project_dir = Path(e.get("JARVIS_PROJECT_DIR") or cfg.project_dir).expanduser()
        cfg.allowed_dirs = _paths(
            e.get("JARVIS_ALLOWED_DIRS"),
            [home / "Documents", home / "Desktop", home / "Downloads"],
        )
        # the project and workspace folders are always readable
        for extra in (cfg.workspace_dir, cfg.project_dir):
            if extra not in cfg.allowed_dirs:
                cfg.allowed_dirs.append(extra)

        for item in (e.get("JARVIS_APPS") or "").split(";"):
            if "=" in item:
                spoken, real = item.split("=", 1)
                if spoken.strip() and real.strip():
                    cfg.apps[spoken.strip().lower()] = real.strip()
        extra_cmds = [c.strip() for c in (e.get("JARVIS_ALLOWED_COMMANDS") or "").split(";") if c.strip()]
        cfg.allowed_commands.extend(extra_cmds)
        cfg.test_command = (e.get("JARVIS_TEST_COMMAND") or "").strip() or None
        cfg.command_timeout_s = _int(e.get("COMMAND_TIMEOUT_S"), cfg.command_timeout_s)
        cfg.search_url = e.get("JARVIS_SEARCH_URL") or cfg.search_url

        cfg.code_model = (e.get("JARVIS_CODE_MODEL") or "").strip() or None
        cfg.web_timeout_s = _float(e.get("WEB_TIMEOUT_S"), cfg.web_timeout_s)
        cfg.research_max_sources = _int(e.get("RESEARCH_MAX_SOURCES"), cfg.research_max_sources)
        cfg.brave_api_key = (e.get("BRAVE_API_KEY") or "").strip()
        cfg.tavily_api_key = (e.get("TAVILY_API_KEY") or "").strip()

        cfg.vision_model = e.get("JARVIS_VISION_MODEL") or cfg.vision_model
        cfg.vision_keep_alive = e.get("VISION_KEEP_ALIVE") or cfg.vision_keep_alive
        cfg.vision_keep_images = _bool(e.get("VISION_KEEP_IMAGES"), False)

        cfg.ha_url = (e.get("HA_URL") or "").strip().rstrip("/")
        cfg.ha_token = (e.get("HA_TOKEN") or "").strip()
        cfg.ha_entities = parse_ha_entities(e.get("JARVIS_HA_ENTITIES"))
        if e.get("HA_CONFIRM_DOMAINS") is not None:
            cfg.ha_confirm_domains = {d.strip().lower() for d in e["HA_CONFIRM_DOMAINS"].split(",") if d.strip()}
        cfg.ha_confirm_all = _bool(e.get("HA_CONFIRM_ALL"), False)
        cfg.ha_temp_min = _float(e.get("HA_TEMP_MIN"), cfg.ha_temp_min)
        cfg.ha_temp_max = _float(e.get("HA_TEMP_MAX"), cfg.ha_temp_max)

        cfg.github_token = (e.get("GITHUB_TOKEN") or "").strip()
        cfg.github_api_url = (e.get("GITHUB_API_URL") or cfg.github_api_url).rstrip("/")
        cfg.github_repos = parse_repos(e.get("JARVIS_GITHUB_REPOS"))
        cfg.github_user = (e.get("GITHUB_USER") or "").strip()
        cfg.changeguard_url = (e.get("CHANGEGUARD_URL") or "").strip().rstrip("/")
        cfg.changeguard_token = (e.get("CHANGEGUARD_TOKEN") or "").strip()
        cfg.dashboard_port = _int(e.get("DASHBOARD_PORT"), cfg.dashboard_port)
        cfg.dashboard_intro = _bool(e.get("DASHBOARD_INTRO"), cfg.dashboard_intro)
        return cfg
