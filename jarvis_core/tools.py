"""Computer-control tools. Every one is allowlisted and bounded; the LLM never calls them."""

from __future__ import annotations

import difflib
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote_plus, urlparse

from .config import Config

SKIP_DIRS = {
    ".git", "node_modules", ".venv", "venv", "__pycache__", ".cache", "Library",
    ".Trash", "site-packages", "dist", "build", ".next", ".idea",
}
TEXT_EXT = {
    ".txt", ".md", ".py", ".js", ".ts", ".tsx", ".jsx", ".json", ".yml", ".yaml",
    ".toml", ".ini", ".cfg", ".csv", ".html", ".css", ".java", ".c", ".cpp", ".h",
    ".go", ".rs", ".sh", ".sql", ".rst", ".log", ".env.example",
}
SENSITIVE_NAMES = re.compile(
    r"(^\.env($|\.)|^id_(rsa|dsa|ecdsa|ed25519)|\.pem$|\.key$|\.p12$|\.pfx$|^credentials|"
    r"^\.netrc$|^\.npmrc$|^\.pypirc$)",
    re.I,
)
# words like "token" are only suspicious on data-ish files (tokenizer.py is fine)
SENSITIVE_WORDS = re.compile(r"(secret|password|passwd|token|apikey|api_key)", re.I)
CODE_SUFFIXES = {".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".c", ".cpp", ".h", ".go", ".rs", ".md",
                 ".html", ".css", ".rst", ".sql"}
SENSITIVE_DIRS = {".ssh", ".aws", ".gnupg", ".kube", ".docker", ".config"}
SAFE_ARG = re.compile(r"^[\w@%+=:,./~-]+$")
BANNED_ARGS = ("--output", "-o", "-c", "-p", "--exec", "--ext-diff", "--upload-pack",
               "--exec-path", "--config", "--git-dir", "--work-tree", "--no-index")
SECRET_ENV = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL)", re.I)

MAX_READ_CHARS = 4000
MAX_FILE_BYTES = 1_000_000


class ToolError(Exception):
    """A refusal or failure whose message is safe to speak aloud."""


@dataclass
class CommandResult:
    returncode: int
    output: str


def is_within(path: Path, roots: list[Path]) -> bool:
    try:
        real = Path(os.path.realpath(path))
    except OSError:
        return False
    for root in roots:
        try:
            real.relative_to(Path(os.path.realpath(root)))
            return True
        except ValueError:
            continue
    return False


def is_sensitive(path: Path) -> bool:
    p = Path(path)
    if SENSITIVE_NAMES.search(p.name) and not p.name.endswith(".env.example"):
        return True
    if SENSITIVE_WORDS.search(p.name) and p.suffix.lower() not in CODE_SUFFIXES:
        return True
    return any(part in SENSITIVE_DIRS for part in p.parts)


def clean_env() -> dict:
    """Environment for child processes, with anything that looks like a secret removed."""
    return {k: v for k, v in os.environ.items() if not SECRET_ENV.search(k)}


class Tools:
    def __init__(self, cfg: Config, runner=subprocess.run, url_opener=webbrowser.open):
        self.cfg = cfg
        self._run = runner
        self._open_url = url_opener

    # ---------- applications ----------
    def resolve_app(self, spoken: str) -> str | None:
        name = re.sub(r"\b(the|app|application|please)\b", " ", spoken.lower())
        name = re.sub(r"\s+", " ", name).strip()
        apps = self.cfg.apps
        if name in apps:
            return apps[name]
        close = difflib.get_close_matches(name, list(apps), n=1, cutoff=0.78)
        return apps[close[0]] if close else None

    def open_app(self, spoken: str) -> str:
        app = self.resolve_app(spoken)
        if not app:
            raise ToolError(
                f"I'm not set up to open {spoken}. You can allow it by adding it to "
                "JARVIS_APPS in the dot env file."
            )
        if sys.platform != "darwin":
            raise ToolError("Opening apps is only supported on macOS right now.")
        result = self._run(["open", "-a", app], capture_output=True, text=True, timeout=15)
        if result.returncode != 0:
            raise ToolError(f"I couldn't open {app}. Is it installed?")
        return app

    # ---------- browser ----------
    def open_url(self, url: str) -> str:
        url = url.strip()
        if re.match(r"^[a-z][a-z0-9+.-]*:(?!\d+(/|$))", url, re.I) and not re.match(r"^https?://", url, re.I):
            raise ToolError("I only open http and https web addresses.")
        if not re.match(r"^https?://", url, re.I):
            url = "https://" + url
        parsed = urlparse(url)
        if not re.fullmatch(r"[\w.-]+(:\d+)?", parsed.netloc or ""):
            raise ToolError("That doesn't look like a web address I can open.")
        self._open_url(url)
        return parsed.netloc

    def web_search(self, query: str) -> str:
        query = query.strip()
        if not query:
            raise ToolError("What should I search for?")
        self._open_url(self.cfg.search_url.format(query=quote_plus(query)))
        return query

    # ---------- files ----------
    def _walk(self, max_entries: int = 60000, max_seconds: float = 6.0):
        deadline = time.monotonic() + max_seconds
        seen = 0
        for root_dir in self.cfg.allowed_dirs:
            if not root_dir.is_dir():
                continue
            for dirpath, dirnames, filenames in os.walk(root_dir):
                dirnames[:] = [
                    d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")
                    and d not in SENSITIVE_DIRS
                ]
                for fname in filenames:
                    seen += 1
                    if seen > max_entries or time.monotonic() > deadline:
                        return
                    path = Path(dirpath) / fname
                    if fname.startswith(".") or is_sensitive(path):
                        continue
                    yield path

    def find_files(self, query: str, latest: bool = False, limit: int = 5, exts: set[str] | None = None) -> list[Path]:
        from .memory import tokens

        q = tokens(query) or {w for w in re.findall(r"[a-z0-9.]+", query.lower()) if len(w) > 1}
        if not q:
            raise ToolError("What file should I look for?")
        hits = []
        for path in self._walk():
            if exts and path.suffix.lower() not in exts:
                continue
            name = re.sub(r"[_\-.]+", " ", path.name.lower())
            name_tokens = set(name.split()) | {path.name.lower()}
            matched = sum(1 for t in q if t in name_tokens or t in name)
            if matched == len(q):
                try:
                    mtime = path.stat().st_mtime
                except OSError:
                    continue
                hits.append((mtime, path))
        hits.sort(key=lambda h: -h[0])  # newest first covers "latest"
        return [p for _, p in hits[:limit]]

    def search_text(self, query: str, limit: int = 5) -> list[tuple[Path, int, str]]:
        needle = query.lower().strip()
        if not needle:
            raise ToolError("What text should I search for?")
        out = []
        for path in self._walk():
            if path.suffix.lower() not in TEXT_EXT:
                continue
            try:
                if path.stat().st_size > MAX_FILE_BYTES:
                    continue
                with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                    for lineno, line in enumerate(fh, 1):
                        if needle in line.lower():
                            out.append((path, lineno, line.strip()[:120]))
                            break
            except OSError:
                continue
            if len(out) >= limit:
                break
        return out

    def read_file(self, path: Path) -> str:
        path = Path(path)
        if not is_within(path, self.cfg.allowed_dirs):
            raise ToolError("That file is outside the folders I'm allowed to read.")
        if is_sensitive(path):
            raise ToolError("That looks like a sensitive file, so I won't read it.")
        if not path.is_file():
            raise ToolError("I can't find that file.")
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ToolError("That file is too large for me to read.")
        data = path.read_bytes()
        if b"\x00" in data[:2048]:
            raise ToolError("That doesn't look like a text file.")
        return data[: MAX_READ_CHARS * 2].decode("utf-8", errors="ignore")[:MAX_READ_CHARS]

    # ---------- workspace (create / delete) ----------
    @staticmethod
    def safe_filename(name: str) -> str:
        name = os.path.basename(name.strip().replace("\\", "/"))
        name = re.sub(r"\s+", "_", name)
        name = re.sub(r"[^\w.\-]", "", name).lstrip(".")
        if not name:
            raise ToolError("I couldn't make a valid file name from that.")
        if "." not in name:
            name += ".txt"
        return name[:100]

    def create_file(self, name: str, content: str = "") -> Path:
        fname = self.safe_filename(name)
        self.cfg.workspace_dir.mkdir(parents=True, exist_ok=True)
        path = self.cfg.workspace_dir / fname
        if path.exists():
            raise ToolError(f"{fname} already exists in my workspace, so I won't overwrite it.")
        path.write_text(content, encoding="utf-8")
        return path

    PROJECT_EXT = {".py", ".md", ".txt", ".json", ".html", ".css", ".js", ".toml", ".yml", ".yaml"}

    @staticmethod
    def safe_project_name(name: str) -> str:
        name = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40]
        if not name:
            raise ToolError("I couldn't make a project name from that.")
        return name

    def validate_project_file(self, name: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,60}", name) or ".." in name:
            raise ToolError(f"{name} isn't a safe file name.")
        if Path(name).suffix.lower() not in self.PROJECT_EXT:
            raise ToolError(f"I don't create {Path(name).suffix or 'extensionless'} files.")
        return name

    def create_project(self, project: str, files: dict[str, str]) -> Path:
        """Write a generated project into workspace/<project>/. Never overwrites, never leaves it."""
        folder = self.cfg.workspace_dir / self.safe_project_name(project)
        if folder.exists():
            raise ToolError(f"A project called {folder.name} already exists in my workspace.")
        for name in files:
            self.validate_project_file(name)
        folder.mkdir(parents=True)
        for name, content in files.items():
            target = folder / name
            if not is_within(target, [folder]):
                raise ToolError("That file would be outside the project folder.")
            target.write_text(content, encoding="utf-8")
        return folder

    def save_report(self, name: str, text: str) -> Path:
        """Write a report into workspace/reports/. Never overwrites (adds a timestamp)."""
        folder = self.cfg.workspace_dir / "reports"
        folder.mkdir(parents=True, exist_ok=True)
        base = re.sub(r"[^\w.-]", "_", name)[:60] or "report"
        path = folder / f"{base}_{time.strftime('%Y%m%d-%H%M%S')}.md"
        n = 1
        while path.exists():
            n += 1
            path = folder / f"{base}_{time.strftime('%Y%m%d-%H%M%S')}_{n}.md"
        path.write_text(text, encoding="utf-8")
        return path

    def find_workspace_file(self, name: str) -> Path | None:
        ws = self.cfg.workspace_dir
        if not ws.is_dir():
            return None
        try:
            fname = self.safe_filename(name)
        except ToolError:
            return None
        direct = ws / fname
        if direct.is_file():
            return direct
        stem = re.sub(r"[^a-z0-9]", "", name.lower())
        for p in ws.iterdir():
            if p.is_file() and stem and re.sub(r"[^a-z0-9]", "", p.stem.lower()) == re.sub(
                r"[^a-z0-9]", "", Path(fname).stem.lower()
            ):
                return p
        return None

    def delete_file(self, path: Path) -> Path:
        """Move a workspace file to JARVIS's trash folder (never a permanent delete)."""
        if not is_within(path, [self.cfg.workspace_dir]):
            raise ToolError("I can only delete files inside my workspace folder.")
        self.cfg.trash_dir.mkdir(parents=True, exist_ok=True)
        dest = self.cfg.trash_dir / f"{time.strftime('%Y%m%d-%H%M%S')}_{Path(path).name}"
        shutil.move(str(path), str(dest))
        return dest

    # ---------- terminal ----------
    def validate_command(self, command: str) -> list[str]:
        if re.search(r"[;&|<>`$\\\n]", command):
            raise ToolError("I can't run commands that chain or redirect things.")
        try:
            argv = shlex.split(command)
        except ValueError:
            raise ToolError("I couldn't understand that command.")
        if not argv:
            raise ToolError("What command should I run?")
        for allowed in self.cfg.allowed_commands:
            prefix = shlex.split(allowed)
            if argv[: len(prefix)] == prefix:
                for arg in argv[len(prefix):]:
                    if not SAFE_ARG.match(arg) or arg.split("=")[0] in BANNED_ARGS:
                        raise ToolError(f"The argument {arg} isn't allowed.")
                    value = arg.split("=", 1)[-1] if arg.startswith("-") else arg
                    if value.startswith("~") or (value and not value.startswith("-") and not is_within(
                            self.cfg.project_dir / value, [*self.cfg.allowed_dirs, self.cfg.project_dir])):
                        raise ToolError(f"{value} is outside the folders I'm allowed to use.")
                return argv
        raise ToolError(f"{argv[0]} isn't on my list of allowed commands.")

    def default_test_command(self) -> str:
        if self.cfg.test_command:
            return self.cfg.test_command
        if (self.cfg.project_dir / "package.json").exists():
            return "npm test"
        return "python3 -m pytest -q"

    def run_command(self, command: str) -> CommandResult:
        argv = self.validate_command(command)
        if argv[0] in ("python", "python3"):
            argv[0] = sys.executable  # same interpreter and packages JARVIS runs in
        try:
            proc = self._run(
                argv,
                cwd=str(self.cfg.project_dir),
                capture_output=True,
                text=True,
                timeout=self.cfg.command_timeout_s,
                env=clean_env(),
                stdin=subprocess.DEVNULL,
            )
        except FileNotFoundError:
            raise ToolError(f"{Path(argv[0]).name} isn't installed on this machine.")
        except subprocess.TimeoutExpired:
            raise ToolError("That command took too long, so I stopped it.")
        output = ((proc.stdout or "") + (proc.stderr or "")).strip()
        return CommandResult(proc.returncode, output[-3000:])
