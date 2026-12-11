"""v0.8: read-only GitHub access and pull-request analysis, with optional ChangeGuard enrichment."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from datetime import datetime, timezone

from .config import REPO_RE, Config
from .tools import ToolError


class GHError(ToolError):
    """Failure with a message safe to speak (never contains a token)."""


class GitHub:
    """Minimal read-only client. It can list and read, never comment, merge or push."""

    def __init__(self, cfg: Config, opener=None):
        self.cfg = cfg
        self._open = opener or urllib.request.urlopen

    def _get(self, path: str):
        headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
                   "User-Agent": "jarvis-assistant"}
        if self.cfg.github_token:
            headers["Authorization"] = f"Bearer {self.cfg.github_token}"
        req = urllib.request.Request(self.cfg.github_api_url + path, headers=headers, method="GET")
        try:
            with self._open(req, timeout=15) as resp:
                return json.loads(resp.read().decode() or "null")
        except urllib.error.HTTPError as e:
            if e.code == 401:
                raise GHError("GitHub rejected my token. Create a new one and update GITHUB_TOKEN.") from None
            if e.code == 403:
                raise GHError("GitHub refused the request. I may be rate limited, or the token lacks access.") from None
            if e.code == 404:
                raise GHError("GitHub couldn't find that. Check the repository name and token access.") from None
            raise GHError(f"GitHub returned an error, code {e.code}.") from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise GHError("I can't reach GitHub right now.") from None
        except ValueError:
            raise GHError("GitHub sent a reply I couldn't understand.") from None

    @staticmethod
    def _repo(repo: str) -> str:
        if not REPO_RE.match(repo):
            raise GHError("That isn't a valid repository name.")
        return repo

    def pulls(self, repo: str, state: str = "open", n: int = 10) -> list[dict]:
        return self._get(f"/repos/{self._repo(repo)}/pulls?state={state}&sort=created&direction=desc&per_page={n}") or []

    def pull(self, repo: str, number: int) -> dict:
        return self._get(f"/repos/{self._repo(repo)}/pulls/{int(number)}")

    def files(self, repo: str, number: int) -> list[dict]:
        return self._get(f"/repos/{self._repo(repo)}/pulls/{int(number)}/files?per_page=100") or []

    def commits(self, repo: str, n: int = 5) -> list[dict]:
        return self._get(f"/repos/{self._repo(repo)}/commits?per_page={n}") or []

    def ci_state(self, repo: str, sha: str) -> str:
        """'passing', 'failing', 'pending' or 'none' from check runs and commit statuses."""
        if not re.fullmatch(r"[0-9a-f]{7,40}", sha or ""):
            return "none"
        states: list[str] = []
        try:
            runs = (self._get(f"/repos/{self._repo(repo)}/commits/{sha}/check-runs") or {}).get("check_runs", [])
            for r in runs:
                if r.get("status") != "completed":
                    states.append("pending")
                elif r.get("conclusion") in ("success", "neutral", "skipped"):
                    states.append("passing")
                else:
                    states.append("failing")
            status = self._get(f"/repos/{self._repo(repo)}/commits/{sha}/status") or {}
            if status.get("statuses"):
                states.append({"success": "passing", "pending": "pending"}.get(status.get("state"), "failing"))
        except GHError:
            return "none"
        if "failing" in states:
            return "failing"
        if "pending" in states:
            return "pending"
        return "passing" if states else "none"


# --------------------------------------------------------------------------- analysis
SECRET_PATTERNS = [
    (re.compile(r"AKIA[0-9A-Z]{16}"), "an AWS access key"),
    (re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"), "a private key"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"), "a GitHub token"),
    (re.compile(r"(?i)\b(?:password|passwd|secret|api[_-]?key|token)\b\s*[:=]\s*['\"][^'\"\s]{8,}['\"]"), "a hard-coded credential"),
]
SENSITIVE_PATHS = [
    (re.compile(r"(^|/)\.env"), "environment files"),
    (re.compile(r"\.github/workflows/|(^|/)Dockerfile|docker-compose|\.gitlab-ci"), "CI or deployment config"),
    (re.compile(r"(^|/)migrations?/|\.sql$"), "database migrations"),
    (re.compile(r"(^|/)(package(-lock)?\.json|requirements[\w-]*\.txt|pyproject\.toml|poetry\.lock|Pipfile|go\.mod|Cargo\.toml|yarn\.lock)$"), "dependencies"),
    (re.compile(r"(?i)auth|security|permission|payment|billing|crypto|secret"), "security-sensitive code"),
]
CODE_EXT = (".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".go", ".rs", ".rb", ".php", ".cs", ".kt", ".swift", ".c", ".cpp")
TEST_RE = re.compile(r"(^|/)(tests?|__tests__|spec)/|(^|/)test_[^/]*$|[._-](test|spec)\.\w+$", re.I)
LEVELS = ["low", "medium", "high"]


def analyze_pr(pr: dict, files: list[dict], ci: str) -> dict:
    """Deterministic risk checks. Never prints or stores any secret it finds."""
    adds, dels = pr.get("additions", 0), pr.get("deletions", 0)
    adds = adds or sum(f.get("additions", 0) for f in files)
    dels = dels or sum(f.get("deletions", 0) for f in files)
    names = [f.get("filename", "") for f in files]
    score, flags = 0, []
    lines = adds + dels
    if lines > 800:
        score += 2; flags.append(f"very large change, {lines} lines")
    elif lines > 300:
        score += 1; flags.append(f"large change, {lines} lines")
    if len(files) > 25:
        score += 1; flags.append(f"touches {len(files)} files")
    touched = []
    for label_re, label in SENSITIVE_PATHS:
        if any(label_re.search(n) for n in names) and label not in touched:
            touched.append(label)
    if touched:
        score += min(len(touched), 2)
        flags.append("changes " + ", ".join(touched))
    code = [n for n in names if n.endswith(CODE_EXT) and not TEST_RE.search(n)]
    tests = [n for n in names if TEST_RE.search(n)]
    if code and not tests:
        score += 1; flags.append("source changed but no tests changed")
    leaks = []
    for f in files:
        patch = "\n".join(l[1:] for l in (f.get("patch") or "").splitlines() if l.startswith("+"))
        for rx, label in SECRET_PATTERNS:
            if rx.search(patch):
                leaks.append(f"{label} in {f.get('filename', 'a file')}")
                break
    if leaks:
        score += 3
        flags.append("possible secret: " + "; ".join(leaks[:3]))
    if ci == "failing":
        score += 2; flags.append("CI is failing")
    elif ci == "pending":
        flags.append("CI is still running")
    risk = "high" if score >= 4 else "medium" if score >= 2 else "low"
    return {"risk": risk, "score": score, "flags": flags, "additions": adds, "deletions": dels,
            "files": len(files), "tests_changed": bool(tests), "ci": ci, "secret_suspected": bool(leaks)}


def merge_risk(a: str, b: str | None) -> str:
    return LEVELS[max(LEVELS.index(a), LEVELS.index(b) if b in LEVELS else 0)]


class ChangeGuardClient:
    """Interface to the ChangeGuard API.

    Contract (adjust `analyze` if your API differs):
      POST {CHANGEGUARD_URL}/analyze   Authorization: Bearer <CHANGEGUARD_TOKEN>
      body:  {"repo": "owner/name", "pull_request": 42, "url": "https://github.com/owner/name/pull/42"}
      reply: {"risk": "low|medium|high", "summary": "...", "findings": [{"title": "...", "severity": "...", "file": "..."}]}
    """

    def __init__(self, cfg: Config, opener=None):
        self.cfg = cfg
        self._open = opener or urllib.request.urlopen

    @property
    def configured(self) -> bool:
        return bool(self.cfg.changeguard_url)

    def analyze(self, repo: str, number: int, url: str) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.cfg.changeguard_token:
            headers["Authorization"] = f"Bearer {self.cfg.changeguard_token}"
        req = urllib.request.Request(
            self.cfg.changeguard_url + "/analyze", method="POST", headers=headers,
            data=json.dumps({"repo": repo, "pull_request": number, "url": url}).encode())
        try:
            with self._open(req, timeout=30) as resp:
                data = json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            raise GHError(f"ChangeGuard returned an error, code {e.code}.") from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise GHError("I can't reach ChangeGuard.") from None
        except ValueError:
            raise GHError("ChangeGuard sent a reply I couldn't understand.") from None
        if not isinstance(data, dict):
            raise GHError("ChangeGuard sent a reply I couldn't understand.")
        risk = str(data.get("risk", "")).lower()
        return {"risk": risk if risk in LEVELS else None,
                "summary": str(data.get("summary") or "")[:500],
                "findings": [f for f in (data.get("findings") or []) if isinstance(f, dict)][:10]}


def age(iso: str) -> str:
    try:
        then = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        days = (datetime.now(timezone.utc) - then).days
    except (ValueError, AttributeError):
        return "unknown age"
    return "today" if days <= 0 else f"{days} day{'s' if days != 1 else ''} old"


def build_report(repo: str, pr: dict, a: dict, cg: dict | None) -> str:
    out = [f"# Pull request #{pr['number']}: {pr.get('title', '')}", "",
           f"- Repository: {repo}", f"- Author: {(pr.get('user') or {}).get('login', 'unknown')}",
           f"- Link: {pr.get('html_url', '')}", f"- Risk: **{a['risk']}**",
           f"- Size: {a['files']} files, +{a['additions']} / -{a['deletions']} lines",
           f"- Tests changed: {'yes' if a['tests_changed'] else 'no'}", f"- CI: {a['ci']}", ""]
    if a["flags"]:
        out += ["## Checks", *[f"- {f}" for f in a["flags"]], ""]
    if cg:
        out += ["## ChangeGuard", cg.get("summary") or "(no summary)", ""]
        out += [f"- [{f.get('severity', '?')}] {f.get('title', '')} {f.get('file', '')}".rstrip() for f in cg.get("findings", [])]
    return "\n".join(out) + "\n"
