import http.server
import json
import threading

import pytest

from conftest import make_router
from jarvis_core.config import Config, parse_repos
from jarvis_core.github import ChangeGuardClient, GHError, GitHub, analyze_pr, age

TOKEN = "ghp_" + "A1b2C3d4E5" * 4
CG_TOKEN = "cg-test-token-SECRET-999"
AWS = "AKIA" + "ABCDEFGHIJKLMNOP"
SHA = "a" * 40


def pr_obj(n=7, title="Add login", user="manoj"):
    return {"number": n, "title": title, "body": "Adds login.", "user": {"login": user},
            "html_url": f"https://github.com/acme/changeguard/pull/{n}", "head": {"sha": SHA},
            "created_at": "2020-01-01T00:00:00Z", "additions": 40, "deletions": 5}


class FakeAPI(http.server.BaseHTTPRequestHandler):
    prs: list = []
    files: list = []
    checks: list = []
    status: dict = {}
    seen: list = []
    cg_mode = "ok"
    cg_calls: list = []

    def log_message(self, *a): pass

    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        FakeAPI.seen.append((self.path, self.headers.get("Authorization")))
        if self.headers.get("Authorization") != f"Bearer {TOKEN}":
            return self._send(401, {"message": "Bad credentials"})
        p = self.path
        if p.startswith("/repos/acme/changeguard/pulls?"):
            return self._send(200, FakeAPI.prs)
        if p.startswith("/repos/acme/changeguard/pulls/") and "/files" in p:
            return self._send(200, FakeAPI.files)
        if p.startswith("/repos/acme/changeguard/pulls/"):
            n = int(p.split("/")[5].split("?")[0])
            hit = [x for x in FakeAPI.prs if x["number"] == n]
            return self._send(200, hit[0]) if hit else self._send(404, {"message": "Not Found"})
        if p.endswith("/check-runs"):
            return self._send(200, {"check_runs": FakeAPI.checks})
        if p.endswith("/status"):
            return self._send(200, FakeAPI.status)
        if p.startswith("/repos/acme/changeguard/commits?"):
            return self._send(200, [{"commit": {"message": "Fix bug\n\nlong body"}}, {"commit": {"message": "Add docs"}}])
        return self._send(404, {"message": "Not Found"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        FakeAPI.cg_calls.append(body)
        if self.headers.get("Authorization") != f"Bearer {CG_TOKEN}":
            return self._send(401, {})
        if FakeAPI.cg_mode == "error":
            return self._send(500, {})
        if FakeAPI.cg_mode == "junk":
            return self._send(200, ["not", "a", "dict"])
        return self._send(200, {"risk": "HIGH", "summary": "Touches the auth flow.",
                                "findings": [{"title": "Weak check", "severity": "high", "file": "auth.py"}, "junk"]})


@pytest.fixture
def api():
    FakeAPI.prs = [pr_obj(7), pr_obj(3, "Old thing", "someone")]
    FakeAPI.files = [{"filename": "docs/readme.md", "additions": 3, "deletions": 0, "patch": "+hello"}]
    FakeAPI.checks = [{"status": "completed", "conclusion": "success"}]
    FakeAPI.status = {}
    FakeAPI.seen = []
    FakeAPI.cg_mode = "ok"
    FakeAPI.cg_calls = []
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeAPI)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def make_cfg(cfg, api, **extra):
    env = {"JARVIS_DATA_DIR": str(cfg.data_dir), "JARVIS_ALLOWED_DIRS": str(cfg.allowed_dirs[0]),
           "JARVIS_WORKSPACE": str(cfg.workspace_dir), "JARVIS_PROJECT_DIR": str(cfg.project_dir),
           "GITHUB_API_URL": api, "GITHUB_TOKEN": TOKEN, "JARVIS_GITHUB_REPOS": "changeguard=acme/changeguard"}
    env.update(extra)
    return Config.from_env(env)


def run_then(reply):
    out = [reply]
    while out[-1].then:
        out.append(out[-1].then())
    return out


def say(router, text):
    return router.handle(text)


# ------------------------------------------------------------------ pure analysis
def test_small_docs_change_is_low_risk():
    a = analyze_pr(pr_obj(), [{"filename": "README.md", "additions": 3}], "passing")
    assert a["risk"] == "low" and not a["flags"]


def test_secret_detected_but_never_printed():
    files = [{"filename": "cfg.py", "patch": f"+KEY = '{AWS}'\n+x = 1"}]
    a = analyze_pr(pr_obj(), files, "passing")
    assert a["secret_suspected"] and a["risk"] in ("medium", "high")
    assert AWS not in json.dumps(a)


def test_removed_lines_are_not_secrets():
    a = analyze_pr(pr_obj(), [{"filename": "cfg.py", "patch": f"-KEY = '{AWS}'"}], "passing")
    assert not a["secret_suspected"]


def test_failing_ci_large_change_no_tests_is_high():
    pr = dict(pr_obj(), additions=900, deletions=10)
    a = analyze_pr(pr, [{"filename": "app/auth.py"}], "failing")
    assert a["risk"] == "high" and "CI is failing" in a["flags"]
    assert any("no tests" in f for f in a["flags"])


def test_tests_changed_clears_missing_test_flag():
    a = analyze_pr(pr_obj(), [{"filename": "app.py"}, {"filename": "tests/test_app.py"}], "passing")
    assert a["tests_changed"] and not any("no tests" in f for f in a["flags"])


def test_age():
    assert age("2020-01-01T00:00:00Z").endswith("days old")
    assert age("garbage") == "unknown age"


def test_parse_repos_and_token_not_in_repr(cfg, api):
    assert parse_repos("a=x/y; z/w;bad") == {"a": "x/y", "w": "z/w"}
    c = make_cfg(cfg, api, CHANGEGUARD_URL=api, CHANGEGUARD_TOKEN=CG_TOKEN)
    assert TOKEN not in repr(c) and CG_TOKEN not in repr(c)


# ------------------------------------------------------------------ client
def test_client_reads_and_sends_token(cfg, api):
    gh = GitHub(make_cfg(cfg, api))
    assert gh.pull("acme/changeguard", 7)["title"] == "Add login"
    assert gh.ci_state("acme/changeguard", SHA) == "passing"
    assert all(auth == f"Bearer {TOKEN}" for _, auth in FakeAPI.seen)


def test_client_errors_are_safe(cfg, api):
    bad = GitHub(make_cfg(cfg, api, GITHUB_TOKEN="wrong-token"))
    with pytest.raises(GHError) as e:
        bad.pulls("acme/changeguard")
    assert "wrong-token" not in str(e.value) and "token" in str(e.value)
    with pytest.raises(GHError, match="couldn't find"):
        GitHub(make_cfg(cfg, api)).pull("acme/changeguard", 999)
    with pytest.raises(GHError, match="valid repository"):
        GitHub(make_cfg(cfg, api)).pulls("../../etc/passwd")
    with pytest.raises(GHError, match="can't reach"):
        GitHub(make_cfg(cfg, "http://127.0.0.1:1")).pulls("acme/changeguard")


def test_ci_states(cfg, api):
    gh = GitHub(make_cfg(cfg, api))
    FakeAPI.checks = [{"status": "completed", "conclusion": "success"}, {"status": "in_progress"}]
    assert gh.ci_state("acme/changeguard", SHA) == "pending"
    FakeAPI.checks = [{"status": "completed", "conclusion": "failure"}]
    assert gh.ci_state("acme/changeguard", SHA) == "failing"
    FakeAPI.checks = []
    assert gh.ci_state("acme/changeguard", SHA) == "none"
    assert gh.ci_state("acme/changeguard", "not-a-sha") == "none"


# ------------------------------------------------------------------ commands
def test_not_configured_gives_hint(cfg):
    router, *_ = make_router(cfg)
    assert "isn't set up" in say(router, "analyze my latest pull request").text
    assert "isn't set up" in say(router, "list my open pull requests").text


def test_analyze_latest_prefers_my_pr(cfg, api):
    c = make_cfg(cfg, api, GITHUB_USER="manoj")
    router, *_ = make_router(c, ["Adds a login page."])
    r = say(router, "analyze my latest pull request")
    assert "Analysing the latest" in r.text
    final = run_then(r)[1]
    assert "Pull request 7" in final.text and "Low risk" in final.text and "CI is passing" in final.text
    assert TOKEN not in final.text


def test_analyze_specific_number_in_repo(cfg, api):
    router, *_ = make_router(make_cfg(cfg, api))
    final = run_then(say(router, "review pull request 3 in changeguard"))[1]
    assert "Pull request 3" in final.text and "Old thing" in final.text


def test_unapproved_repo_refused(cfg, api):
    router, *_ = make_router(make_cfg(cfg, api))
    r = say(router, "analyze my latest pull request in secret-repo")
    assert "isn't one of my approved" in r.text and not r.then
    assert FakeAPI.seen == []


def test_risky_pr_spoken_without_secret(cfg, api):
    FakeAPI.files = [{"filename": "app/auth.py", "additions": 5, "patch": f"+KEY = '{AWS}'"}]
    FakeAPI.checks = [{"status": "completed", "conclusion": "failure"}]
    router, _, audit, _ = make_router(make_cfg(cfg, api))
    final = run_then(say(router, "analyze my latest pull request"))[1]
    assert "High risk" in final.text and "CI is failing" in final.text and "possible secret" in final.text
    assert AWS not in final.text and AWS not in final.llm_data
    assert AWS not in cfg.audit_path.read_text() and TOKEN not in cfg.audit_path.read_text()


def test_save_report_requires_confirmation(cfg, api):
    router, _, audit, _ = make_router(make_cfg(cfg, api))
    reports = router.cfg.workspace_dir / "reports"
    r = run_then(say(router, "analyze my latest pull request"))
    ask = r[-1]
    assert "save the full report" in ask.text and not reports.exists()
    assert router.pending is not None
    done = say(router, "no")
    assert not reports.exists()
    router.pending = None
    r = run_then(say(router, "analyze my latest pull request"))
    done = say(router, "yes")
    saved = list(reports.glob("*.md"))
    assert len(saved) == 1 and "Pull request #7" in saved[0].read_text()
    assert TOKEN not in saved[0].read_text()


def test_changeguard_enriches_and_raises_risk(cfg, api):
    c = make_cfg(cfg, api, CHANGEGUARD_URL=api, CHANGEGUARD_TOKEN=CG_TOKEN)
    router, *_ = make_router(c)
    final = run_then(say(router, "analyze my latest pull request"))[1]
    assert "High risk" in final.text and "ChangeGuard says: Touches the auth flow." in final.text
    assert FakeAPI.cg_calls[0]["repo"] == "acme/changeguard" and FakeAPI.cg_calls[0]["pull_request"] == 7
    assert CG_TOKEN not in final.text


@pytest.mark.parametrize("mode", ["error", "junk"])
def test_changeguard_failure_falls_back(cfg, api, mode):
    FakeAPI.cg_mode = mode
    c = make_cfg(cfg, api, CHANGEGUARD_URL=api, CHANGEGUARD_TOKEN=CG_TOKEN)
    router, *_ = make_router(c)
    final = run_then(say(router, "analyze my latest pull request"))[1]
    assert "Low risk" in final.text and "ChangeGuard wasn't reachable" in final.text


def test_changeguard_down(cfg, api):
    c = make_cfg(cfg, api, CHANGEGUARD_URL="http://127.0.0.1:1")
    router, *_ = make_router(c)
    final = run_then(say(router, "analyze my latest pull request"))[1]
    assert "built-in checks only" in final.text


def test_list_open_prs(cfg, api):
    router, *_ = make_router(make_cfg(cfg, api))
    text = say(router, "list my open pull requests").text
    assert "2 open pull requests" in text and "#7 Add login" in text


def test_project_status(cfg, api):
    router, *_ = make_router(make_cfg(cfg, api))
    text = say(router, "project status").text
    assert "2 open pull requests" in text and "Fix bug" in text and "passing CI" in text
    assert "how is changeguard going" and "open pull request" in say(router, "how is changeguard going").text


def test_bad_token_is_spoken_safely(cfg, api):
    router, *_ = make_router(make_cfg(cfg, api, GITHUB_TOKEN="nope-token-123"))
    text = say(router, "list my open pull requests").text
    assert "rejected my token" in text and "nope-token-123" not in text


def test_github_client_is_read_only():
    import inspect
    from jarvis_core import github
    src = inspect.getsource(github.GitHub)
    assert 'method="GET"' in src and "POST" not in src and "PUT" not in src and "DELETE" not in src
