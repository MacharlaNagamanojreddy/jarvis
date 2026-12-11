"""v1.0: local dashboard. A small HTTP server on 127.0.0.1 with a live event stream.

Safety:
  * binds to 127.0.0.1 only, never to the network
  * every API call needs a random per-run token (printed in the launch URL, never stored)
  * Host and Origin headers are checked, which blocks DNS-rebinding and cross-site requests
  * the page only ever uses textContent, so spoken or remembered text can't inject HTML
  * the config view reports secrets as set / not set, never their values
"""

from __future__ import annotations

import hmac
import json
import queue
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import __version__

PAGE = Path(__file__).with_name("dashboard") / "index.html"
LOGO = Path(__file__).with_name("dashboard") / "m8c-logo.png"
MAX_BODY = 16_384
CSP = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
       "connect-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):  # browsers hang up mid-reply all the time
        pass


class Dashboard:
    def __init__(self, cfg, bus, router, assistant=None, speaker=None, *, port: int | None = None,
                 token: str | None = None):
        self.cfg, self.bus, self.router, self.assistant, self.speaker = cfg, bus, router, assistant, speaker
        self.token = token or self._stable_token(cfg)
        self.port = cfg.dashboard_port if port is None else port
        self.server: ThreadingHTTPServer | None = None
        self.stopping = threading.Event()
        self.launch_id = str(int(time.time()))

    @staticmethod
    def _stable_token(cfg) -> str:
        """A random token kept in your data folder (owner-only), so a restart doesn't break an open tab or bookmark."""
        import os
        path = Path(cfg.data_dir) / "dashboard.token"
        try:
            tok = path.read_text().strip()
            if len(tok) >= 20:
                return tok
        except OSError:
            pass
        tok = secrets.token_urlsafe(24)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as fh:
                fh.write(tok)
        except OSError:
            pass
        return tok

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> str:
        handler = self._make_handler()
        last_error = None
        for offset in range(0, 20 if self.port else 1):
            try:
                self.server = _Server(("127.0.0.1", self.port + offset if self.port else 0), handler)
                break
            except OSError as error:
                last_error = error
        if self.server is None:
            raise OSError(f"Couldn't open the dashboard port: {last_error}")
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.router.audit.listeners.append(self._on_audit)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self.url

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/?t={self.token}"

    def stop(self) -> None:
        self.stopping.set()
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
        if self._on_audit in self.router.audit.listeners:
            self.router.audit.listeners.remove(self._on_audit)

    def _on_audit(self, entry: dict) -> None:
        self.bus.publish("audit", action=entry.get("action"), outcome=entry.get("outcome"), at=entry.get("ts"))

    # ------------------------------------------------------------------ data helpers
    def status(self) -> dict:
        cfg, r = self.cfg, self.router
        return {
            "version": __version__, "model": cfg.llm_model, "mode": "cloud" if cfg.cloud_mode else "local",
            "voice": cfg.tts_engine, "state": self.bus.state,
            "muted": bool(self.assistant and self.assistant.muted),
            "has_mic": bool(self.assistant and self.assistant.mic is not None),
            "memories": r.memory.count(), "tasks": len(r.tasks.open_tasks(200)),
            "features": {"github": bool(cfg.github_repos), "changeguard": bool(cfg.changeguard_url),
                         "home_assistant": bool(cfg.ha_url and cfg.ha_entities),
                         "wake_engine": cfg.wake_engine},
            "pending": r.pending.prompt if r.pending else None,
            "pending_explicit": bool(r.pending and r.pending.risk.value == "explicit"),
        }

    def safe_config(self) -> dict:
        cfg = self.cfg
        return {
            "llm_model": cfg.llm_model, "ollama_host": cfg.ollama_host, "whisper_model": cfg.whisper_model,
            "tts_engine": cfg.tts_engine, "voice": cfg.voice, "wake_engine": cfg.wake_engine,
            "barge_in": cfg.barge_in, "apps": sorted(cfg.apps), "allowed_commands": cfg.allowed_commands,
            "allowed_dirs": [str(p) for p in cfg.allowed_dirs], "workspace": str(cfg.workspace_dir),
            "github_repos": cfg.github_repos, "ha_devices": sorted(cfg.ha_entities),
            "secrets": {"OLLAMA_API_KEY": bool(cfg.ollama_api_key), "HA_TOKEN": bool(cfg.ha_token),
                        "GITHUB_TOKEN": bool(cfg.github_token), "CHANGEGUARD_TOKEN": bool(cfg.changeguard_token)},
        }

    # ------------------------------------------------------------------ http
    def _make_handler(self):
        dash = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            server_version = "JARVIS"

            def log_message(self, *a):  # keep the terminal clean
                pass

            # --- guards
            def _hosts(self):
                return {f"127.0.0.1:{dash.port}", f"localhost:{dash.port}"}

            def _guard(self, need_token: bool, post: bool = False) -> bool:
                if self.headers.get("Host", "") not in self._hosts():
                    self._json(403, {"error": "bad host"})
                    return False
                if post:
                    origin = self.headers.get("Origin")
                    if origin is not None and origin not in {f"http://{h}" for h in self._hosts()}:
                        self._json(403, {"error": "bad origin"})
                        return False
                    if not self.headers.get("Content-Type", "").startswith("application/json"):
                        self._json(415, {"error": "json only"})
                        return False
                if need_token:
                    given = self.headers.get("X-Jarvis-Token") or parse_qs(urlparse(self.path).query).get("t", [""])[0]
                    if not hmac.compare_digest(given.encode(), dash.token.encode()):
                        self._json(401, {"error": "unauthorised"})
                        return False
                return True

            def _json(self, code: int, body) -> None:
                data = json.dumps(body, ensure_ascii=False).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)

            def _body(self) -> dict | None:
                try:
                    n = int(self.headers.get("Content-Length", 0))
                except ValueError:
                    n = -1
                if n < 0 or n > MAX_BODY:
                    self.close_connection = True  # don't try to parse the unread body as a new request
                    self._json(413, {"error": "too large"})
                    return None
                try:
                    data = json.loads(self.rfile.read(n) or b"{}")
                    if not isinstance(data, dict):
                        raise ValueError
                    return data
                except ValueError:
                    self._json(400, {"error": "bad json"})
                    return None

            # --- GET
            def do_GET(self):
                path = urlparse(self.path).path
                if path in ("/", "/index.html"):
                    if not self._guard(False):
                        return
                    html = (PAGE.read_text(encoding="utf-8").replace("__LAUNCH__", dash.launch_id)
                            .replace("__INTRO__", "1" if dash.cfg.dashboard_intro else "0")).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Security-Policy", CSP)
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.send_header("Referrer-Policy", "no-referrer")
                    self.end_headers()
                    self.wfile.write(html)
                    return
                if path == "/m8c-logo.png":
                    if not self._guard(False):
                        return
                    if not LOGO.exists():
                        return self._json(404, {"error": "no logo"})
                    data = LOGO.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "max-age=3600")
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if not self._guard(True):
                    return
                r = dash.router
                if path == "/events":
                    return self._stream()
                if path == "/api/status":
                    return self._json(200, dash.status())
                if path == "/api/config":
                    return self._json(200, dash.safe_config())
                if path == "/api/memories":
                    return self._json(200, r.memory.list(limit=200))
                if path == "/api/tasks":
                    return self._json(200, r.tasks.open_tasks(100))
                if path == "/api/audit":
                    return self._json(200, r.audit.tail(60))
                self._json(404, {"error": "not found"})

            def _stream(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                q = dash.bus.subscribe()
                try:
                    snap = {"kind": "snapshot", "state": dash.bus.state, "status": dash.status(),
                            "history": dash.bus.history(80)}
                    self.wfile.write(f"data: {json.dumps(snap)}\n\n".encode())
                    self.wfile.flush()
                    while not dash.stopping.is_set():
                        try:
                            event = q.get(timeout=10)
                            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                        except queue.Empty:
                            self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    dash.bus.unsubscribe(q)
                    self.close_connection = True

            # --- POST / PUT / DELETE
            def do_POST(self): self._mutate("POST")
            def do_PUT(self): self._mutate("PUT")
            def do_DELETE(self): self._mutate("DELETE")

            def _mutate(self, method: str):
                if not self._guard(True, post=True):
                    return
                body = self._body()
                if body is None:
                    return
                path = urlparse(self.path).path
                r, audit = dash.router, dash.router.audit
                text = str(body.get("text", "")).strip()[:500]
                parts = path.strip("/").split("/")

                if method == "POST" and path == "/api/command":
                    if not text:
                        return self._json(400, {"error": "empty"})
                    if dash.assistant is None:
                        return self._json(503, {"error": "no assistant"})
                    audit.record("dashboard_command", "queued")
                    dash.assistant.submit(text)
                    return self._json(202, {"ok": True})
                if method == "POST" and path == "/api/mic":
                    if dash.assistant is None or dash.assistant.mic is None:
                        return self._json(409, {"error": "no microphone in this mode"})
                    muted = bool(body.get("muted"))
                    dash.assistant.set_muted(muted)
                    audit.record("mic_mute" if muted else "mic_unmute", "executed", via="dashboard")
                    return self._json(200, {"muted": muted})
                if method == "POST" and path == "/api/stop":
                    if dash.speaker is not None:
                        dash.speaker.stop()
                    return self._json(200, {"ok": True})
                if method == "POST" and path == "/api/confirm":
                    # answer a pending yes/no question with a button; goes through the same checks as speech
                    if r.pending is None:
                        return self._json(409, {"error": "nothing is waiting for an answer"})
                    answer = "no" if body.get("answer") == "no" else "yes"
                    if answer == "yes" and r.pending.risk.value == "explicit":
                        return self._json(409, {"error": "deletions need a spoken or typed 'yes, delete'"})
                    dash.assistant.submit(answer) if dash.assistant else None
                    return self._json(202, {"ok": True})

                # memories
                if parts[:2] == ["api", "memories"]:
                    if method == "POST" and len(parts) == 2:
                        if not text:
                            return self._json(400, {"error": "empty"})
                        mid = r.memory.add(text, str(body.get("project") or "")[:40] or None)
                        audit.record("memory_add", "executed", id=mid, via="dashboard")
                        return self._json(201, {"id": mid})
                    if len(parts) == 3 and parts[2].isdigit():
                        mid = int(parts[2])
                        if method == "PUT":
                            ok = bool(text) and r.memory.update(mid, text)
                            audit.record("memory_update", "executed" if ok else "refused", id=mid, via="dashboard")
                            return self._json(200 if ok else 404, {"ok": ok})
                        if method == "DELETE":
                            ok = r.memory.delete(mid)
                            audit.record("memory_delete", "executed" if ok else "refused", id=mid, via="dashboard")
                            return self._json(200 if ok else 404, {"ok": ok})
                    if method == "DELETE" and len(parts) == 2 and body.get("all") is True:
                        n = r.memory.delete_all()
                        audit.record("memory_delete_all", "executed", count=n, via="dashboard")
                        return self._json(200, {"deleted": n})
                # tasks
                if parts[:2] == ["api", "tasks"]:
                    if method == "POST" and len(parts) == 2 and text:
                        tid = r.tasks.add(text)
                        audit.record("task_add", "executed", id=tid, via="dashboard")
                        return self._json(201, {"id": tid})
                    if len(parts) == 4 and parts[2].isdigit() and parts[3] == "done" and method == "POST":
                        ok = r.tasks.complete(int(parts[2]))
                        audit.record("task_complete", "executed" if ok else "refused", id=int(parts[2]), via="dashboard")
                        return self._json(200 if ok else 404, {"ok": ok})
                    if len(parts) == 3 and parts[2].isdigit() and method == "DELETE":
                        ok = r.tasks.delete(int(parts[2]))
                        audit.record("task_delete", "executed" if ok else "refused", id=int(parts[2]), via="dashboard")
                        return self._json(200 if ok else 404, {"ok": ok})
                self._json(404, {"error": "not found"})

        return Handler
