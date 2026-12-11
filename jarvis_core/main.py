"""Command-line entry point."""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv


def build(args):
    from .audit import AuditLog
    from .commands import CommandRouter
    from .config import Config
    from .llm import Brain
    from .memory import Memory
    from .tools import Tools
    from .voice import Speaker

    cfg = Config.from_env()
    if args.text:
        cfg.tts_engine = "none"
    memory = Memory(cfg.db_path)
    audit = AuditLog(cfg.audit_path)
    brain = Brain(cfg, memory)
    brain.check()
    router = CommandRouter(cfg, memory, Tools(cfg), audit, brain=brain)
    return cfg, router, brain, Speaker(cfg), memory, audit


def single_instance(data_dir):
    """Hold a lock for as long as this process lives. Returns None if another JARVIS already has it."""
    import fcntl

    data_dir.mkdir(parents=True, exist_ok=True)
    handle = open(data_dir / "jarvis.lock", "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


def launch(loop, url: str | None, app: bool, open_browser: bool) -> None:
    """Run the assistant loop. With --app and pywebview, the dashboard gets its own native window
    (the window must own the main thread on macOS, so the assistant runs in a background thread)."""
    if url and app:
        try:
            import webview  # optional: pip install pywebview
        except ImportError:
            print("[JARVIS] pywebview isn't installed (pip install pywebview), opening your browser instead.")
        else:
            import threading

            window = webview.create_window("JARVIS", url, width=1200, height=780, background_color="#0f1012")
            crashed = threading.Event()

            def run() -> None:
                try:
                    loop()
                except BaseException:
                    crashed.set()
                    raise
                finally:
                    window.destroy()  # "goodbye" (or a crash) must close the window too

            threading.Thread(target=run, daemon=True).start()
            webview.start()
            if crashed.is_set():
                raise SystemExit(1)  # so the app launcher knows to restart
            return
    if url and open_browser:
        import webbrowser

        webbrowser.open(url)
    loop()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="jarvis", description="JARVIS voice assistant")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ptt", action="store_true", help="push-to-talk: press Enter to start/stop recording")
    mode.add_argument("--text", action="store_true", help="text only, no microphone or speech (good for testing)")
    parser.add_argument("--audit", action="store_true", help="print the last 20 audit-log entries and exit")
    parser.add_argument("--ha-discover", action="store_true", help="check Home Assistant and list devices you can approve")
    parser.add_argument("--dashboard", action="store_true", help="open the live dashboard in your browser (v1.0)")
    parser.add_argument("--app", action="store_true", help="like --dashboard, in its own desktop window if pywebview is installed")
    parser.add_argument("--no-open", action="store_true", help="start the dashboard but don't open a window")
    parser.add_argument("--bench", action="store_true", help="time each stage (LLM, Whisper, voice) and exit")
    parser.add_argument("--model-bench", action="store_true", help="compare installed local LLMs on 20 fixed questions")
    parser.add_argument("--voice-samples", action="store_true", help="play three Kokoro samples so you can choose JARVIS_VOICE")
    parser.add_argument("--check", action="store_true", help="check Mac dependencies and model setup; prints hardware trials separately")
    parser.add_argument("--mic-test", action="store_true", help="check your microphone level, wake word and what Whisper hears")
    parser.add_argument("--search-test", metavar="QUESTION", help="try the web lookup and show what each search provider returned")
    parser.add_argument("--memories", action="store_true", help="print saved memories and exit")
    args = parser.parse_args(argv)
    load_dotenv()

    if args.check:
        from . import bench
        from .config import Config
        if not bench.check(Config.from_env()):
            raise SystemExit(1)
        return

    if args.voice_samples:
        from . import bench
        from .config import Config
        bench.voice_samples(Config.from_env())
        return

    if args.ha_discover:
        from .config import Config
        from .smarthome import HAError, discover_report

        try:
            print(discover_report(Config.from_env()))
            print("\nCopy the lines you want into .env as:  JARVIS_HA_ENTITIES=\"name=entity_id;name2=entity_id2\"")
        except HAError as error:
            sys.exit(f"[JARVIS] {error}")
        return

    if args.search_test:
        from . import prices, web
        from .config import Config

        cfg = Config.from_env()
        q = prices.build_query(args.search_test) if prices.PRICE_Q.search(args.search_test) else args.search_test
        diag: list = []
        results = web.search_web(q, cfg, 6, diagnostics=diag)
        print(f"query: {q}\nkeys: brave={'set' if cfg.brave_api_key else 'not set'} tavily={'set' if cfg.tavily_api_key else 'not set'}")
        print("\n".join("  " + d for d in diag) or "  (no providers answered)")
        tokens = prices.product_tokens(q.replace(' price', ' ', 1))
        for hit in results:
            found = prices.extract_prices(f"{hit['title']}. {hit['snippet']}", tokens, prices.wants_currency(args.search_test))
            print(f"  - {web.host_of(hit['url'])}: {hit['title'][:70]}" + (f"   PRICE {found[0]['price']}" if found else ""))
        print(f"{len(results)} websites.")
        return

    if args.mic_test:
        from . import bench
        from .config import Config

        bench.mic_test(Config.from_env())
        return

    if args.audit or args.memories:
        from .audit import AuditLog
        from .config import Config
        from .memory import Memory

        cfg = Config.from_env()
        if args.audit:
            for e in AuditLog(cfg.audit_path).tail(20):
                print(e)
        else:
            for m in Memory(cfg.db_path).list(limit=200):
                print(f"{m['id']:>3}  {m['project'] or '-':<12} {m['text']}")
        return

    from .assistant import Assistant, StdinFeeder

    if not (args.text or args.bench or args.model_bench):
        from .config import Config

        lock = single_instance(Config.from_env().data_dir)  # two of them would both listen and talk
        if lock is None:
            print("[JARVIS] JARVIS is already running.")
            return

    cfg, router, brain, speaker, memory, audit = build(args)
    if args.bench or args.model_bench:
        from . import bench
        if args.model_bench:
            bench.model_bench(cfg)
        else:
            bench.run(cfg, brain)
        return
    import threading as _t
    _t.Thread(target=brain.warm_up, daemon=True).start()  # load the model while Whisper loads
    mode_name = "cloud" if cfg.cloud_mode else "local"
    from . import __version__
    from .events import EventBus

    bus = EventBus()
    print(f"[JARVIS] v{__version__}  LLM={cfg.llm_model} ({mode_name})  voice={cfg.tts_engine}  memories={memory.count()}")

    want_dash = args.dashboard or args.app

    def start_dashboard(assistant):
        if not want_dash:
            return None
        from .dashboard import Dashboard

        dash = Dashboard(cfg, bus, router, assistant, speaker)
        try:
            url = dash.start()
        except OSError as error:
            print(f"[JARVIS] Dashboard unavailable: {error}")
            return None
        print(f"[JARVIS] Dashboard: {url}")
        return url

    if args.text:
        assistant = Assistant(cfg, router, brain, speaker, bus=bus)
        url = start_dashboard(assistant)
        if want_dash and not sys.stdin.isatty():
            import threading
            launch(threading.Event().wait, url, args.app, not args.no_open)  # no terminal: serve until stopped
        else:
            launch(assistant.run_text_mode, url, args.app, not args.no_open)
        return

    from .voice import MicStream, Transcriber, make_wake_engine

    transcriber = Transcriber(cfg)
    transcriber.load()
    mic = MicStream(cfg)
    if args.ptt:
        assistant = Assistant(cfg, router, brain, speaker, transcriber=transcriber, mic=mic, bus=bus)
        launch(assistant.run_push_to_talk, start_dashboard(assistant), args.app, not args.no_open)
        return

    wake = make_wake_engine(cfg, transcriber)
    feeder = StdinFeeder()
    if sys.stdin.isatty():
        feeder.start()
    assistant = Assistant(cfg, router, brain, speaker, transcriber=transcriber, mic=mic, wake=wake,
                          feeder=feeder, bus=bus)
    launch(assistant.run_wake_mode, start_dashboard(assistant), args.app, not args.no_open)
