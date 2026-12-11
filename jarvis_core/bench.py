"""`python jarvis.py --bench`: times each stage so you can see where the waiting is."""

from __future__ import annotations

import time
import os
import sys
import shutil
import urllib.request
import json
from importlib.util import find_spec

import numpy as np


def run(cfg, brain) -> None:
    print(f"JARVIS speed check  (model {cfg.llm_model}, whisper {cfg.whisper_model}, keep_alive {cfg.llm_keep_alive}, "
          f"max tokens {cfg.llm_max_tokens})")
    t = time.time(); brain.warm_up(); print(f"  LLM load/warm-up      {time.time() - t:5.1f}s  (one-off, then it stays loaded)")
    for q in ("What's a good name for a cat?", "Explain how a rainbow forms."):
        brain.history.clear()
        t0 = time.time(); first = None; words = 0
        for s in brain.stream_reply(q):
            if first is None:
                first = time.time() - t0
            words += len(s.split())
        total = time.time() - t0
        print(f"  LLM '{q[:28]:<28}' first sentence {first or 0:4.1f}s, total {total:4.1f}s, {words} words, {words / max(total, .1):.1f} words/s")
    brain.history.clear()
    try:
        from .voice import Transcriber

        tr = Transcriber(cfg)
        t = time.time(); tr.load(); print(f"  Whisper load          {time.time() - t:5.1f}s  (one-off at start)")
        audio = (np.random.default_rng(0).standard_normal(16000 * 4) * 0.02).astype(np.float32)
        t = time.time(); tr.transcribe(audio); print(f"  Whisper, 4 s of audio {time.time() - t:5.1f}s")
    except Exception as error:  # noqa: BLE001
        print(f"  Whisper: skipped ({error})")
    try:
        from .voice import Speaker

        sp = Speaker(cfg)
        if cfg.tts_engine != "none":
            t = time.time(); path = sp._synth("This is a short test sentence.")
            delay = time.time() - t
            if path and isinstance(path, str) and os.path.exists(path):
                os.remove(path)
            print(f"  Voice synthesis       {delay:5.1f}s for one sentence ({cfg.tts_engine})")
        else:
            print("  Voice synthesis: disabled")
    except Exception as error:  # noqa: BLE001
        print(f"  Voice synthesis: failed ({error}), JARVIS falls back to the Mac voice")


def mic_test(cfg) -> None:
    """`python jarvis.py --mic-test`: shows whether your voice is loud enough, whether 'Hey Jarvis' scores high enough,
    and what Whisper thinks you said."""
    import sounddevice as sd

    from .voice import MicStream, Transcriber, rms

    try:
        print(f"Microphone: {sd.query_devices(kind='input')['name']}   (set INPUT_DEVICE in .env to change; `python -m sounddevice` lists them)")
    except Exception as error:  # noqa: BLE001
        print(f"No microphone found: {error}")
        return
    mic = MicStream(cfg)
    mic.start()

    def capture(seconds: float) -> list:
        mic.flush(); blocks = []; end = time.time() + seconds
        while time.time() < end:
            b = mic.read(timeout=0.3)
            if b is not None:
                blocks.append(b)
        return blocks

    try:
        input("\n1) Quiet check. Stay silent, press Enter, wait 2 seconds: ")
        quiet = capture(2)
        floor = float(np.mean([rms(b) for b in quiet])) if quiet else 0.0
        print(f"   room noise level {floor:.4f}  (below 0.01 is good; above 0.03 is noisy)")

        input("\n2) Wake word. Press Enter, then say 'Hey Jarvis' once, clearly, at your normal distance: ")
        blocks = capture(4)
        peak = max((rms(b) for b in blocks), default=0.0)
        best = 0.0
        try:
            from .voice import OpenWakeWordDetector

            det = OpenWakeWordDetector(cfg.wake_threshold)
            best = max(det.score(b) for b in blocks)
            verdict = "WOULD wake" if best >= cfg.wake_threshold else f"would NOT wake. Set WAKE_THRESHOLD={max(0.15, round(best * 0.8, 2))} in .env"
            print(f"   your voice peaked at {peak:.3f} (want 0.05 or more); wake score {best:.2f} vs threshold {cfg.wake_threshold}: {verdict}")
        except Exception as error:  # noqa: BLE001
            print(f"   voice peaked at {peak:.3f}; wake-word model unavailable ({error.__class__.__name__}), JARVIS uses Whisper for wake")

        input("\n3) Speech to text. Press Enter, then ask: 'what is the price of Samsung S26' (5 seconds): ")
        blocks = capture(5)
        audio = np.concatenate(blocks).astype(np.float32) / 32768.0 if blocks else np.zeros(1600, dtype=np.float32)
        tr = Transcriber(cfg); t = time.time(); text = tr.transcribe(audio)
        print(f"   Whisper '{cfg.whisper_model}' heard: \"{text}\"  ({time.time() - t:.1f}s)")
        print("   If that's wrong, confirm the input device and mic level, then repeat with clear phrases.")
    finally:
        mic.stop()


def model_bench(cfg) -> None:
    """Compare installed 3B/4B candidates on the same 20 prompts without downloading models."""
    from .llm import Brain
    from .memory import Memory

    questions = (
        "Explain why the sky looks blue in two sentences.", "What is 17 times 24? Show the arithmetic briefly.",
        "Give three steps for preparing for a job interview.", "What is the difference between RAM and storage?",
        "A train travels 120 kilometers in 2 hours. What is its average speed?", "Define photosynthesis simply.",
        "Rewrite this politely: send me the report now.", "Name two risks of reusing passwords.",
        "Why does ice float on water?", "Summarize: Asha missed the bus, took a taxi, and arrived ten minutes late.",
        "What day follows Tuesday?", "Explain a database index with a simple analogy.",
        "How can I reduce echo on a video call?", "If a 30 dollar item is discounted by 20 percent, what is the new price?",
        "Give one advantage and one disadvantage of electric cars.", "What is a primary key in a database?",
        "How many minutes are in 2.5 hours?", "Explain the purpose of a software backup.",
        "What should I do first if a laptop will not turn on?", "State one limitation of a small language model.",
    )
    candidates = ("llama3.2:3b", "gemma3:4b", "qwen3:4b", "phi4-mini", cfg.llm_model)
    client = None
    try:
        from .llm import make_client
        client = make_client(cfg)
        installed = {m.model for m in client.list().models}
    except Exception as error:  # noqa: BLE001
        print(f"Cannot list local models: {error}")
        return
    for model in dict.fromkeys(candidates):
        if model not in installed:
            print(f"SKIP {model}: not installed (not downloaded by this command)")
            continue
        test_cfg = Config(**{**cfg.__dict__, "llm_model": model})
        brain = Brain(test_cfg, None, client=client)
        latencies, total = [], 0.0
        print(f"\n=== {model} ===")
        for i, question in enumerate(questions, 1):
            start = time.monotonic(); first = None; answer = []
            try:
                for sentence in brain.stream_reply(question):
                    if first is None:
                        first = time.monotonic() - start
                    answer.append(sentence)
                elapsed = time.monotonic() - start
                latencies.append(first or elapsed); total += elapsed
                print(f"{i:02d}. {first or elapsed:.2f}s / {elapsed:.2f}s | {question}\n    {' '.join(answer)}")
            except Exception as error:  # noqa: BLE001
                print(f"{i:02d}. ERROR {error}")
        if latencies:
            print(f"SUMMARY {model}: mean first sentence {sum(latencies)/len(latencies):.2f}s; mean total {total/len(latencies):.2f}s; "
                  f"{len(latencies)}/20 completed. Review answers for quality before choosing.")


def check(cfg) -> bool:
    """Non-interactive install and dependency check; real audio/session thresholds need hardware trials."""
    checks = []
    def report(name, ok, detail):
        checks.append(ok)
        print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")

    report("macOS", sys.platform == "darwin", f"platform={sys.platform}; app packaging and afplay target macOS")
    report("audio playback", bool(shutil.which("afplay")), shutil.which("afplay") or "afplay not found")
    try:
        import sounddevice  # noqa: F401
        report("microphone library", True, "sounddevice imports")
    except Exception as error:  # noqa: BLE001
        report("microphone library", False, str(error))
    try:
        import faster_whisper  # noqa: F401
        report("speech recognition", True, f"Whisper model configured: {cfg.whisper_model}")
    except Exception as error:  # noqa: BLE001
        report("speech recognition", False, str(error))
    try:
        import kokoro  # noqa: F401
        report("offline Kokoro voice", True, f"voice={cfg.voice}")
    except Exception as error:  # noqa: BLE001
        report("offline Kokoro voice", False, f"install requirements-voice.txt ({error})")
    report("native app window", find_spec("webview") is not None,
           "pywebview installed" if find_spec("webview") else "install requirements-app.txt")
    try:
        url = cfg.ollama_host.rstrip("/") + "/api/tags"
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {cfg.ollama_api_key}"} if cfg.ollama_api_key else {})
        with urllib.request.urlopen(req, timeout=3) as response:
            models = {m.get("name") for m in json.loads(response.read()).get("models", [])}
        report("Ollama/model", cfg.llm_model in models, f"{cfg.llm_model} {'available' if cfg.llm_model in models else 'not listed at ' + cfg.ollama_host}")
    except Exception as error:  # noqa: BLE001
        report("Ollama/model", False, f"cannot reach {cfg.ollama_host}: {error}")
    print("MANUAL Validate the wake chime, 10 microphone phrases, first-spoken-word timings, 30-minute audio stability, 60 fps UI and hidden-window GPU usage on this Mac.")
    return all(checks)


def voice_samples(cfg) -> None:
    """Generate and play three short offline Kokoro samples so the user can choose a voice."""
    from .voice import Speaker

    speaker = Speaker(cfg)
    for voice in ("af_heart", "af_bella", "am_michael"):
        cfg.voice = voice
        speaker.engine = "kokoro"
        print(f"Playing Kokoro voice sample: {voice}")
        speaker.say("Hello. This is a sample of my JARVIS voice.")
