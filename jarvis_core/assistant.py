"""The main loops: wake-word mode (default), push-to-talk mode and text mode."""

from __future__ import annotations

import queue
import re
import sys
import subprocess
import threading
import time
from typing import Callable, Iterable

from .commands import CommandRouter
from .config import Config
from .events import EventBus
from .llm import Brain
from .permissions import Reply, Risk
from .voice import MicStream, NoiseTracker, Speaker, Transcriber, chime, record_utterance


class StdinFeeder:
    """Reads typed lines in the background. Empty Enter = interrupt / push-to-talk."""

    def __init__(self):
        self.lines: "queue.Queue[str]" = queue.Queue()
        self.enter = threading.Event()

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        for line in sys.stdin:
            line = line.strip()
            if line:
                self.lines.put(line)
            else:
                self.enter.set()

    def pending(self) -> bool:
        return self.enter.is_set() or not self.lines.empty()


class Assistant:
    def __init__(
        self, cfg: Config, router: CommandRouter, brain: Brain, speaker: Speaker, *,
        transcriber: Transcriber | None = None, mic: MicStream | None = None,
        wake=None, feeder: StdinFeeder | None = None, out: Callable[[str], None] = print,
        chime_fn: Callable[[], None] = chime, bus: EventBus | None = None,
    ):
        self.cfg = cfg
        self.router = router
        self.brain = brain
        self.speaker = speaker
        self.transcriber = transcriber
        self.mic = mic
        self.wake = wake
        self.feeder = feeder
        self.out = out
        self.chime = chime_fn
        self.noise = NoiseTracker(cfg)
        self.interrupted = False
        self.bus = bus or EventBus()
        self._turn_lock = threading.RLock()
        if self.mic is not None:
            self.mic.on_level = self.bus.level_update

    # ------------------------------------------------------------------ dashboard hooks
    @property
    def muted(self) -> bool:
        return bool(self.mic is not None and getattr(self.mic, "muted", False))

    def set_muted(self, muted: bool) -> None:
        if self.mic is not None:
            self.mic.muted = muted
        self.bus.publish("mic", muted=muted)

    def submit(self, text: str) -> None:
        """Run a typed command from the dashboard: queued for the voice loop when there is one."""
        if self.feeder is not None:
            self.feeder.lines.put(text)
            return
        threading.Thread(target=self.handle_text, args=(text,), daemon=True).start()

    # ------------------------------------------------------------------ speaking
    def _barge_detector(self):
        if self.cfg.barge_in and self.mic is not None and hasattr(self.wake, "detect"):
            return self.wake
        return None

    def _speak(self, sentences: Iterable[str]) -> None:
        """Speak, while watching for Enter / 'Hey Jarvis' to cut JARVIS off."""
        self.interrupted = False
        done = threading.Event()
        detector = self._barge_detector()

        def announced(items):
            for sentence in items:
                self.bus.set_state("speaking")
                self.bus.publish("assistant", text=sentence)
                yield sentence
        sentences = announced(sentences)

        def monitor() -> None:
            while not done.is_set():
                if self.feeder and self.feeder.pending():
                    self.interrupted = True
                    self.speaker.stop()
                    self.feeder.enter.clear()  # typed lines stay queued for the next turn
                    return
                if detector is not None:
                    block = self.mic.read(timeout=0.1)
                    if block is not None and detector.detect(block, self.cfg.bargein_threshold):
                        self.interrupted = True
                        self.speaker.stop()
                        return
                else:
                    time.sleep(0.05)

        self.speaker.reset()
        watcher = threading.Thread(target=monitor, daemon=True)
        watcher.start()
        try:
            self.speaker.say_stream(sentences, reset=False)
        finally:
            done.set()
            watcher.join(timeout=1)
            self.bus.set_state("idle")
        if self.mic is not None and not self.interrupted:
            self.mic.flush()  # drop JARVIS's own voice picked up by the mic

    # ------------------------------------------------------------------ one turn
    def handle_text(self, text: str) -> str | None:
        """Process one user utterance. Returns 'exit', 'sleep' or None."""
        with self._turn_lock:
            return self._handle_text(text)

    def _handle_text(self, text: str) -> str | None:
        self.out(f"You: {text}")
        self.bus.publish("user", text=text)
        self.bus.set_state("thinking")
        cleanups: list[Callable[[], None]] = []
        try:
            reply = self.router.handle(text)
            if reply is None:
                self._speak(self.brain.stream_reply(text))
                return None
            while True:
                if reply.cleanup:
                    cleanups.append(reply.cleanup)
                if reply.mic:
                    self.set_muted(reply.mic == "mute")
                if reply.sources:
                    self.bus.publish("sources", items=[{"site": h, "url": u} for h, u in reply.sources[:6]])
                if reply.text:
                    self._speak([reply.text])
                if reply.then and not self.interrupted:  # slow agent work, after announcing it
                    reply = reply.then()
                    continue
                break
            if reply.llm_task and not self.interrupted:
                self._speak(self.brain.explain(reply.llm_task, reply.llm_data, reply.llm_max_chars))
            if reply.chat and not self.interrupted:
                self._speak(self.brain.stream_reply(reply.chat))
            if reply.end:
                return "exit"
            if reply.sleep:
                return "sleep"
        except Exception as error:  # noqa: BLE001
            self.out(f"[error] {error!r}")
            library = type(error).__module__.split(".")[0]
            if isinstance(error, (ConnectionError, TimeoutError)) or library in ("ollama", "httpx", "httpcore"):
                shown, spoken = "The language model didn't answer.", "Sorry, I couldn't get an answer from my language model."
            else:
                shown = f"Something went wrong ({error.__class__.__name__}). Details are in the log."
                spoken = "Sorry, something went wrong while doing that."
            self.bus.publish("error", text=shown)
            self.speaker.say(spoken)
        finally:
            for cleanup in cleanups:
                cleanup()
            waiting = self.router.pending
            self.bus.publish("pending", prompt=waiting.prompt if waiting else None,
                             explicit=bool(waiting and waiting.risk is Risk.EXPLICIT))
            self.bus.set_state("idle")
        return None

    # ------------------------------------------------------------------ wake-word mode
    def _memory_watch(self) -> None:
        """Warn at low available memory on macOS without adding a polling dependency."""
        warned = False
        while True:
            if sys.platform == "darwin":
                try:
                    total = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
                    stats = subprocess.check_output(["vm_stat"], text=True)
                    page_size = int(re.search(r"page size of (\d+) bytes", stats).group(1))
                    pages = {k: int(v) for k, v in re.findall(r"^(Pages (?:free|inactive|speculative)):\s+(\d+)", stats, re.M)}
                    available = sum(pages.values()) * page_size
                    low = available / max(total, 1) < 0.15
                    if low and not warned:
                        message = "Memory is running low. Closing Chrome tabs may make JARVIS more responsive."
                        self.out(f"[JARVIS] {message}")
                        self.bus.publish("warning", text=message)
                    warned = low
                except Exception:  # noqa: BLE001
                    pass
            time.sleep(60)

    def _start_memory_watch(self) -> None:
        if sys.platform == "darwin":
            threading.Thread(target=self._memory_watch, daemon=True).start()

    def run_wake_mode(self) -> None:
        assert self.mic and self.transcriber and self.wake
        self._start_memory_watch()
        self.mic.start()
        self._speak(["Hello. JARVIS is online. Say hey Jarvis, or press Enter, when you need me."])
        self.out("Listening for 'Hey Jarvis'. Press Enter to talk, type to send text, Ctrl+C to quit.")
        try:
            while True:
                inline = self._idle()
                if inline == "exit":
                    return
                if self._conversation(inline) == "exit":
                    return
        except KeyboardInterrupt:
            self.out("\nJARVIS shutting down.")
        finally:
            self.mic.stop()

    def _idle(self) -> str | None:
        """Wait for wake word, Enter or typed text. Returns inline command text ('' if none)."""
        abort = (lambda: self.feeder.pending()) if self.feeder else (lambda: False)
        while True:
            if self.feeder and not self.feeder.lines.empty():
                return self.feeder.lines.get()
            if self.feeder and self.feeder.enter.is_set():
                self.feeder.enter.clear()
                return ""
            if self.interrupted:  # woken by barge-in: the user is already speaking
                self.interrupted = False
                return ""
            self.bus.set_state("idle")
            woke = self.wake.wait(self.mic, self.noise, abort)
            if woke is not None:
                self.out("👂 Heard 'Hey Jarvis'")
                self.bus.publish("wake")
                return woke

    def _conversation(self, first: str) -> str | None:
        """Handle the command, then keep listening for follow-ups without the wake word."""
        text = first
        while True:
            if not text:
                self.chime()
                self.bus.set_state("listening")
                self.out("🎙  Listening...")
                audio = record_utterance(
                    self.mic, self.cfg, self.noise, no_speech_timeout=self.cfg.no_speech_timeout_s,
                    abort=(lambda: bool(self.feeder and self.feeder.lines.qsize())) if self.feeder else None)
                if audio is None:
                    if self.feeder and not self.feeder.lines.empty():
                        text = self.feeder.lines.get()
                    else:
                        self.out("(nothing heard, going back to sleep)")
                        return None
                else:
                    text = self.transcriber.transcribe(audio)
                    if not text:
                        return None
            result = self.handle_text(text)
            if result == "exit":
                return "exit"
            if result == "sleep":
                return None
            text = ""
            if self.interrupted:
                self.interrupted = False
                continue  # user cut JARVIS off: listen straight away
            # follow-up window: talk again without the wake word
            if self.feeder and not self.feeder.lines.empty():
                text = self.feeder.lines.get()
                continue
            self.chime()
            self.bus.set_state("listening")
            audio = record_utterance(
                self.mic, self.cfg, self.noise, no_speech_timeout=self.cfg.followup_window_s,
                abort=lambda: bool(self.feeder and not self.feeder.lines.empty()))
            if audio is None:
                if self.feeder and not self.feeder.lines.empty():
                    text = self.feeder.lines.get()  # typed or clicked while we were listening
                    continue
                return None
            text = self.transcriber.transcribe(audio)
            if not text:
                return None

    # ------------------------------------------------------------------ push-to-talk mode (v0.1 style)
    def run_push_to_talk(self) -> None:
        assert self.mic and self.transcriber
        self._start_memory_watch()
        import numpy as np

        self.mic.start()
        self._speak(["Hello. JARVIS is online. Press Enter to talk."])
        try:
            while True:
                typed = input("\n[Enter] to talk, or type a message: ").strip()
                if typed:
                    text = typed
                else:
                    self.mic.flush()
                    self.out("🎙  Listening... press Enter to stop.")
                    stop = threading.Event()
                    threading.Thread(target=lambda: (input(), stop.set()), daemon=True).start()
                    blocks = []
                    while not stop.is_set():
                        b = self.mic.read(timeout=0.2)
                        if b is not None:
                            blocks.append(b)
                    if len(blocks) < 4:
                        self.out("Too short, try again.")
                        continue
                    audio = np.concatenate(blocks).astype(np.float32) / 32768.0
                    text = self.transcriber.transcribe(audio)
                    if not text:
                        self._speak(["I couldn't hear that clearly."])
                        continue
                if self.handle_text(text) == "exit":
                    return
        except (KeyboardInterrupt, EOFError):
            self.out("\nJARVIS shutting down.")
        finally:
            self.mic.stop()

    # ------------------------------------------------------------------ text mode (no audio at all)
    def run_text_mode(self) -> None:
        self.out("JARVIS text mode. Type a command or question; 'exit' to quit.")
        try:
            while True:
                text = input("\nyou> ").strip()
                if text and self.handle_text(text) == "exit":
                    return
        except (KeyboardInterrupt, EOFError):
            self.out("\nJARVIS shutting down.")
