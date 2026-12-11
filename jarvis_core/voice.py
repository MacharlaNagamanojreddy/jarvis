"""Microphone, voice-activity detection, wake word, speech-to-text and text-to-speech.

Heavy libraries (sounddevice, TTS engines, faster-whisper, openwakeword) are
imported lazily so the rest of JARVIS can be tested without audio hardware.
"""

from __future__ import annotations

import asyncio
import collections
import difflib
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Callable, Iterable, Optional

import numpy as np

from .config import SAMPLE_RATE, Config

BLOCK = 1280  # samples per block = 80 ms at 16 kHz (what openWakeWord expects)
BLOCK_S = BLOCK / SAMPLE_RATE


def rms(block: np.ndarray) -> float:
    if block.size == 0:
        return 0.0
    x = block.astype(np.float32) / 32768.0
    return float(np.sqrt(np.mean(x * x)))


# --------------------------------------------------------------------------- microphone
class MicStream:
    """Continuous 16 kHz mono int16 capture, delivered as 80 ms blocks."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=400)
        self._stream = None
        self.muted = False          # when True the microphone delivers silence (nothing is heard)
        self.on_level = None        # optional callable(level 0..1) for the dashboard waveform

    def start(self) -> None:
        import sounddevice as sd

        device = self.cfg.input_device
        if device and device.isdigit():
            device = int(device)
        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="int16", blocksize=BLOCK,
            device=device, callback=self._callback,
        )
        self._stream.start()

    def _callback(self, indata, frames, time_info, status) -> None:
        block = np.zeros(len(indata), dtype=np.int16) if self.muted else indata[:, 0].copy()
        if self.on_level is not None:
            try:
                self.on_level(min(1.0, float(np.sqrt(np.mean((block.astype(np.float32) / 32768.0) ** 2))) * 6))
            except Exception:  # noqa: BLE001
                pass
        try:
            self.q.put_nowait(block)
        except queue.Full:
            try:
                self.q.get_nowait()
                self.q.put_nowait(block)
            except queue.Empty:
                pass

    def read(self, timeout: float = 1.0) -> Optional[np.ndarray]:
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None

    def flush(self) -> None:
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                return

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None


# --------------------------------------------------------------------------- VAD
class NoiseTracker:
    """Slowly tracks the room's background level so the speech threshold adapts."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.floor: float | None = None

    def update(self, level: float) -> None:
        if self.floor is None:
            if level < 0.04:  # louder than this at first is probably speech, not room noise
                self.floor = level
        elif level < self.floor * 2:
            self.floor = 0.95 * self.floor + 0.05 * level
        else:
            self.floor *= 1.002  # loud sound: creep up very slowly

    @property
    def threshold(self) -> float:
        floor = self.floor if self.floor is not None else 0.0
        return max(self.cfg.vad_min_rms, floor * self.cfg.vad_ratio)


def record_utterance(
    mic, cfg: Config, noise: NoiseTracker, *,
    no_speech_timeout: float | None, max_s: float | None = None,
    abort: Callable[[], bool] | None = None,
) -> Optional[np.ndarray]:
    """Record until the speaker stops. Returns float32 audio, or None if nobody spoke.

    no_speech_timeout=None waits indefinitely (used while idling for a wake phrase).
    """
    max_s = max_s or cfg.max_record_s
    preroll: collections.deque = collections.deque(maxlen=4)  # ~320 ms before speech starts
    blocks: list[np.ndarray] = []
    started = False
    speech_blocks = 0
    silence = 0.0
    waited = 0.0
    stalled = 0.0
    total = 0.0
    while True:
        if abort and abort():
            return None
        block = mic.read(timeout=0.5)
        if block is None:
            waited += 0.5
            stalled += 0.5
            if no_speech_timeout is not None and not started and waited >= no_speech_timeout:
                return None
            if started and stalled >= 3.0:  # the mic stopped delivering audio
                break
            continue
        stalled = 0.0
        level = rms(block)
        if noise.floor is None:
            noise.update(level)  # first sound ever heard: calibrate (ignored if it's loud)
        is_speech = level > noise.threshold
        if not started:
            if is_speech:
                started = True
                blocks = list(preroll) + [block]
                speech_blocks = 1
                silence = 0.0
            else:
                noise.update(level)
                preroll.append(block)
                waited += BLOCK_S
                if no_speech_timeout is not None and waited >= no_speech_timeout:
                    return None
            continue
        blocks.append(block)
        total += BLOCK_S
        if is_speech:
            speech_blocks += 1
            silence = 0.0
        else:
            silence += BLOCK_S
            if silence >= cfg.end_silence_s:
                break
        if total >= max_s:
            break
    if speech_blocks < 3:  # a click or cough, not speech
        return None
    audio = np.concatenate(blocks).astype(np.float32) / 32768.0
    return audio


# --------------------------------------------------------------------------- wake word
GREETINGS = {"hey", "hi", "hello", "okay", "ok", "yo", "a", "hay", "hei"}
JARVIS_VARIANTS = {"jarvis", "jervis", "jarvas", "jarvice", "jarvus", "jarviss", "gervis", "jarvi", "jarves"}


def match_wake(text: str) -> Optional[str]:
    """If `text` starts with a 'Hey Jarvis' style phrase, return what follows it ('' if nothing)."""
    words = re.findall(r"[A-Za-z']+|\S", text)
    spans = [(m.group(0), m.end()) for m in re.finditer(r"[A-Za-z']+", text)]
    for i, (word, end) in enumerate(spans[:4]):
        w = word.lower().strip("'")
        prev = spans[i - 1][0].lower() if i else ""
        ok = w in JARVIS_VARIANTS or (
            prev in GREETINGS and difflib.SequenceMatcher(None, w, "jarvis").ratio() >= 0.8
        )
        if ok:
            return text[end:].strip(" ,.!?:;-")
    return None


class OpenWakeWordDetector:
    """Local 'Hey Jarvis' detector (ONNX), runs on 80 ms blocks."""

    name = "openwakeword"

    def __init__(self, threshold: float = 0.5, cooldown_s: float = 1.5):
        import openwakeword
        from openwakeword.model import Model

        self.threshold = threshold
        self.cooldown_s = cooldown_s
        self._last = float("-inf")
        try:  # newer releases
            self.model = Model(wakeword_models=["hey_jarvis"], inference_framework="onnx")
        except Exception:  # noqa: BLE001  (0.4.x API: explicit model path)
            path = openwakeword.models["hey_jarvis"]["model_path"]
            self.model = Model(wakeword_model_paths=[path])

    def score(self, block: np.ndarray) -> float:
        scores = self.model.predict(block)
        return float(max(scores.values())) if scores else 0.0

    def detect(self, block: np.ndarray, threshold: float | None = None) -> bool:
        s = self.score(block)
        now = time.monotonic()
        if s >= (threshold if threshold is not None else self.threshold) and now - self._last > self.cooldown_s:
            self._last = now
            reset = getattr(self.model, "reset", None)
            if reset:
                reset()
            return True
        return False

    def wait(self, mic, noise: NoiseTracker, abort: Callable[[], bool]) -> Optional[str]:
        """Block until the wake word is heard. Returns '' (no inline command) or None if aborted."""
        while not abort():
            block = mic.read(timeout=0.3)
            if block is None:
                continue
            noise.update(rms(block))
            if self.detect(block):
                return ""
        return None


class WhisperWake:
    """Fallback wake detection: transcribe each utterance and look for 'Hey Jarvis'.

    Needs no extra packages but uses more CPU, since every sound is transcribed.
    Bonus: 'Hey Jarvis, open VS Code' works in one breath.
    """

    name = "whisper"

    def __init__(self, transcriber, cfg: Config):
        self.transcriber = transcriber
        self.cfg = cfg

    def wait(self, mic, noise: NoiseTracker, abort: Callable[[], bool]) -> Optional[str]:
        while not abort():
            audio = record_utterance(mic, self.cfg, noise, no_speech_timeout=None, max_s=8.0, abort=abort)
            if audio is None:
                continue
            rest = match_wake(self.transcriber.transcribe(audio))
            if rest is not None:
                return rest
        return None


def make_wake_engine(cfg: Config, transcriber):
    """Pick the best available wake-word engine."""
    if cfg.wake_engine in ("auto", "openwakeword"):
        try:
            engine = OpenWakeWordDetector(cfg.wake_threshold)
            print("[JARVIS] Wake word: openWakeWord ('Hey Jarvis').")
            return engine
        except Exception as error:  # noqa: BLE001
            if cfg.wake_engine == "openwakeword":
                sys.exit(f"[JARVIS] openWakeWord unavailable: {error}\nRun: pip install -r requirements-wake.txt")
            print(f"[JARVIS] openWakeWord unavailable ({error.__class__.__name__}); "
                  "using the Whisper wake phrase instead.")
    print("[JARVIS] Wake word: Whisper phrase matching ('Hey Jarvis').")
    return WhisperWake(transcriber, cfg)


# --------------------------------------------------------------------------- speech to text
_HALLUCINATIONS = re.compile(r"^(you|\.|thanks for watching\.?|thank you for watching\.?)$", re.I)


class Transcriber:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._model = None

    def load(self) -> None:
        if self._model is None:
            print(f"[JARVIS] Loading Whisper '{self.cfg.whisper_model}'...")
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.cfg.whisper_model, device=self.cfg.whisper_device,
                compute_type=self.cfg.whisper_compute,
            )

    def transcribe(self, audio: np.ndarray) -> str:
        self.load()
        segments, _ = self._model.transcribe(
            audio, language=self.cfg.whisper_language, beam_size=self.cfg.whisper_beam,
            vad_filter=True, condition_on_previous_text=False)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return "" if _HALLUCINATIONS.match(text) else text


# --------------------------------------------------------------------------- text to speech
def chime() -> None:
    """Tiny 'I'm listening' sound on macOS; silent elsewhere."""
    sound = "/System/Library/Sounds/Tink.aiff"
    if sys.platform == "darwin" and os.path.exists(sound):
        subprocess.Popen(["afplay", sound], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def clean_for_speech(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", text)
    text = text.replace("_", " ")
    text = re.sub(r"[*#`>|]", "", text)
    return re.sub(r"\s+", " ", text).strip()


class Speaker:
    """Speaks sentence by sentence: synthesis of the next sentence overlaps playback of the
    current one, and stop() cuts it off at once (barge-in)."""

    def __init__(self, cfg: Config, synth=None, play=None, out=print):
        self.cfg = cfg
        self.engine = cfg.tts_engine
        self._synth_fn = synth
        self._play_fn = play
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._out = out
        self._kokoro = None

    # --- control ---
    def stop(self) -> None:
        self._stop.set()
        proc = self._proc
        if proc and proc.poll() is None:
            proc.terminate()

    # --- engines ---
    def _synth(self, text: str):
        if self._synth_fn:
            return self._synth_fn(text)
        if self.engine == "kokoro":
            from kokoro import KPipeline
            import soundfile as sf

            if self._kokoro is None:
                self._kokoro = KPipeline(lang_code="a")
            chunks = [audio for _, _, audio in self._kokoro(text, voice=self.cfg.voice)]
            if not chunks:
                raise RuntimeError("Kokoro produced no audio")
            fd, path = tempfile.mkstemp(suffix=".wav", prefix="jarvis_out_")
            os.close(fd)
            sf.write(path, np.concatenate(chunks), 24000)
            return path
        if self.engine == "piper":
            if not self.cfg.piper_model:
                raise RuntimeError("Set PIPER_MODEL to a downloaded Piper voice model")
            fd, path = tempfile.mkstemp(suffix=".wav", prefix="jarvis_out_")
            os.close(fd)
            proc = subprocess.run(["piper", "--model", self.cfg.piper_model, "--output_file", path],
                                  input=text, text=True, capture_output=True, timeout=30)
            if proc.returncode:
                os.remove(path)
                raise RuntimeError(proc.stderr[-300:] or "Piper synthesis failed")
            return path
        if self.engine != "edge":
            return None
        import edge_tts

        fd, path = tempfile.mkstemp(suffix=".mp3", prefix="jarvis_out_")
        os.close(fd)
        try:
            asyncio.run(edge_tts.Communicate(text, self.cfg.voice).save(path))
        except Exception:
            os.remove(path)
            raise
        return path

    def _play(self, text: str, path) -> None:
        if self._play_fn:
            return self._play_fn(text, path, self._stop)
        if self.engine == "none":
            return
        if self.engine == "say":
            if shutil.which("say"):
                self._proc = subprocess.Popen(["say", text])
                while self._proc.poll() is None and not self._stop.is_set():
                    time.sleep(0.03)
                if self._proc.poll() is None:
                    self._proc.terminate()
            return
        if not path:
            return
        player = shutil.which("afplay") if sys.platform == "darwin" else None
        if not player:
            raise RuntimeError("Audio playback requires afplay on macOS")
        self._proc = subprocess.Popen([player, path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        while self._proc.poll() is None and not self._stop.is_set():
            time.sleep(0.02)
        if self._proc.poll() is None:
            self._proc.terminate()

    def _fall_back(self, error: Exception) -> None:
        if self.engine == "kokoro" and self.cfg.piper_model and shutil.which("piper"):
            self._out(f"[TTS] Kokoro unavailable ({error.__class__.__name__}); trying configured Piper voice.")
            self.engine = "piper"
            return
        if self.engine in ("kokoro", "piper", "edge"):
            if shutil.which("say"):
                self._out(f"[TTS] {self.engine} unavailable ({error.__class__.__name__}); using the Mac voice.")
                self.engine = "say"
            else:
                self._out(f"[TTS] Voice unavailable ({error.__class__.__name__}); text only.")
                self.engine = "none"

    # --- speaking ---
    def reset(self) -> None:
        """Clear a previous stop(). Call before starting a barge-in watcher."""
        self._stop.clear()

    def say(self, text: str) -> bool:
        return self.say_stream([text])

    def say_stream(self, sentences: Iterable[str], reset: bool = True) -> bool:
        """Speak sentences as they arrive. Returns True if cut off by stop().

        Pass reset=False if the caller already called reset() (so a stop() that raced in
        before playback began is not lost)."""
        if reset:
            self._stop.clear()
        q: "queue.Queue" = queue.Queue(maxsize=2)
        errors: list[Exception] = []

        def put(item) -> bool:
            while not self._stop.is_set():
                try:
                    q.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    continue
            return False

        def producer() -> None:
            try:
                for raw in sentences:
                    if self._stop.is_set():
                        break
                    sentence = clean_for_speech(raw)
                    if not sentence:
                        continue
                    try:
                        path = self._synth(sentence)
                    except Exception as error:  # noqa: BLE001
                        self._fall_back(error)
                        path = None
                    if not put((sentence, path)):
                        break
            except Exception as error:  # noqa: BLE001  (e.g. the LLM stream failed)
                errors.append(error)
            finally:
                try:
                    q.put(None, timeout=1)
                except queue.Full:
                    pass

        thread = threading.Thread(target=producer, daemon=True)
        thread.start()
        while True:
            item = q.get()
            if item is None:
                break
            sentence, path = item
            try:
                if not self._stop.is_set():
                    self._out(f"JARVIS: {sentence}")
                    self._play(sentence, path)
            except Exception as error:  # noqa: BLE001
                self._out(f"[TTS playback error: {error}]")
            finally:
                if path and isinstance(path, str) and os.path.exists(path):
                    os.remove(path)
        thread.join(timeout=2)
        interrupted = self._stop.is_set()
        if errors:
            raise errors[0]
        return interrupted
