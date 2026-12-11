"""v0.6 vision: screenshots (with your permission each time), OCR and visual questions.

Everything runs locally: screenshots are taken with macOS `screencapture`, analysed by a local
Ollama vision model (default qwen2.5vl:3b), and deleted afterwards.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .permissions import Reply, Risk
from .tools import ToolError

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
MAX_IMAGE_BYTES = 10_000_000
DESCRIBE_Q = ("Describe what is on this screen in at most three short sentences: the main app or page and "
              "the most important content. No markdown.")
OCR_Q = "Transcribe all the readable text in this image exactly as written, in reading order. Output only the text."


class VisionCommands:
    def __init__(self, router, runner=subprocess.run):
        self.r = router
        self._run = runner

    @property
    def brain(self):
        return self.r.brain

    # ------------------------------------------------------------------ routing
    def handle(self, text: str, low: str) -> Reply | None:
        r = self.r
        if re.fullmatch(r"(?:what(?:'s| is)(?: currently| now)? on my screen|describe my screen|what am i looking at|"
                        r"what do you see(?: on my screen)?|what(?:'s| is) on the screen)", low):
            return self._ask_screen(DESCRIBE_Q, ocr=False)
        m = re.match(r"^look at my screen(?: and| then)?(?: tell me| explain| answer)?\s*(.*)$", text, re.I)
        if m:
            q = m.group(1).strip()
            return self._ask_screen(f"{q}\nAnswer in at most three short sentences, no markdown." if q else DESCRIBE_Q, ocr=False)
        m = re.match(r"^(.+?),? (?:on|from|in) my screen$", text, re.I)
        if m and re.match(r"(?:what|which|where|who|why|how|explain|tell me|summari[sz]e)\b", m.group(1), re.I):
            return self._ask_screen(f"{m.group(1)}\nAnswer in at most three short sentences, no markdown.", ocr=False)
        if re.fullmatch(r"(?:read(?: out)?(?: me)?(?: the)?(?: text)?(?: on)? my screen|what does my screen say|read the screen)", low):
            return self._ask_screen(OCR_Q, ocr=True)

        m = re.match(r"^(?:read|extract) the text (?:in|from|on) (?:the )?(?:image|picture|photo|screenshot) (.+)$", text, re.I)
        if m:
            return r._auto("image_ocr", lambda: self._image_file(m.group(1), OCR_Q, ocr=True), query=m.group(1))
        m = re.match(r"^(?:describe|analy[sz]e|what(?:'s| is) in) (?:the )?(?:image|picture|photo|screenshot) (.+)$", text, re.I)
        if m:
            return r._auto("image_describe", lambda: self._image_file(
                m.group(1), "Describe this image in at most three short sentences. No markdown.", ocr=False), query=m.group(1))
        return None

    # ------------------------------------------------------------------ screen
    def _ask_screen(self, question: str, ocr: bool) -> Reply:
        if self.brain is None:
            return Reply("My language model isn't connected, so I can't look at images.")
        return self.r._ask(
            "I'll take a screenshot of your screen and analyse it on this Mac only. "
            "The image is deleted afterwards. Say yes to allow.",
            Risk.CONFIRM, lambda: self._capture_then_analyse(question, ocr), "screenshot", ocr=ocr)

    def capture(self) -> Path:
        if sys.platform != "darwin":
            raise ToolError("Screenshots are only supported on macOS right now.")
        fd, name = tempfile.mkstemp(suffix=".png", prefix="jarvis_screen_")
        os.close(fd)
        path = Path(name)
        try:
            proc = self._run(["screencapture", "-x", "-t", "png", str(path)], capture_output=True, timeout=15)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            path.unlink(missing_ok=True)
            raise ToolError("I couldn't take a screenshot.")
        if proc.returncode != 0 or not path.exists() or path.stat().st_size < 1000:
            path.unlink(missing_ok=True)
            raise ToolError("The screenshot failed. Allow Terminal under System Settings, Privacy and Security, "
                            "Screen Recording, then restart me.")
        return path

    def _capture_then_analyse(self, question: str, ocr: bool) -> Reply:
        path = self.capture()  # taken immediately after your yes
        return Reply("Got it. Looking now.", then=lambda: self._analyse(path, question, ocr),
                     cleanup=lambda: self._discard(path))

    def _discard(self, path: Path) -> None:
        """Delete our own temporary screenshot, unless the user chose to keep them."""
        if not self.r.cfg.vision_keep_images:
            Path(path).unlink(missing_ok=True)

    # ------------------------------------------------------------------ analysis
    def ocr_text(self, path: Path) -> str:
        """Prefer real OCR (Tesseract) when installed; otherwise ask the vision model to transcribe."""
        if shutil.which("tesseract"):
            try:
                import pytesseract
                from PIL import Image

                with Image.open(path) as img:
                    text = pytesseract.image_to_string(img).strip()
                if text:
                    return text
            except Exception:  # noqa: BLE001
                pass
        return self.brain.look(OCR_Q, str(path))

    def _analyse(self, path: Path, question: str, ocr: bool, delete: bool = True) -> Reply:
        r = self.r
        try:
            if ocr:
                text = self.ocr_text(path)
                r.audit.record("vision", "executed", mode="ocr", chars=len(text))
                if not text.strip():
                    return Reply("I couldn't find any readable text.")
                if len(text) <= 300:
                    return Reply(f"It says: {text}")
                return Reply("Here's the gist.", llm_task="Summarise this text from the user's screen in "
                             "two or three short spoken sentences.", llm_data=text)
            answer = self.brain.look(question, str(path))
            r.audit.record("vision", "executed", mode="vqa", chars=len(answer))
            return Reply(answer or "I couldn't make out anything.")
        except Exception as error:  # noqa: BLE001
            r.audit.record("vision", "error", reason=repr(error)[:200])
            msg = str(error).lower()
            if "not found" in msg or "404" in msg:
                return Reply(f"The vision model isn't installed. Run: ollama pull {r.cfg.vision_model}")
            return Reply("I couldn't analyse the image. Is Ollama running?")
        finally:
            if delete:  # only ever deletes our own temp screenshot
                self._discard(path)

    def _image_file(self, spoken: str, question: str, ocr: bool) -> Reply:
        if self.brain is None:
            return Reply("My language model isn't connected, so I can't look at images.")
        hits = self.r.tools.find_files(spoken, limit=1, exts=IMAGE_EXT)
        if not hits:
            raise ToolError(f"I couldn't find an image matching {spoken} in your approved folders.")
        path = hits[0]
        if path.stat().st_size > MAX_IMAGE_BYTES:
            raise ToolError("That image is too large.")
        return self._analyse(path, question, ocr, delete=False)  # never delete the user's own file
