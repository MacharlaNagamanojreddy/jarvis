"""Confirmation handling for actions that change things."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable


class Risk(Enum):
    AUTO = "auto"          # runs immediately (answers, search, open allowlisted apps)
    CONFIRM = "confirm"    # needs a spoken or typed yes
    EXPLICIT = "explicit"  # needs a yes that also says "delete"


@dataclass
class Reply:
    """What the assistant should do after a command was handled."""

    text: str = ""
    llm_task: str | None = None   # ask the LLM to explain/summarise `llm_data`
    llm_data: str = ""
    llm_max_chars: int = 3000
    end: bool = False             # shut down
    sleep: bool = False           # go back to waiting for the wake word
    then: Callable[[], "Reply"] | None = None  # slow work to run after `text` has been spoken
    mic: str | None = None        # 'mute' or 'unmute' the microphone
    sources: list | None = None   # [(site, url)] shown as links on the dashboard
    cleanup: Callable[[], None] | None = None  # always run at the end of the turn, even if interrupted
    chat: str | None = None  # then let the chat model answer this


@dataclass
class PendingAction:
    prompt: str
    risk: Risk
    execute: Callable[[], "Reply | str"]
    action: str
    detail: dict = field(default_factory=dict)
    created: float = field(default_factory=time.monotonic)


_NO = {"no", "nope", "cancel", "stop", "dont", "never", "abort", "negative", "nah", "wait"}
_YES = {"yes", "yeah", "yep", "yup", "sure", "confirm", "confirmed", "ok", "okay",
        "proceed", "affirmative", "please"}
_DELETE_WORDS = {"delete", "erase", "remove", "trash"}
# Everything a plain "yes" may be made of. Any other word means the user is saying something else,
# so "please open notes" or "ok what time is it" can never approve a waiting action.
_FILLER = _YES | _DELETE_WORDS | set(
    "do it go ahead that thats is right correct fine good absolutely definitely of course the a my all "
    "everything them this file files memory memories task tasks report project list to save add create "
    "run open close turn set now thanks thank you jarvis for me and then".split())


def interpret_reply(text: str, risk: Risk) -> str:
    """Return 'yes', 'no' or 'unclear'. A 'no' anywhere always wins."""
    t = re.sub(r"[^a-z' ]", " ", text.lower()).replace("'", "")
    words = t.split()
    if not words:
        return "unclear"
    if any(w in _NO for w in words):
        return "no"
    said_yes = words[0] in _YES or "confirm" in words or "go ahead" in t or "do it" in t
    if not said_yes or not all(w in _FILLER for w in words):
        return "unclear"
    if risk is Risk.EXPLICIT and not any(w in _DELETE_WORDS for w in words):
        return "unclear"
    return "yes"
