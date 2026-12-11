"""Rule-based command router.

Fast commands ("open VS Code", "remember that ...", "run the tests") are matched with
plain patterns, NOT by asking the LLM. That keeps them instant, predictable and safe:
a document, web page or model reply can never trigger an action, because only the
user's own words are ever matched here.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

from .audit import AuditLog
from .config import Config
from .memory import Memory
from .permissions import PendingAction, Reply, Risk, interpret_reply
from .tools import ToolError, Tools
from .agents import AgentCommands
from .smarthome import SmartHomeCommands
from .tasks import Tasks
from .vision import VisionCommands
from .projects import ProjectCommands

_NUM_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "to": 2, "for": 4,
}
_WAKE_PREFIX = re.compile(r"^\s*(?:(?:hey|hi|ok|okay|hello)[\s,]+)?jarvis\b[\s,:.!?-]*", re.I)
_WAKE_SUFFIX = re.compile(r"[\s,]*\bjarvis\b[\s.!?]*$", re.I)
_DOMAIN = re.compile(r"^(?:https?://)?[\w-]+(?:\.[\w-]+)*\.(?:com|org|net|io|dev|ai|app|in|co|edu|gov|me|so|xyz)(?:/\S*)?$", re.I)

# "Can you open Notes" means "open Notes". "Could you remember ..." only counts when a fact follows,
# so that "can you remember what I said" stays a question.
_REQUEST_PREFIX = re.compile(
    r"^(?:can|could|would|will) you "
    r"(?!(?:(?:please|kindly) )?remember (?!that |i |we |(?:for|in) (?:the |my )?project ))"
    r"(?:(?:please|kindly) )?", re.I)
# Whole-sentence matches: "what time is it in Tokyo" is not a question about the local clock.
_TIME_Q = re.compile(
    r"(?:please )?(?:what(?:'s| is) (?:the )?(?:current )?time(?: is it)?|what time is it|"
    r"(?:tell me|do you know) (?:what time it is|the time|what(?:'s| is) the time))"
    r"(?: right now| now| today)?(?:,? please)?")
_DATE_Q = re.compile(
    r"(?:please )?(?:(?:tell me )?what(?:'s| is) (?:the |today'?s )?(?:date|day(?: of the week)?)(?: is it)?|"
    r"what (?:date|day(?: of the week)?) is (?:it|today)|"
    r"(?:tell me|do you know) (?:what (?:day|date) it is|the date|today'?s date))"
    r"(?: today| right now| now)?(?:,? please)?")
_FILLER = {"the", "my", "a", "an", "app", "application"}

HELP_TEXT = (
    "I can chat, open your allowed apps, search the web, find and read files in your "
    "approved folders, remember things you approve, keep a task list, plan and research "
    "topics, draft small coding projects, look at your screen if you allow it, control "
    "your approved smart home devices, analyse GitHub pull requests and report project "
    "status, mute the microphone, and run allowed commands like the tests, after "
    "you confirm. Say go to sleep when you're done, or goodbye to shut me down."
)


def clean(text: str) -> str:
    t = text.strip()
    t = _WAKE_PREFIX.sub("", t)
    t = _WAKE_SUFFIX.sub("", t)
    t = re.sub(r"\s+dot\s+", ".", t, flags=re.I)
    t = re.sub(r"\s+", " ", t).strip().rstrip(".!?,;:").strip()
    return t


def _num(s: str) -> int | None:
    s = s.strip().lower()
    if s.isdigit():
        return int(s)
    return _NUM_WORDS.get(s)


class CommandRouter:
    def __init__(self, cfg: Config, memory: Memory, tools: Tools, audit: AuditLog, brain=None,
                 ha=None, web_search=None, web_fetch=None, vision_runner=None,
                 github=None, changeguard=None):
        self.cfg = cfg
        self.memory = memory
        self.tools = tools
        self.audit = audit
        self.brain = brain  # used only by agents/vision for drafting, never to run actions
        self.pending: PendingAction | None = None
        self.tasks = Tasks(cfg.db_path)
        self.agents = AgentCommands(self, self.tasks, web_search, web_fetch)
        self.home = SmartHomeCommands(self, ha)
        self.projects = ProjectCommands(self, github, changeguard)
        self.vision = VisionCommands(self, vision_runner) if vision_runner else VisionCommands(self)

    # ------------------------------------------------------------------ main entry
    def handle(self, utterance: str) -> Reply | None:
        """Return a Reply for a command, or None to send the text to the LLM."""
        text = clean(utterance)
        if not text:
            return Reply()

        if self.pending is not None:
            if self._is_new_request(text):
                pending, self.pending = self.pending, None
                self.audit.record(pending.action, "cancelled", answer="new request", **pending.detail)
                reply = self.handle(utterance)
                if reply is None:
                    return Reply("I've cancelled that.", chat=text)
                reply.text = f"I've cancelled that. {reply.text}".strip()
                return reply
            resolved = self._resolve_pending(text)
            if resolved is not None:
                return resolved
        elif re.fullmatch(r"(?:never ?mind|forget it|cancel|stop)", text, re.I):
            return Reply("Okay.")

        text = _REQUEST_PREFIX.sub("", text)
        low = text.lower()

        if re.fullmatch(r"(exit|quit|goodbye|good bye|bye|bye bye|shut ?down|shut down|power off)", low):
            return Reply("Shutting down. Goodbye.", end=True)
        if re.fullmatch(r"(go to sleep|stop listening|sleep|that'?s all|that is all|standby|stand by)", low):
            return Reply("Going to sleep. Say hey Jarvis when you need me.", sleep=True)
        if re.fullmatch(r"(help|what can you do|what are your commands|what can i say)", low):
            return Reply(HELP_TEXT)
        if re.fullmatch(r"(?:please )?(?:mute|turn off|disable) (?:the |my )?(?:mic|microphone)", low):
            return Reply("Microphone muted. Type unmute, or use the dashboard, to turn it back on.", mic="mute")
        if re.fullmatch(r"(?:please )?(?:unmute|turn on|enable) (?:the |my )?(?:mic|microphone)", low):
            return Reply("Microphone is on.", mic="unmute")
        if _TIME_Q.fullmatch(low):
            return Reply(time.strftime("It's %I:%M %p.").replace("It's 0", "It's "))
        if _DATE_Q.fullmatch(low):
            return Reply(time.strftime("Today is %A, %B %d.").replace(" 0", " "))

        for handler in (
            self._memory_commands,
            self.agents.handle,
            self._file_commands,
            self._terminal_commands,
            self.home.handle,
            self.projects.handle,
            self.vision.handle,
            self._app_and_web_commands,
        ):
            reply = handler(text, low)
            if reply is not None:
                return reply
        return None

    # ------------------------------------------------------------------ confirmations
    def _is_new_request(self, text: str) -> bool:
        """True when the words are clearly something else, not an attempt to say yes or no."""
        if time.monotonic() - self.pending.created > self.cfg.confirm_timeout_s:
            return False
        return len(text.split()) > 2 and interpret_reply(text, self.pending.risk) == "unclear" \
            and not re.match(r"(?:yes|yeah|yep|yup|confirm)\b", text, re.I)

    def _resolve_pending(self, text: str) -> Reply | None:
        pending = self.pending
        assert pending is not None
        self.pending = None
        if time.monotonic() - pending.created > self.cfg.confirm_timeout_s:
            self.audit.record(pending.action, "expired", **pending.detail)
            return None  # too old: treat as a brand-new command
        answer = interpret_reply(text, pending.risk)
        if answer == "yes":
            self.audit.record(pending.action, "confirmed", **pending.detail)
            return self._execute(pending)
        self.audit.record(pending.action, "cancelled", answer=answer, **pending.detail)
        if answer == "unclear" and pending.risk is Risk.EXPLICIT:
            return Reply("I need you to say yes, delete it, so I've cancelled that.")
        if answer == "unclear":
            return Reply("I didn't get a clear yes, so I've cancelled that.")
        return Reply("Okay, cancelled.")

    def _execute(self, pending: PendingAction) -> Reply:
        try:
            result = pending.execute()
        except ToolError as error:
            self.audit.record(pending.action, "refused", reason=str(error), **pending.detail)
            return Reply(str(error))
        except Exception as error:  # noqa: BLE001
            self.audit.record(pending.action, "error", reason=repr(error), **pending.detail)
            return Reply("Something went wrong while doing that.")
        self.audit.record(pending.action, "executed", **pending.detail)
        return result if isinstance(result, Reply) else Reply(result)

    def _ask(self, prompt: str, risk: Risk, execute, action: str, **detail) -> Reply:
        self.pending = PendingAction(prompt, risk, execute, action, detail)
        self.audit.record(action, "confirmation_requested", risk=risk.value, **detail)
        return Reply(prompt)

    def _auto(self, action: str, fn, **detail) -> Reply:
        """Run an automatic (low-risk) action, auditing the outcome."""
        try:
            result = fn()
        except ToolError as error:
            self.audit.record(action, "refused", reason=str(error), **detail)
            return Reply(str(error))
        except Exception as error:  # noqa: BLE001
            self.audit.record(action, "error", reason=repr(error), **detail)
            return Reply("Something went wrong while doing that.")
        self.audit.record(action, "executed", **detail)
        return result if isinstance(result, Reply) else Reply(result)

    # ------------------------------------------------------------------ memory (v0.3)
    def _memory_commands(self, text: str, low: str) -> Reply | None:
        m = re.match(r"^(?:please )?remember (?:for|in) (?:the |my )?project (.+?)(?: that|,|:) (.+)$", text, re.I)
        if m:
            return self._propose_memory(m.group(2), project=m.group(1))

        m = re.match(
            r"^(?:what did we (?:decide|say|discuss) about|what do you (?:remember|know) about|"
            r"do you remember(?: anything about)?|what do we know about) (.+)$", text, re.I)
        if m:
            found = self.memory.search(m.group(1), k=3)
            self.audit.record("memory_search", "executed", query=m.group(1), hits=len(found))
            if not found:
                return Reply("I don't have anything saved about that.")
            return Reply(" ".join(f"{i}. {f['text'].rstrip('. ')}." for i, f in enumerate(found, 1)))

        if re.fullmatch(
            r"(?:what do you (?:remember|know)(?: about me)?|(?:list|show|review|read)(?: me)?(?: all)?(?: my)? "
            r"(?:memories|memory|saved memories)|what have i told you to remember)", low):
            items = self.memory.list(limit=5)
            total = self.memory.count()
            self.audit.record("memory_list", "executed", total=total)
            if not items:
                return Reply("I don't have any saved memories yet. Say remember that, followed by the fact.")
            spoken = " ".join(f"Memory {i['id']}: {i['text'].rstrip('. ')}." for i in items)
            more = f" That's the latest five of {total}." if total > 5 else ""
            return Reply(f"You have {total} saved. {spoken}{more}")

        if re.fullmatch(r"(?:forget everything|delete all (?:my )?memories|clear (?:all )?(?:my )?memories|erase (?:all )?(?:my )?memories)", low):
            n = self.memory.count()
            if n == 0:
                return Reply("There's nothing to forget.")
            return self._ask(
                f"This will permanently erase all {n} memories. Say yes, delete everything, to confirm.",
                Risk.EXPLICIT, lambda: f"Done. I erased {self.memory.delete_all()} memories.",
                "memory_delete_all", count=n)

        m = re.match(r"^(?:change|update|edit) memory (?:number )?(\w+) to (.+)$", text, re.I)
        if m:
            mid, new_text = _num(m.group(1)), m.group(2)
            mem = self.memory.get(mid) if mid else None
            if not mem:
                return Reply("I can't find that memory number.")
            return self._ask(
                f"Change memory {mid} to: {new_text}. Is that right?", Risk.CONFIRM,
                lambda: "Updated." if self.memory.update(mid, new_text) else "That memory is gone.",
                "memory_update", id=mid)

        m = re.match(r"^forget (?:about |that |memory )?(?:number )?(.+)$", text, re.I)
        if m:
            target = m.group(1).strip()
            mid = _num(target)
            if mid is not None:
                mem = self.memory.get(mid)
                if not mem:
                    return Reply("I can't find that memory number.")
                return self._confirm_forget(mem)
            found = self.memory.search(target, k=3)
            if not found:
                return Reply("I don't have a memory matching that.")
            if len(found) == 1 or found[0]["text"].lower() == target.lower():
                return self._confirm_forget(found[0])
            listing = " ".join(f"Memory {f['id']}: {f['text']}." for f in found)
            return Reply(f"I found several. {listing} Say forget memory, then the number.")

        m = re.match(r"^(?:please )?remember (?:that )?(.+)$", text, re.I)
        if m:
            return self._propose_memory(m.group(1))
        return None

    def _propose_memory(self, fact: str, project: str | None = None) -> Reply:
        fact = fact.strip()
        label = f" for project {project}" if project else ""
        return self._ask(
            f"Should I save this to memory{label}: {fact}?",
            Risk.CONFIRM,
            lambda: f"Saved as memory {self.memory.add(fact, project)}.",
            "memory_add", project=project, chars=len(fact),
        )

    def _confirm_forget(self, mem: dict) -> Reply:
        return self._ask(
            f"Forget memory {mem['id']}: {mem['text']}? Say yes to delete it.",
            Risk.CONFIRM,
            lambda: "Forgotten." if self.memory.delete(mem["id"]) else "That memory is already gone.",
            "memory_delete", id=mem["id"],
        )

    # ------------------------------------------------------------------ files (v0.4)
    def _file_commands(self, text: str, low: str) -> Reply | None:
        # create a file (confirmation)
        m = re.match(
            r"^(?:please )?(?:create|make|write)(?: me)?(?: a| an)?(?: new)? (?:file|note|document|text file)"
            r"(?: called| named)? (\S+?)(?: (?:with|containing)(?: the)?(?: text| content| contents)? (.+))?$", text, re.I)
        if m:
            name, content = m.group(1), m.group(2) or ""
            try:
                fname = self.tools.safe_filename(name)
            except ToolError as error:
                return Reply(str(error))
            where = self.cfg.workspace_dir
            return self._ask(
                f"Create {fname} in {where.name}? Say yes to confirm.", Risk.CONFIRM,
                lambda: f"Created {self.tools.create_file(name, content).name}.",
                "create_file", file=fname)

        # delete a file (explicit confirmation, workspace only, moves to trash)
        m = re.match(r"^(?:please )?(?:delete|remove|trash) (?:the |my )?(?:file )?(.+)$", text, re.I)
        if m and not low.startswith(("delete memory", "delete all", "delete my memor")):
            target = m.group(1).strip()
            path = self.tools.find_workspace_file(target)
            if path is None:
                words = [w for w in target.lower().split() if w not in _FILLER]
                if len(words) > 2 and not re.search(r"\bfile\b|\.\w{1,5}$", text, re.I):
                    return None  # an ordinary sentence ("remove the noise from calls"), not a file
                self.audit.record("delete_file", "refused", reason="not in workspace", target=target)
                return Reply(
                    f"I can only delete files in my workspace folder, and I can't find {target} there.")
            def do_delete(path=path):
                self.tools.delete_file(path)
                return f"Moved {path.name} to the trash folder."
            return self._ask(
                f"Delete {path.name} from my workspace? Say yes, delete it, to confirm.",
                Risk.EXPLICIT, do_delete, "delete_file", file=path.name)

        # read / summarise a file (automatic, approved folders only)
        m = re.match(r"^(?:please )?(?:read|summari[sz]e|open and read)(?: me)?(?: the| my)?(?: file)? (.+)$", text, re.I)
        if m and re.search(r"\.\w{1,5}$|\bfile\b", text, re.I):
            return self._auto("read_file", lambda: self._read_and_explain(m.group(1)), query=m.group(1))

        # search inside files for text
        m = re.match(
            r"^(?:search|look|grep)(?: through)?(?: my| the)?(?: project| code| all)?(?: files| folders| code| documents)? "
            r"(?:for|containing) (.+)$", text, re.I)
        if m and re.search(r"\b(files?|folders?|code|project|documents?)\b", text.split(m.group(1))[0], re.I):
            query = m.group(1)

            def do_text_search():
                hits = self.tools.search_text(query)
                if not hits:
                    return f"I didn't find {query} in your approved folders."
                spoken = ". ".join(f"{p.name}, line {n}" for p, n, _ in hits[:3])
                return f"Found {len(hits)} match{'es' if len(hits) != 1 else ''}. {spoken}."
            return self._auto("search_text", do_text_search, query=query)

        # find files by name
        m = re.match(
            r"^(?:find|locate|search for|look for|where is|where's)(?: me)? (?:my |the |a |an )?"
            r"(.*(?:file|files|document|documents|report|folder|pdf|notes|spreadsheet|presentation|slides|\.\w{1,5}).*)$",
            text, re.I)
        if m:
            raw = m.group(1)
            latest = bool(re.search(r"\b(latest|newest|most recent|last|recent)\b", raw, re.I))
            query = re.sub(r"\b(latest|newest|most recent|last|recent|files?|documents?|folder)\b", " ", raw, flags=re.I)

            def do_find():
                hits = self.tools.find_files(query, latest=latest)
                if not hits:
                    return f"I couldn't find a file matching {query.strip()} in your approved folders."
                best = hits[0]
                extra = f" and {len(hits) - 1} more" if len(hits) > 1 else ""
                return f"I found {best.name} in {best.parent.name}{extra}."
            return self._auto("find_files", do_find, query=query.strip())
        return None

    def _read_and_explain(self, spoken_name: str) -> Reply:
        name = spoken_name.strip()
        hits = self.tools.find_files(name, limit=1)
        if not hits:
            raise ToolError(f"I couldn't find a file matching {name}.")
        content = self.tools.read_file(hits[0])
        return Reply(
            f"Reading {hits[0].name}.",
            llm_task=f"Summarise the file {hits[0].name} in two or three short spoken sentences.",
            llm_data=content,
        )

    # ------------------------------------------------------------------ terminal (v0.4)
    def _terminal_commands(self, text: str, low: str) -> Reply | None:
        if re.fullmatch(r"(?:please )?(?:run|execute|start)(?: all)?(?: of)?(?: the| my)?(?: unit| project)? ?tests?(?: suite)?|(?:please )?test (?:my |the )?project", low):
            return self._propose_command(self.tools.default_test_command(), is_test=True)

        m = re.match(r"^(?:please )?(?:run|execute)(?: the| a)?(?: terminal| shell)? ?command (.+)$", text, re.I)
        if m:
            return self._propose_command(m.group(1))
        m = re.match(r"^(?:please )?run (git .+|pytest.*|npm test|ls.*|pwd)$", text, re.I)
        if m:
            return self._propose_command(m.group(1))
        m = re.match(r"^(?:what(?:'s| is) )?(?:the )?git (status|log|diff|branch)(?: please)?$", text, re.I)
        if m:
            return self._propose_command(f"git {m.group(1).lower()}")
        return None

    def _propose_command(self, command: str, is_test: bool = False) -> Reply:
        try:
            self.tools.validate_command(command)  # refuse early, before asking
        except ToolError as error:
            self.audit.record("run_command", "refused", reason=str(error), command=command)
            return Reply(str(error))
        where = self.cfg.project_dir.name or str(self.cfg.project_dir)
        return self._ask(
            f"Run {command} in {where}? Say yes to confirm.", Risk.CONFIRM,
            lambda: self._run_and_report(command, is_test), "run_command", command=command)

    def _run_and_report(self, command: str, is_test: bool) -> Reply:
        result = self.tools.run_command(command)
        output = result.output
        lines = [l for l in output.splitlines() if l.strip()]
        if is_test:
            summary = lines[-1] if lines else ""
            if result.returncode == 0:
                return Reply(f"Tests passed. {summary}".strip())
            return Reply(
                "The tests failed. Let me take a look.",
                llm_task="These are test results with failures. Explain in two or three spoken sentences "
                         "what failed and the most likely cause.",
                llm_data=output)
        if result.returncode != 0 and not output:
            return Reply(f"The command failed with exit code {result.returncode}.")
        if len(output) <= 240 and len(lines) <= 4:
            status = "" if result.returncode == 0 else f"It exited with code {result.returncode}. "
            return Reply(f"{status}{output or 'Done, with no output.'}")
        return Reply(
            "Done. Let me summarise the output.",
            llm_task="Summarise this command output in two short spoken sentences.",
            llm_data=output)

    # ------------------------------------------------------------------ apps & web (v0.4)
    def _app_and_web_commands(self, text: str, low: str) -> Reply | None:
        m = re.match(r"^(?:please )?(?:go to|open|visit|launch|start)(?: up)?(?: the)?(?: website| site| url| page)? (\S+)$", text, re.I)
        if m and _DOMAIN.match(m.group(1)):
            return self._auto("open_url", lambda: f"Opening {self.tools.open_url(m.group(1))}.", url=m.group(1))

        m = re.match(r"^(?:please )?(open|launch|start|run)(?: up)?(?: the)?(?: app| application)? (.+)$", text, re.I)
        if m:
            verb = m.group(1).lower()
            spoken = re.sub(r"(?:,? (?:please|for me|now))+$", "", m.group(2), flags=re.I)
            if self.tools.resolve_app(spoken) is None:
                if re.search(r"\b(website|site|google|youtube)\b", spoken, re.I):
                    return None
                # Only "open/launch <short name>" is clearly an app. "Start a timer" or
                # "open source software is great" go to the chat model.
                words = [w for w in spoken.lower().split() if w not in _FILLER]
                if verb not in ("open", "launch") or len(words) > 2:
                    return None
            return self._auto("open_app", lambda: f"Opening {self.tools.open_app(spoken)}.", app=spoken)

        m = re.match(
            r"^(?:please )?(?:search|google|look up|browse)(?: for| up)?(?: the| on)?"
            r"(?: web| internet| online| google)?(?: for)? (.+)$", text, re.I)
        if m and not re.match(r"^(?:search|look)(?: through)? (?:my|the) (?:project|files|code|folders)", low):
            query = re.sub(r"^(?:for )", "", m.group(1)).strip()
            return self._auto("web_search", lambda: f"Searching the web for {self.tools.web_search(query)}.", query=query)
        return None
