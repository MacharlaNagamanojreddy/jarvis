"""v0.5 agents: planning, research, coding help and a task list.

Agents never touch your computer on their own. Anything that writes files goes through the
same confirmation step as every other command, and their results are checked before they are
reported (syntax checks, source counts) with a limited number of repair attempts.
"""

from __future__ import annotations

import ast
import json
import re
import time
from urllib.parse import urlparse

from .permissions import Reply, Risk
from .tools import ToolError
from . import prices, web

CODE_SYSTEM = (
    "You are a careful senior engineer. You write small, correct, readable projects using the "
    "standard library where possible. You output files only, never explanations."
)
FILE_RE = re.compile(r"###\s*FILE:\s*([^\s`]+)\s*\n```[\w+-]*\n(.*?)\n```", re.S)
_DEV_WORDS = (r"app|application|script|program|api|server|website|web ?page|cli|tool|bot|class|"
              r"function|module|project|game|calculator|scraper|backend|frontend|service")
_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
        "nine": 9, "ten": 10, "to": 2, "for": 4}


def _num(s: str) -> int | None:
    s = s.strip().lower()
    return int(s) if s.isdigit() else _NUM.get(s)


def parse_files(text: str) -> dict[str, str]:
    return {name: code for name, code in FILE_RE.findall(text)}


def check_file(name: str, content: str) -> str | None:
    """Return an error message if the file is invalid, else None. Never executes anything."""
    if name.endswith(".py"):
        try:
            ast.parse(content)
        except SyntaxError as e:
            return f"SyntaxError on line {e.lineno}: {e.msg}"
    elif name.endswith(".json"):
        try:
            json.loads(content)
        except ValueError as e:
            return f"Invalid JSON: {e}"
    elif not content.strip():
        return "The file is empty."
    return None


class AgentCommands:
    def __init__(self, router, tasks, web_search=None, web_fetch=None):
        self.r = router
        self.tasks = tasks
        self.web_search = web_search or (lambda q: web.search_web(q, router.cfg))
        self.web_fetch = web_fetch or (lambda u: web.fetch_text(u, router.cfg))

    @property
    def brain(self):
        return self.r.brain

    # ------------------------------------------------------------------ routing
    def handle(self, text: str, low: str) -> Reply | None:
        for fn in (self._tasks, self._plan, self._research, self._develop):
            reply = fn(text, low)
            if reply is not None:
                return reply
        return None

    def _need_brain(self) -> Reply | None:
        return None if self.brain else Reply("My language model isn't connected, so I can't do that.")

    # ------------------------------------------------------------------ tasks (productivity)
    def _tasks(self, text: str, low: str) -> Reply | None:
        r = self.r
        m = (re.match(r"^(?:please )?(?:add|create|make)(?: a| an)? (?:new )?(?:task|todo|to-do)(?: to| for| called| named|:)? (.+)$", text, re.I)
             or re.match(r"^(?:please )?remind me to (.+)$", text, re.I)
             or re.match(r"^(?:please )?add (.+) to my (?:tasks?|to-?do(?: list)?)$", text, re.I))
        if m:
            item = m.group(1).strip()
            return r._auto("task_add", lambda: f"Added task {self.tasks.add(item)}: {item}.", chars=len(item))

        if re.fullmatch(
            r"(?:what(?:'s| is| are) (?:on )?my (?:pending |open |current )?(?:tasks|to-?dos?|to-?do list)|"
            r"(?:list|show)(?: me)?(?: my)?(?: pending| open)? (?:tasks|to-?dos?)|what do i (?:still )?(?:need|have) to do|"
            r"what(?:'s| is) on my to-?do list)", low):
            def listing():
                items = self.tasks.open_tasks(limit=6)
                if not items:
                    return "You have no pending tasks."
                total = len(self.tasks.open_tasks(limit=500))
                spoken = " ".join(f"Task {t['id']}: {t['text'].rstrip('. ')}." for t in items)
                return f"You have {total} pending. {spoken}"
            return r._auto("task_list", listing)

        m = re.match(r"^(?:complete|finish|check off|mark(?: off)?) task (?:number )?(\w+?)(?: (?:as )?(?:done|complete|completed|finished))?$", text, re.I)
        if m:
            tid = _num(m.group(1))
            if tid is None or not self.tasks.get(tid):
                return Reply("I can't find that task number.")
            return r._auto("task_complete", lambda: (
                f"Marked task {tid} as done." if self.tasks.complete(tid) else "That task was already done."), id=tid)

        m = re.match(r"^(?:delete|remove) task (?:number )?(\w+)$", text, re.I)
        if m:
            tid = _num(m.group(1))
            task = self.tasks.get(tid) if tid else None
            if not task:
                return Reply("I can't find that task number.")
            return r._ask(f"Delete task {tid}: {task['text']}? Say yes to confirm.", Risk.CONFIRM,
                          lambda: "Deleted." if self.tasks.delete(tid) else "It's already gone.",
                          "task_delete", id=tid)
        return None

    # ------------------------------------------------------------------ planning
    def _plan(self, text: str, low: str) -> Reply | None:
        m = (re.match(r"^(?:please )?(?:make|create|give me|write|draw up|come up with)(?: me)?(?: a| an)? (?:step[- ]by[- ]step )?plan (?:to|for|on|about) (.+)$", text, re.I)
             or re.match(r"^(?:please )?plan (?:out )?(?:how to |for )?(.+)$", text, re.I)
             or re.match(r"^(?:please )?break (?:down )?(.+?) (?:in)?to steps$", text, re.I))
        if not m:
            return None
        if (miss := self._need_brain()):
            return miss
        goal = m.group(1).strip()
        return Reply(f"Planning {goal}.", then=lambda: self._run_plan(goal))

    def _run_plan(self, goal: str) -> Reply:
        r = self.r
        try:
            raw = self.brain.complete(
                f'Goal: "{goal}"\nBreak this goal into 3 to 6 concrete, ordered steps. One short sentence '
                "per step, numbered like '1. ...'. Output only the numbered list.",
                system="You are a practical planner. Be specific and brief.", max_tokens=400)
        except Exception as error:  # noqa: BLE001
            r.audit.record("plan", "error", reason=repr(error))
            return Reply("I couldn't reach my language model to make that plan.")
        steps = [re.sub(r"\*+", "", s).strip() for s in re.findall(r"^\s*\d+[.)]\s*(.+)$", raw, re.M)][:6]
        steps = [s for s in steps if 3 <= len(s) <= 200]
        if len(steps) < 2:  # result check: a plan needs several real steps
            r.audit.record("plan", "failed_check", steps=len(steps))
            return Reply("I couldn't come up with a clear plan. Try describing the goal a bit more.")
        r.audit.record("plan", "executed", steps=len(steps))
        spoken = " ".join(f"Step {i}: {s.rstrip('.')}." for i, s in enumerate(steps, 1))

        def save():
            ids = [self.tasks.add(f"{goal}: {s}") for s in steps]
            return f"Added {len(ids)} tasks."
        reply = r._ask(f"{spoken} Want me to add these {len(steps)} steps to your task list?",
                       Risk.CONFIRM, save, "task_add_plan", steps=len(steps))
        return reply

    # ------------------------------------------------------------------ research
    def _research(self, text: str, low: str) -> Reply | None:
        m = re.match(r"^(?:please )?(?:research|investigate|dig into|look into|find out(?: more)?(?: about)?|"
                     r"do (?:some )?research (?:on|about)) (.+)$", text, re.I)
        if not m:
            return self._live_question(text, low)
        if (miss := self._need_brain()):
            return miss
        topic = m.group(1).strip()
        return Reply(f"Researching {topic}. This can take a minute.", then=lambda: self._run_research(topic))

    # Things a small local model can't know. These always go to the web, never to the model's memory.
    LIVE_STRONG = re.compile(
        r"\b(prices?|pricing|how much (?:is|does|do|are|would|will)|release date|launch date|when (?:is|was|does|will) .{0,40}"
        r"(?:releas|launch|come out)|weather|forecast|exchange rate|stock price|share price|news|specs|specifications)\b", re.I)
    LIVE_RE = re.compile(
        r"^(?:please |hey |ok |so )*(?:what(?:'s| is| are| was)|how much|how many|when(?:'s| is| was| does| did)|"
        r"who(?:'s| is| won| wins)|where(?:'s| is| can i)|tell me|do you know|can you tell me|any)\b.*"
        r"\b(costs?|released|launch|score|scores|latest|newest|current|currently|today|tonight|tomorrow|this week|"
        r"stock|shares?|review|reviews|worth|trending|rank(?:ing)?|champion)\b", re.I)
    FOLLOW_RE = re.compile(
        r"\b(?:check|try|search|look|verify|google|find|do it|run it)\b.{0,12}\b(?:again|once more)\b|double.?check|"
        r"\bthat'?s (?:wrong|not right|incorrect|not correct)\b|\b(?:wrong|incorrect)\b|"
        r"\b(?:in|for|from) (?:the )?(?:india|indian|american|us|usa|uk|european|australian|canadian|dubai|uae)\b|"
        r"\b(?:what|how) about\b|\b(?:in|on|from|via|using) (?:the )?(?:web|internet|net|google|online)\b|"
        r"\b(?:search|check|look)(?: it| that| this)?(?: up)? (?:online|on the web|on the internet)\b|^(?:online|the web|web)\.?$", re.I)
    REGION_RE = re.compile(r"\b(india|indian|american|usa|us|uk|european|australian|canadian|dubai|uae)\b", re.I)

    live_topic: tuple[str, float] | None = None

    def _live_question(self, text: str, low: str) -> Reply | None:
        """Prices, news, weather and specs can't come from a small local model's memory, so go to the web
        (and say so) instead of letting it guess. Follow-ups like "check again" repeat the search."""
        if re.search(r"\b(my|our)\s+(tasks?|memor\w*|files?|projects?|pull requests?|prs?|devices?|lights?)\b", low):
            return None
        topic = None
        recent = self.live_topic and time.monotonic() - self.live_topic[1] < 900
        # a message that names a product of its own is a new question, even if it also says "in india"
        regions = {"india", "indian", "usa", "us", "uk", "american", "european", "australian", "canadian", "dubai", "uae",
                   "again", "wrong", "incorrect", "check", "search", "web", "online", "internet", "google", "same",
                   "tell", "market", "find", "look", "try", "once", "more", "double", "no", "that", "thats", "right", "correct"}
        own = [w for w in prices.product_tokens(text) if w not in regions]
        prev = set(prices.product_tokens(self.live_topic[0])) if recent else set()
        new_product = bool(own) and not set(own) <= prev
        if recent and not new_product and (self.FOLLOW_RE.search(text) or len(text.split()) <= 3 and re.search(r"market|india|usa|online|web|price|cost|rupees|dollars", low)):
            region = self.REGION_RE.search(text)
            topic = self.live_topic[0] + (f" in {region.group(1)}" if region else "")
        elif self.LIVE_STRONG.search(text) or self.LIVE_RE.match(text):
            if self.r.memory.search(text, k=1):  # something you told me before: let the chat model use it
                return None
            topic = text
        if topic is None:
            return None
        if (miss := self._need_brain()):
            return miss
        base = self.live_topic[0] if recent and topic.startswith(self.live_topic[0]) else topic
        self.live_topic = (base, time.monotonic())
        return Reply("That needs live information, which my built-in model doesn't have. Let me check the web.",
                     then=lambda: self._run_research(topic))

    def _run_research(self, topic: str) -> Reply:
        r = self.r
        is_price = bool(prices.PRICE_Q.search(topic))
        query = prices.build_query(topic) if is_price else topic
        try:
            results = self.web_search(query)
        except web.WebError as error:
            r.audit.record("research", "refused", reason=str(error), topic=topic)
            return Reply(f"I couldn't look that up. {error}")
        results = [h for h in results if h.get("url")]
        # one result per website, so "3 sources" are three different sites
        seen_hosts, unique = set(), []
        for hit in results:
            host = (urlparse(hit["url"]).hostname or "unknown").removeprefix("www.")
            if host not in seen_hosts:
                seen_hosts.add(host)
                unique.append((host, hit))
        if is_price:
            return self._price_answer(topic, query, unique)
        sources, notes, links = [], [], []
        for host, hit in unique:
            if len(sources) >= r.cfg.research_max_sources:
                break
            try:
                title, body = self.web_fetch(hit["url"])
            except web.WebError:
                body, title = "", hit["title"]
            body = body[:1800] if len(body) > 200 else (hit.get("snippet") or body)
            if len(body) < 40:
                continue
            sources.append(host)
            links.append((host, hit["url"]))
            notes.append(f"[{len(sources)}] {host} - {title or hit['title']}\n{body}")
        r.audit.record("research", "executed", topic=topic, sources=len(sources), hosts=sources)
        if not sources:
            return Reply(f"I couldn't look that up: nothing usable came back for {topic}. I won't guess. "
                         "Check your internet connection and ask me to check again.")
        caution = " I only found one source, so treat this with caution." if len(sources) == 1 else ""
        return Reply(
            f"I read {len(sources)} source{'s' if len(sources) != 1 else ''}: {', '.join(sources)}.{caution}",
            llm_task=(f'Using only the numbered sources below, answer in three or four short spoken sentences: "{topic}". '
                      "Mention a source number only if sources disagree. If they don't contain the answer, say so."),
            llm_data="\n\n".join(notes), llm_max_chars=6000, sources=links)

    def _price_answer(self, topic: str, query: str, unique: list) -> Reply:
        """Prices are read straight off web pages and spoken with their website. No model is asked for a number."""
        r = self.r
        currency = prices.wants_currency(topic)
        tokens = prices.product_tokens(query.replace(" price", " ", 1))
        found, looked = [], []
        for host, hit in unique[:7]:
            looked.append(host)
            hits = prices.extract_prices(f"{hit.get('title', '')}. {hit.get('snippet', '')}", tokens, currency)
            if not hits:
                try:
                    _, body = self.web_fetch(hit["url"])
                    hits = prices.extract_prices(body, tokens, currency)
                except web.WebError:
                    hits = []
            if hits:
                found.append((host, {**hits[0], "url": hit["url"]}))
            if len(found) >= 3:
                break
        keep = prices.drop_outliers([p["value"] for _, p in found])
        found = [(h, p) for h, p in found if p["value"] in keep]
        r.audit.record("research", "executed", topic=topic, kind="price", sources=len(found), hosts=looked[:7])
        if not found:
            if not looked:
                return Reply("I couldn't look that up: the web search returned nothing. I won't guess a price. "
                             "Check your internet connection, or add a free search key (see the README), and ask again.")
            return Reply(f"I searched the web and looked at {', '.join(looked[:4])}, but none of them showed a price for "
                         f"{query.replace(' price', '', 1)}. It may not be on sale yet. I won't guess one.")
        parts = [f"{p['price']} on {host}" for host, p in found]
        values = {p["value"] for _, p in found}
        note = " These differ, so check the shop before you buy." if len(values) > 1 else ""
        return Reply(f"I found {len(found)} price{'s' if len(found) != 1 else ''}: {'; '.join(parts)}.{note} "
                     "Prices change, so treat this as a guide.", sources=[(h, p["url"]) for h, p in found])

    # ------------------------------------------------------------------ coding help
    def _develop(self, text: str, low: str) -> Reply | None:
        m = re.match(r"^(?:please )?(?:create|build|make|write|generate|code)(?: me)?(?: a| an)?(?: new| simple| small| basic| quick)* (.+)$", text, re.I)
        if not m:
            return None
        spec = m.group(1).strip()
        if re.match(r"(?:text )?(?:file|note|document|plan)\b", spec, re.I) or not re.search(rf"\b(?:{_DEV_WORDS})\b", spec, re.I):
            return None
        if (miss := self._need_brain()):
            return miss
        return Reply(f"Drafting {spec}. This can take a minute.", then=lambda: self._run_develop(spec))

    def _run_develop(self, spec: str) -> Reply:
        r, tools = self.r, self.r.tools
        model = r.cfg.code_model
        try:
            slug = tools.safe_project_name(" ".join(re.findall(r"[A-Za-z0-9]+", spec)[:4]))
            raw = self.brain.complete(
                f'Write a small, working project for this request: "{spec}".\n'
                "Rules: at most 4 files, each under 150 lines, flat folder, Python unless asked otherwise. "
                "Include a README.md with run instructions. Output ONLY files, each exactly like:\n"
                "### FILE: main.py\n```python\n<code>\n```", system=CODE_SYSTEM, model=model, max_tokens=2500)
            files = {}
            for name, code in parse_files(raw).items():
                try:
                    files[tools.validate_project_file(name)] = code
                except ToolError:
                    continue
            files = dict(list(files.items())[:6])
            # result check + failure recovery: validate, ask the model to fix what is broken
            problems = {}
            for attempt in range(3):
                problems = {n: e for n, c in files.items() if (e := check_file(n, c))}
                if not problems or attempt == 2:
                    break
                for name, err in problems.items():
                    fixed = self.brain.complete(
                        f"This file from the project \"{spec}\" has a problem: {err}\n\n### FILE: {name}\n```\n{files[name]}\n```\n"
                        f"Return the corrected complete file in exactly the same format.",
                        system=CODE_SYSTEM, model=model, max_tokens=2000)
                    files.update({n: c for n, c in parse_files(fixed).items() if n == name})
        except ToolError as error:
            return Reply(str(error))
        except Exception as error:  # noqa: BLE001
            r.audit.record("develop", "error", reason=repr(error))
            return Reply("I couldn't reach my language model to draft that.")
        if not files:
            r.audit.record("develop", "failed_check", reason="no files")
            return Reply("I couldn't produce usable files for that. Try describing it more simply.")
        if problems:
            r.audit.record("develop", "failed_check", problems=list(problems))
            return Reply(f"My draft still had errors in {', '.join(problems)}, so I haven't saved anything. "
                         "Try asking again with a simpler description.")
        names = ", ".join(files)
        r.audit.record("develop", "drafted", project=slug, files=list(files))
        return r._ask(
            f"I drafted {len(files)} file{'s' if len(files) != 1 else ''}: {names}. They passed my syntax checks, "
            f"but I haven't run them. Create them in the workspace folder {slug}? Say yes to confirm.",
            Risk.CONFIRM,
            lambda: f"Created {len(files)} files in {tools.create_project(slug, files).name}. "
                    "Open the workspace folder to look at them.",
            "create_project", project=slug, files=list(files))
