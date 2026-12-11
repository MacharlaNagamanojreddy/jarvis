"""v0.8 voice commands: pull-request analysis, open PRs and project status."""

from __future__ import annotations

import re
import time

from .github import (ChangeGuardClient, GHError, GitHub, analyze_pr, age, build_report, merge_risk)
from .permissions import Reply, Risk


class ProjectCommands:
    def __init__(self, router, github: GitHub | None = None, changeguard: ChangeGuardClient | None = None):
        self.r = router
        self.gh = github or GitHub(router.cfg)
        self.cg = changeguard or ChangeGuardClient(router.cfg)

    @property
    def repos(self) -> dict[str, str]:
        return self.r.cfg.github_repos

    def _resolve_repo(self, spoken: str | None) -> tuple[str, str] | None:
        if not self.repos:
            return None
        if not spoken:
            alias = next(iter(self.repos))
            return alias, self.repos[alias]
        name = re.sub(r"[^a-z0-9 ]", " ", spoken.lower())
        name = re.sub(r"\b(the|my|repo|repository|project)\b", " ", name)
        name = re.sub(r"\s+", " ", name).strip()
        for alias, repo in self.repos.items():
            if name == alias or name == repo.split("/")[-1].lower().replace("-", " ").replace("_", " "):
                return alias, repo
        return None

    def _hint(self) -> Reply:
        return Reply("GitHub isn't set up yet. Add JARVIS_GITHUB_REPOS, and GITHUB_TOKEN for private repositories, "
                     "to the dot env file. The README explains how.")

    # ------------------------------------------------------------------ routing
    def handle(self, text: str, low: str) -> Reply | None:
        r = self.r
        m = re.match(r"^(?:please )?(?:analy[sz]e|review|check|look at|summari[sz]e|audit)(?: my| the)?"
                     r"(?P<latest> latest| newest| last| most recent)? (?:pull request|pr)s?(?: (?:number |#)?(?P<n>\d+))?"
                     r"(?: (?:in|on|for|of) (?P<repo>.+))?$", text, re.I)
        if m:
            if not self.repos:
                return self._hint()
            target = self._resolve_repo(m.group("repo"))
            if target is None:
                return Reply(f"{m.group('repo')} isn't one of my approved repositories. I know: {', '.join(self.repos)}.")
            number = int(m.group("n")) if m.group("n") else None
            return Reply(f"Analysing {'pull request ' + str(number) if number else 'the latest pull request'} "
                         f"in {target[0]}.", then=lambda: self._analyse(*target, number))

        m = re.match(r"^(?:please )?(?:list|show|what are|which are|what)(?: me)?(?: my| the)?(?: open)? "
                     r"(?:pull requests|prs)(?: are open| do i have| are there)?(?: (?:in|on|for|of) (?P<repo>.+))?$", text, re.I)
        if m:
            if not self.repos:
                return self._hint()
            target = self._resolve_repo(m.group("repo"))
            if target is None:
                return Reply(f"{m.group('repo')} isn't one of my approved repositories.")
            return r._auto("github_list_prs", lambda: self._list_prs(*target), repo=target[1])

        m = (re.match(r"^(?:please )?(?:what(?:'s| is) the )?(?:project )?status(?: of| for| on)?(?: (?P<repo>.+))?$", text, re.I)
             or re.match(r"^(?:how(?:'s| is)|what(?:'s| is) new (?:in|with)|what changed (?:recently )?in) (?P<repo>.+?)(?: going)?$", text, re.I))
        if m:
            target = self._resolve_repo(m.group("repo")) if m.group("repo") else (self._resolve_repo(None) if self.repos else None)
            if target is None:
                return self._hint() if not self.repos and re.match(r"^(?:please )?(?:what(?:'s| is) the )?project status", text, re.I) else None
            return r._auto("github_status", lambda: self._status(*target), repo=target[1])
        return None

    # ------------------------------------------------------------------ actions
    def _pick_pr(self, repo: str, number: int | None) -> dict:
        if number is not None:
            return self.gh.pull(repo, number)
        prs = self.gh.pulls(repo, state="open", n=30)
        user = self.r.cfg.github_user.lower()
        if user:
            mine = [p for p in prs if (p.get("user") or {}).get("login", "").lower() == user]
            prs = mine or prs
        if not prs:
            prs = self.gh.pulls(repo, state="all", n=1)
        if not prs:
            raise GHError("There are no pull requests in that repository.")
        return prs[0]

    def _analyse(self, alias: str, repo: str, number: int | None) -> Reply:
        r = self.r
        try:
            pr = self._pick_pr(repo, number)
            files = self.gh.files(repo, pr["number"])
            ci = self.gh.ci_state(repo, (pr.get("head") or {}).get("sha", ""))
            a = analyze_pr(pr, files, ci)
            cg, cg_note = None, ""
            if self.cg.configured:
                try:
                    cg = self.cg.analyze(repo, pr["number"], pr.get("html_url", ""))
                    a["risk"] = merge_risk(a["risk"], cg.get("risk"))
                except GHError:
                    cg_note = " ChangeGuard wasn't reachable, so I used my built-in checks only."
        except GHError as error:
            r.audit.record("github_analyze", "refused", repo=repo, reason=str(error))
            return Reply(str(error))
        except Exception as error:  # noqa: BLE001
            r.audit.record("github_analyze", "error", repo=repo, reason=repr(error)[:200])
            return Reply("Something went wrong while analysing that pull request.")
        r.audit.record("github_analyze", "executed", repo=repo, pr=pr["number"], risk=a["risk"],
                       files=a["files"], ci=ci, changeguard=bool(cg))
        spoken = [f"Pull request {pr['number']} in {alias}, {pr.get('title', '').rstrip('. ')}.",
                  f"{a['risk'].capitalize()} risk.",
                  f"{a['files']} file{'s' if a['files'] != 1 else ''}, {a['additions'] + a['deletions']} lines changed."]
        spoken.append({"passing": "CI is passing.", "failing": "CI is failing.", "pending": "CI is still running.",
                       "none": "There is no CI result."}[ci])
        if a["flags"]:
            spoken.append("Watch out: " + "; ".join(f for f in a["flags"] if not f.startswith("CI")) + "." if
                          any(not f.startswith("CI") for f in a["flags"]) else "")
        if cg and cg.get("summary"):
            spoken.append(f"ChangeGuard says: {cg['summary']}")
        text = " ".join(s for s in spoken if s) + cg_note
        report = build_report(repo, pr, a, cg)
        info = "\n".join([f"Title: {pr.get('title', '')}", f"Description: {(pr.get('body') or '')[:1200]}",
                          "Files: " + ", ".join(f.get("filename", "") for f in files[:25])])

        report_name = "pr_%s_%s" % (alias, pr["number"])

        def after() -> Reply:
            return r._ask(
                "Want me to save the full report to my workspace? Say yes to confirm.", Risk.CONFIRM,
                lambda: "Saved %s in the reports folder." % r.tools.save_report(report_name, report).name,
                "save_report", repo=repo, pr=pr["number"])
        return Reply(text, llm_task="In one short spoken sentence, say what this pull request changes.",
                     llm_data=info, then=after)

    def _list_prs(self, alias: str, repo: str) -> str:
        prs = self.gh.pulls(repo, state="open", n=30)
        if not prs:
            return f"There are no open pull requests in {alias}."
        bits = [f"#{p['number']} {p.get('title', '').rstrip('. ')}, {age(p.get('created_at', ''))}" for p in prs[:4]]
        more = f" And {len(prs) - 4} more." if len(prs) > 4 else ""
        return f"{len(prs)} open pull request{'s' if len(prs) != 1 else ''} in {alias}. " + ". ".join(bits) + "." + more

    def _status(self, alias: str, repo: str) -> str:
        prs = self.gh.pulls(repo, state="open", n=30)
        commits = self.gh.commits(repo, n=3)
        parts = [f"{alias}: {len(prs)} open pull request{'s' if len(prs) != 1 else ''}."]
        if prs:
            oldest = min(prs, key=lambda p: p.get("created_at", ""))
            parts.append(f"The oldest, number {oldest['number']}, is {age(oldest.get('created_at', ''))}.")
            sha = (prs[0].get("head") or {}).get("sha", "")
            if sha:
                parts.append({"passing": "The newest one has passing CI.", "failing": "The newest one has failing CI.",
                              "pending": "The newest one's CI is still running.", "none": ""}[self.gh.ci_state(repo, sha)])
        if commits:
            subjects = [((c.get("commit") or {}).get("message") or "").splitlines()[0][:80] for c in commits]
            parts.append("Latest commits: " + "; ".join(s for s in subjects if s) + ".")
        return " ".join(p for p in parts if p)
