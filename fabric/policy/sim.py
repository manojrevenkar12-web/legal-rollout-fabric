"""A simulated policy: scripted legal agents whose every decision succeeds with a probability set by skill.

The agents act only on what the tools return: they parse search hits, read clauses and do their date arithmetic
through the sandboxed calc tool. What the simulation adds is fallibility. At each decision point the agent
draws a keyed number and gets the decision right if it falls below sigmoid(skill + ease - difficulty). Skill is
read per turn, so an episode that spans a weight update is played by two versions of the policy, as it is with
in-flight weight updates on real rollout workers.
"""
from __future__ import annotations

import datetime as dt
import math
import re
from dataclasses import dataclass
from typing import Callable, Generator

from ..keyed import lognormal, u
from ..envs.tasks import PLAYBOOK_CAP_MONTHS, Task

EASE = {"plan": 2.2, "judge": 2.6, "calc": 1.6}
_HIT = re.compile(r"^(AGR-\d+-\d+) §(\d+):", re.M)
_DATE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")


@dataclass
class Ctx:
    seed: int
    prompt: int
    sample: int
    task: Task
    skill_at: Callable[[int], float]     # turn -> skill of the policy version generating that turn
    turn: int = 0

    def ok(self, kind: str, *extra: object) -> bool:
        diff = 0.025 * self.task.room_docs
        p = 1 / (1 + math.exp(-(self.skill_at(self.turn) + EASE[kind] - diff)))
        return u(self.seed, self.prompt, self.sample, self.turn, kind, *extra) < p

    def out_tokens(self, action: dict) -> int:
        base = 260 if action["tool"] != "submit" else 420
        return int(lognormal(base, 0.7, self.seed, self.prompt, self.sample, self.turn, "tok"))


Agent = Generator[dict, str, None]


def agent_for(task: Task, ctx: Ctx) -> Agent:
    return {"coc_consent": _coc, "notice_deadline": _notice, "cap_review": _cap, "chronology": _chron}[task.kind](task, ctx)


def _pages(query: str, ctx: Ctx) -> Generator[dict, str, list[tuple[str, int]]]:
    hits, page = [], 0
    while True:
        obs = yield {"tool": "search", "query": query, "page": page}
        found = [(d, int(n)) for d, n in _HIT.findall(obs)]
        if not found:
            return hits
        hits += found
        page += 1
        if not ctx.ok("plan", "page", query):   # gives up paging too early
            return hits


def _find_heading(doc: str, heading: str, ctx: Ctx) -> Generator[dict, str, str]:
    for n in range(2, 12):
        obs = yield {"tool": "open", "doc": doc, "para": n}
        if obs.startswith("error"):
            return ""
        if f" {heading}:" in obs.split("\n")[0]:
            return obs
    return ""


def _coc(task: Task, ctx: Ctx) -> Agent:
    hits: list[tuple[str, int]] = []
    for q in ("change of control", "voting shares", "operation of law"):
        if ctx.ok("plan", "query", q) or q == "change of control":
            hits += yield from _pages(q, ctx)
    answer = []
    for doc, n in dict.fromkeys(hits):
        obs = yield {"tool": "open", "doc": doc, "para": n}
        needs = ("consent" in obs or "approval" in obs) and "No consent is required" not in obs
        if needs != (not ctx.ok("judge", doc)):
            answer.append([doc, n])
    yield {"tool": "submit", "answer": answer}


def _date(text: str) -> dt.date:
    y, m, d = map(int, _DATE.search(text).groups())
    return dt.date(y, m, d)


def _notice(task: Task, ctx: Ctx) -> Agent:
    term = yield from _find_heading(task.target, "Term", ctx)
    if not term:
        yield {"tool": "submit", "answer": ""}
        return
    eff = _date(term)
    months = int(re.search(r"continues for (\d+) months", term).group(1))
    notice = int(re.search(r"not less than (\d+) days", term).group(1))
    end_s = yield {"tool": "calc", "expr": f"add_months(date({eff.year}, {eff.month}, {eff.day}), {months})"}
    end = _date(end_s)
    as_of = dt.date(2026, 12, 11)
    while end <= as_of and ctx.ok("calc", "renew", end.isoformat()):     # forgetting the renewal is the classic slip
        end = _date((yield {"tool": "calc", "expr": f"add_months(date({end.year}, {end.month}, {end.day}), 12)"}))
    days = notice if ctx.ok("calc", "notice") else notice + 1
    res = yield {"tool": "calc", "expr": f"date({end.year}, {end.month}, {end.day}) - days({days})"}
    yield {"tool": "submit", "answer": res.strip()}


def _cap(task: Task, ctx: Ctx) -> Agent:
    hits = yield from _pages("aggregate liability", ctx)
    short = []
    for doc, n in dict.fromkeys(hits):
        obs = yield {"tool": "open", "doc": doc, "para": n}
        m = re.search(r"in the (\d+) months", obs)
        if m:
            verdict = int(m.group(1)) < PLAYBOOK_CAP_MONTHS
        else:
            amount = int(re.search(r"EUR ([\d,]+)", obs).group(1).replace(",", ""))
            fees = yield from _find_heading(doc, "Fees", ctx)
            fee = int(re.search(r"EUR ([\d,]+)", fees).group(1).replace(",", "")) if fees else 0
            verdict = amount < fee
        if verdict != (not ctx.ok("judge", doc)):
            short.append(doc)
    yield {"tool": "submit", "answer": short}


def _chron(task: Task, ctx: Ctx) -> Agent:
    listing = yield {"tool": "list_documents"}
    docs = re.findall(r"^(AGR-\d+-\d+):", listing, re.M)
    found = []
    for doc in docs:
        if not ctx.ok("plan", "doc", doc):
            continue
        parties = yield {"tool": "open", "doc": doc, "para": 1}
        if task.target in parties:
            term = yield from _find_heading(doc, "Term", ctx)
            if term:
                found.append((_date(term), doc))
    found.sort()
    order = [d for _, d in found]
    for i in range(len(order) - 1):
        if not ctx.ok("judge", "order", i):
            order[i], order[i + 1] = order[i + 1], order[i]
    yield {"tool": "submit", "answer": order}


def play(task: Task, ctx: Ctx, env) -> list[tuple[dict, str, int]]:
    """Run a whole episode without a cluster: (action, observation, output tokens) per turn. Used by evals and tests."""
    agent = agent_for(task, ctx)
    out = []
    action = next(agent)
    while True:
        tok = ctx.out_tokens(action)
        obs = env.step(action)
        out.append((action, obs, tok))
        ctx.turn += 1
        if env.done:
            return out
        try:
            action = agent.send(obs)
        except StopIteration:
            return out
