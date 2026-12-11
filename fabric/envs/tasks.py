"""Legal tasks over a data room, with their graders. A task is a pure function of (task_seed, kind)."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

from ..keyed import pick, randint, u
from .corpus import DataRoom, build_room, current_term_end

KINDS = ("coc_consent", "notice_deadline", "cap_review", "chronology")
PLAYBOOK_CAP_MONTHS = 12


@dataclass(frozen=True)
class Task:
    id: str
    kind: str
    room_seed: int
    room_docs: int
    prompt: str
    target: str = ""          # a document id or counterparty the task is about, if any


def make_task(task_seed: int, mix: dict[str, float], docs: tuple[int, int, float], pool: int = 0, rooms: int = 40) -> Task:
    """A task over one of `rooms` data rooms in `pool`. Rooms repeat across tasks, so their prompts share a prefix.

    docs = (min, max, tail): room sizes are long-tailed, and the room size sets the horizon."""
    r = u(task_seed, "kind")
    acc, kind = 0.0, KINDS[-1]
    for k in KINDS:
        acc += mix.get(k, 0.0)
        if r < acc:
            kind = k
            break
    lo, hi, tail = docs
    room_seed = pool * 1000 + randint(1, rooms, task_seed, "room")
    n = lo + int((hi - lo) * (u(room_seed, "size") ** tail))
    room = get_room(room_seed, n)
    target = ""
    if kind == "notice_deadline":
        target = pick(room.docs, task_seed, "doc").id
        prompt = f"For {target}, what is the last day {room.customer} can serve notice so that it does not renew? Answer as YYYY-MM-DD."
    elif kind == "coc_consent":
        prompt = "List every agreement under which a change of control of the Customer needs the counterparty's consent. Cite the clause."
    elif kind == "cap_review":
        prompt = (f"Our playbook requires each liability cap to be at least {PLAYBOOK_CAP_MONTHS} months' fees. List every agreement "
                  "whose cap falls short; an unlimited liability is fine.")
    else:
        target = pick(sorted({d.counterparty for d in room.docs}), task_seed, "cp")
        prompt = f"List every agreement with {target}, oldest first by effective date."
    return Task(id=f"T{task_seed}", kind=kind, room_seed=room_seed, room_docs=n, prompt=prompt, target=target)


_ROOMS: dict[tuple[int, int], DataRoom] = {}


def get_room(room_seed: int, n: int) -> DataRoom:
    key = (room_seed, n)
    if key not in _ROOMS:
        if len(_ROOMS) > 4000:
            _ROOMS.clear()
        _ROOMS[key] = build_room(room_seed, n)
    return _ROOMS[key]


def truth(task: Task) -> object:
    room = get_room(task.room_seed, task.room_docs)
    if task.kind == "coc_consent":
        return {(d.id, next(p.n for p in d.paras if p.heading == "Change of control")) for d in room.docs if d.coc == "consent"}
    if task.kind == "notice_deadline":
        d = room.doc(task.target)
        return (current_term_end(d, room.as_of) - dt.timedelta(days=d.notice_days)).isoformat()
    if task.kind == "cap_review":
        return {d.id for d in room.docs if short_cap(d)}
    docs = sorted((d for d in room.docs if d.counterparty == task.target), key=lambda d: (d.effective, d.id))
    return [d.id for d in docs]


def short_cap(d) -> bool:
    if d.cap_months is not None:
        return d.cap_months < PLAYBOOK_CAP_MONTHS
    if d.cap_amount is not None:
        return d.cap_amount < d.annual_fee * PLAYBOOK_CAP_MONTHS / 12
    return False


def _f1(got: set, want: set) -> float:
    if not got and not want:
        return 1.0
    tp = len(got & want)
    if tp == 0:
        return 0.0
    p, r = tp / len(got), tp / len(want)
    return 2 * p * r / (p + r)


def grade(task: Task, answer: object) -> float:
    """Reward in [0, 1]; 1.0 means fully right (a pass)."""
    want = truth(task)
    try:
        if task.kind == "coc_consent":
            got = {(str(a[0]), int(a[1])) for a in answer}
            return round(_f1(got, want), 4)
        if task.kind == "cap_review":
            return round(_f1({str(a) for a in answer}, want), 4)
        if task.kind == "notice_deadline":
            return 1.0 if str(answer).strip() == want else 0.0
        got = [str(a) for a in answer]
        if got == want:
            return 1.0
        pairs = list(zip(want, want[1:]))
        ok = sum(1 for a, b in pairs if a in got and b in got and got.index(a) < got.index(b))
        cover = len(set(got) & set(want)) / max(len(want), 1)
        return round(0.5 * cover * (ok / len(pairs) if pairs else 1.0), 4)
    except (TypeError, ValueError, IndexError):
        return 0.0
