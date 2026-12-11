import pytest

from fabric.envs.corpus import add_months, build_room
from fabric.envs.env import MAX_TURNS, LegalEnv, env_version
from fabric.envs.sandbox import SandboxError, evaluate, run_sandboxed
from fabric.envs.tasks import grade, make_task, truth
from fabric.keyed import u
from fabric.policy.sim import Ctx, play
from tests.conftest import MIX
import datetime as dt


def test_keyed_randomness_is_a_function_of_its_keys():
    assert u(1, "a", 2.5) == u(1, "a", 2.5)
    assert u(1, "a") != u(1, "b")
    assert all(0 <= u(i) < 1 for i in range(1000))


def test_rooms_and_tasks_are_reproducible():
    assert [p.text for d in build_room(7, 12).docs for p in d.paras] == [p.text for d in build_room(7, 12).docs for p in d.paras]
    t1, t2 = make_task(42, MIX, (6, 40, 2.0), pool=3), make_task(42, MIX, (6, 40, 2.0), pool=3)
    assert t1 == t2 and truth(t1) == truth(t2)


def test_search_needs_every_query_word_and_pages():
    task = make_task(1, {"coc_consent": 1.0}, (30, 30, 1.0), pool=1)
    env = LegalEnv(task)
    first = env.step({"tool": "search", "query": "change of control", "page": 0})
    assert len(first.splitlines()) == 5
    for line in first.splitlines():
        doc, n = line.split(":")[0].split(" §")
        text = env.step({"tool": "open", "doc": doc, "para": int(n)}).lower()
        assert all(w in text for w in ("change", "of", "control"))
    assert env.step({"tool": "search", "query": "change of control", "page": 99}) == "no more results"
    assert env.step({"tool": "open", "doc": "AGR-nope", "para": 1}).startswith("error")


def test_graders():
    task = make_task(3, {"coc_consent": 1.0}, (12, 12, 1.0), pool=2)
    want = sorted(truth(task))
    assert grade(task, [list(x) for x in want]) == 1.0
    if want:
        assert 0 < grade(task, [list(want[0])] + [["AGR-x", 1]]) < 1
    assert grade(task, "garbage") == 0.0
    nd = make_task(4, {"notice_deadline": 1.0}, (8, 8, 1.0), pool=2)
    assert grade(nd, truth(nd)) == 1.0 and grade(nd, "2020-01-01") == 0.0


def test_calc_runs_in_a_sandbox_and_refuses_escapes():
    assert evaluate("add_months(date(2024, 1, 31), 1)") == "2024-02-29"
    assert run_sandboxed("date(2027, 1, 1) - days(30)") == "2026-12-02"
    for bad in ['__import__("os")', "(1).real", "9 ** 99", "[x for x in (1,)]", "open('x')", "x" * 400]:
        with pytest.raises(SandboxError):
            evaluate(bad)
    with pytest.raises(SandboxError):
        run_sandboxed("date(2020, 13, 1)")
    assert add_months(dt.date(2023, 1, 31), 13) == dt.date(2024, 2, 29)


def test_calc_errors_reach_the_agent_as_observations():
    env = LegalEnv(make_task(5, MIX, (6, 10, 1.0), pool=1))
    assert env.step({"tool": "calc", "expr": "__import__('os')"}).startswith("error")
    assert env.step({"tool": "dance"}).startswith("error: unknown tool")


def test_episodes_replay_exactly_and_versions_are_recorded():
    task = make_task(9, MIX, (6, 40, 2.0), pool=4)
    hashes = []
    for _ in range(2):
        env = LegalEnv(task)
        play(task, Ctx(11, 9, 0, task, lambda t: 0.5), env)
        hashes.append(env.trajectory_hash())
    assert hashes[0] == hashes[1]
    assert len(env_version()) == 12


def test_turn_limit_ends_an_episode():
    env = LegalEnv(make_task(5, MIX, (6, 10, 1.0), pool=1))
    for _ in range(MAX_TURNS):
        env.step({"tool": "list_documents"})
    assert env.done and env.reward == 0.0


def test_more_skill_passes_more():
    def rate(skill):
        ok = 0
        for i in range(80):
            t = make_task(100 + i, MIX, (6, 40, 2.0), pool=5)
            env = LegalEnv(t)
            play(t, Ctx(11, i, 0, t, lambda turn: skill), env)
            ok += env.reward >= 1
        return ok / 80
    assert rate(-1.6) + 0.3 < rate(2.0)
