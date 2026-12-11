import asyncio

import pytest

from fabric.envs.tasks import make_task
from fabric.rollout.buffer import GroupBuffer, Sample, admit
from fabric.rollout.live import EpisodeCheckpoints, LiveRollout, ScriptedClient, TransientError
from fabric.rollout.router import LeastLoaded, PrefixAffinity, ReplicaView
from tests.conftest import MIX


def views(loads, down=()):
    return [ReplicaView(i, l, i not in down) for i, l in enumerate(loads)]


def test_prefix_affinity_is_sticky_but_balanced():
    r = PrefixAffinity(slack=2)
    v = views([3, 3, 3, 3])
    first = r.choose("room:7", v)
    assert all(r.choose("room:7", v) == first for _ in range(5))
    hot = [3] * 4
    hot[first] = 6
    assert r.choose("room:7", views(hot)) != first          # spills once it is more than `slack` above the floor
    assert r.choose("room:7", views([0, 0, 0, 0], down={first})) != first
    assert r.choose("x", views([1, 1], down={0, 1})) is None
    assert LeastLoaded().choose("x", views([4, 2, 3])) == 1


def test_buffer_filters_no_advantage_groups_and_drops_stale_ones():
    b = GroupBuffer(group_size=2, hard_bound=2)
    b.add("same", Sample(1.0, [0], 10), 0)
    b.add("same", Sample(1.0, [0], 10), 0)
    assert b.filtered == 1 and not b.ready
    b.add("old", Sample(1.0, [0, 1], 10), 0)
    b.add("old", Sample(0.0, [1], 10), 0)
    b.add("new", Sample(1.0, [5], 10), 0)
    b.add("new", Sample(0.5, [6], 10), 0)
    assert b.useful_ready(version=6) == 1 and b.dropped == 1
    g = b.take(5, version=6)[0]
    assert g.key == "new" and g.samples[0].lag(6) == 1 and g.samples[1].oldest_lag(6) == 0


def test_admission_bounds_what_is_in_flight():
    assert admit(None, 10_000, 10_000, 128)
    assert admit(2, 200, 100, 128) and not admit(2, 300, 100, 128)


def _tasks(n=4):
    return [make_task(5000 + i, MIX, (6, 20, 2.0), pool=3) for i in range(n)]


def test_live_rollouts_retry_resume_and_reproduce(tmp_path):
    tasks = _tasks()
    tm = {t.id: t for t in tasks}
    flaky = ScriptedClient(tm, 11, lambda: 1.0, lambda: 3, fail_at={(tasks[0].id + "/0", 2)}, crash_at={(tasks[1].id + "/1", 3)})
    buf = GroupBuffer(2, 2)
    got = asyncio.run(LiveRollout(flaky, EpisodeCheckpoints(tmp_path / "a"), concurrency=8).groups(tasks, 2, buf))
    clean = ScriptedClient(tm, 11, lambda: 1.0, lambda: 3)
    ref = asyncio.run(LiveRollout(clean, EpisodeCheckpoints(tmp_path / "b"), concurrency=8).groups(tasks, 2, GroupBuffer(2, 2)))
    assert [r.trajectory for r in got] == [r.trajectory for r in ref]
    assert next(r for r in got if r.episode == tasks[1].id + "/1").resumed == 1
    assert flaky.calls == clean.calls + 2           # one retried call, one call lost to the crash: nothing regenerated
    assert all(set(r.versions) == {3} for r in got)
    assert len(buf.ready) + buf.filtered == len(tasks)


def test_retries_give_up_after_the_limit(tmp_path):
    tasks = _tasks(1)
    c = ScriptedClient({tasks[0].id: tasks[0]}, 11, lambda: 1.0, lambda: 0, fail_at={(tasks[0].id + "/0", 0)})
    lr = LiveRollout(c, EpisodeCheckpoints(tmp_path), retries=0)
    with pytest.raises(TransientError):
        asyncio.run(lr.episode(tasks[0], 0))


def test_a_checkpoint_from_another_environment_version_is_refused(tmp_path):
    tasks = _tasks(1)
    ck = EpisodeCheckpoints(tmp_path)
    ck.save(tasks[0].id + "/0", {"env": "other", "actions": [], "versions": [], "tokens": 0})
    lr = LiveRollout(ScriptedClient({tasks[0].id: tasks[0]}, 11, lambda: 1.0, lambda: 0), ck)
    with pytest.raises(RuntimeError, match="environment"):
        asyncio.run(lr.episode(tasks[0], 0))
