"""A discrete-event simulation of an RL post-training cluster running long-horizon legal agent episodes.

Inference replicas decode with continuous batching and keep a KV prefix cache; episodes alternate between
generating a turn on a replica and running a tool in a sandbox; a trainer turns ready GRPO groups into policy
versions and pushes weights back. Replicas and the trainer fail on a schedule that is the same for every
design. What differs between designs is only the rollout system: when weights are updated, whether staleness
is bounded, how episodes are routed, whether an episode survives its replica failing, whether sandboxes are
warm, and how checkpoints are taken.

The episodes themselves are real: a scripted agent works a real environment through real tools, so horizons,
context lengths and rewards come from the tasks, not from distributions.
"""
from __future__ import annotations

import heapq
import time as _time
from collections import OrderedDict, deque
from dataclasses import dataclass, field

from ..envs.env import LegalEnv, tokens as tok_count
from ..envs.tasks import make_task
from ..keyed import exponential, lognormal, u
from ..policy.sim import Ctx, agent_for
from ..rollout.buffer import GroupBuffer, Sample, admit
from ..rollout.router import ReplicaView, make_router
from .learning import Learner, eval_pass

BIN_S = 60


@dataclass
class Episode:
    key: tuple[int, int]            # (prompt, sample)
    task: object
    env: LegalEnv
    agent: object
    ctx: Ctx
    action: dict
    attempt: int = 0
    replica: int | None = None
    phase: str = "new"              # new | queued | gen | tool | done
    epoch: int = 0
    versions: list[int] = field(default_factory=list)
    gen_tokens: int = 0
    ctx_tokens: int = 0             # tokens already in this episode's KV on its replica
    pending_prefill: int = 0
    full_prefill: bool = False
    started: float = 0.0
    turn_tokens: int = 0            # output tokens of the turn being generated


@dataclass
class Replica:
    id: int
    slots: int
    version: int = 0
    up: bool = True
    draining: bool = False
    busy_until: float = 0.0         # paused for a weight update until then
    active: int = 0
    assigned: set = field(default_factory=set)
    queue: deque = field(default_factory=deque)
    cache: OrderedDict = field(default_factory=OrderedDict)
    cache_tokens: int = 0
    prefill_free: float = 0.0       # prefills run one at a time on the replica's compute
    prefill_log: deque = field(default_factory=deque)   # (start, seconds) of recent prefills


class Sim:
    def __init__(self, world: dict, cluster: dict, design: dict, seed: int, name: str = "", keep_examples: int = 0) -> None:
        self.w, self.c, self.d, self.seed, self.name = world, cluster, design, seed, name
        inf = cluster["inference"]
        self.replicas = [Replica(i, inf["slots"]) for i in range(inf["replicas"])]
        self.router = make_router(design["routing"])
        b = cluster["batch"]
        self.G, self.B = b["samples"], b["prompts"]
        self.bound = design["staleness_bound"]
        self.buffer = GroupBuffer(self.G, self.bound)
        self.learner = Learner(world["learning"], seed)
        self.heap: list = []
        self.seq = 0
        self.now = 0.0
        self.version = 0                # latest trained version
        self.published = 0              # latest version replicas may load
        self.next_prompt = 0
        self.in_flight: dict[tuple, Episode] = {}
        self.trainer_busy = False
        self.trainer_up = True
        self.trainer_epoch = 0
        self.step_no = 0
        self.ckpt_version = 0
        self.warm: OrderedDict = OrderedDict()
        self.keep_examples = keep_examples
        self.examples: list[dict] = []
        # sync mode bookkeeping
        self.phase = "generate"
        self.round_outstanding = 0
        # metrics
        self.m = {k: 0.0 for k in ("gen_tokens", "trained_tokens", "wasted_gen_tokens", "prefill_tokens", "prefill_cached",
                                   "slot_busy_s", "trainer_busy_s", "ckpt_s", "episodes_done", "episodes_restarted",
                                   "replica_failures", "trainer_failures", "steps_lost", "cold_starts", "sandbox_s",
                                   "groups_trained", "lag_sum", "lag_n", "lag_max", "tool_failures", "update_idle_slot_s")}
        self.evals: list[tuple[float, float, int]] = []
        self.steps_log: list[tuple[float, int, float]] = []
        self.bins = [[0.0] * (int(cluster["budget_s"] // BIN_S) + 1) for _ in self.replicas]
        mix = world["tasks"]["mix"]
        self._mix_key = tuple(sorted(mix.items()))
        self._docs = tuple(world["tasks"]["docs"])

    # ---------------------------------------------------------------- engine
    def at(self, t: float, kind: str, *payload) -> None:
        self.seq += 1
        heapq.heappush(self.heap, (t, self.seq, kind, payload))

    def run(self) -> dict:
        t0 = _time.time()
        budget = self.c["budget_s"]
        self._schedule_failures(budget)
        for t in range(0, int(budget) + 1, self.w["eval"]["every_s"]):
            self.at(float(t), "eval")
        self.fill()
        while self.heap:
            t, _, kind, payload = heapq.heappop(self.heap)
            if t > budget:
                break
            self.now = t
            getattr(self, f"on_{kind}")(*payload)
        self.now = budget
        return self.result(_time.time() - t0)

    def _schedule_failures(self, budget: float) -> None:
        f = self.c["failures"]
        for r in self.replicas:
            t, k = 0.0, 0
            while True:
                t += exponential(f["replica_mtbf_s"], self.seed, "replica_fail", r.id, k)
                if t > budget:
                    break
                self.at(t, "replica_fail", r.id)
                k += 1
        t, k = 0.0, 0
        while True:
            t += exponential(f["trainer_mtbf_s"], self.seed, "trainer_fail", k)
            if t > budget:
                break
            self.at(t, "trainer_fail")
            k += 1

    # ---------------------------------------------------------------- admission
    def fill(self) -> None:
        if self.d["mode"] == "sync":
            return
        cap = int(sum(r.slots for r in self.replicas if r.up) * self.c["admission"]["overcommit"])
        while len(self.in_flight) + self.G <= cap and admit(self.bound, len(self.in_flight), self.buffer.waiting_samples(), self.B * self.G):
            if not self.launch_group():
                break

    def launch_group(self) -> bool:
        i = self.next_prompt
        task = make_task(self.seed * 1_000_003 + i, self.w["tasks"]["mix"], self._docs, pool=self.seed)
        views = self._views()
        rid = self.router.choose(f"room:{task.room_seed}:{task.room_docs}", views)
        if rid is None:
            return False
        self.next_prompt += 1
        for j in range(self.G):
            self.start_episode((i, j), task, rid if j == 0 else None)
        return True

    def _views(self) -> list[ReplicaView]:
        return [ReplicaView(r.id, len(r.assigned), r.up and not r.draining) for r in self.replicas]

    def start_episode(self, key: tuple[int, int], task, rid: int | None, attempt: int = 0, epoch: int = 0) -> None:
        if rid is None:
            rid = self.router.choose(f"room:{task.room_seed}:{task.room_docs}", self._views())
            if rid is None:
                rid = min((r for r in self.replicas if r.up), key=lambda r: len(r.assigned), default=self.replicas[0]).id
        env = LegalEnv(task)
        ep = Episode(key=key, task=task, env=env, agent=None, ctx=None, action={}, attempt=attempt, replica=rid, started=self.now, epoch=epoch)
        ep.ctx = Ctx(self.seed, key[0], key[1], task, self._skill_for(ep))
        ep.agent = agent_for(task, ep.ctx)
        ep.action = next(ep.agent)
        self.in_flight[key] = ep
        self.replicas[rid].assigned.add(key)
        room = (task.room_seed, task.room_docs)
        warm = self.d["warm_sandboxes"] and room in self.warm
        if self.d["warm_sandboxes"]:
            self.warm[room] = True
            self.warm.move_to_end(room)
            while len(self.warm) > self.c["sandbox"]["warm_rooms"]:
                self.warm.popitem(last=False)
        s = self.c["sandbox"]["warm_start_s" if warm else "cold_start_s"]
        self.m["cold_starts"] += 0 if warm else 1
        self.m["sandbox_s"] += s
        ep.phase = "tool"
        ep.full_prefill = True
        self.at(self.now + s, "ready", key, ep.epoch)

    def _skill_for(self, ep: Episode):
        def skill_at(turn: int) -> float:
            v = ep.versions[turn] if turn < len(ep.versions) else self.replicas[ep.replica].version
            return self.learner.by_version.get(v, self.learner.skill)
        return skill_at

    # ---------------------------------------------------------------- generation
    def on_ready(self, key, epoch) -> None:
        ep = self.in_flight.get(key)
        if ep is None or ep.epoch != epoch:
            return
        self.enqueue(ep)

    def enqueue(self, ep: Episode) -> None:
        r = self.replicas[ep.replica]
        ep.phase = "queued"
        r.queue.append(ep.key)
        self.pump(r)

    def pump(self, r: Replica) -> None:
        if not r.up or self.now < r.busy_until:
            return
        inf = self.c["inference"]
        while r.queue and r.active < r.slots:
            ep = self.in_flight.get(r.queue.popleft())
            if ep is None or ep.phase != "queued" or ep.replica != r.id:
                continue
            ep.phase = "gen"
            r.active += 1
            turn = ep.ctx.turn
            if len(ep.versions) <= turn:
                ep.versions.append(r.version)
            else:
                ep.versions[turn] = r.version
            prefill = self._prefill(ep, r)
            ep.turn_tokens = ep.ctx.out_tokens(ep.action)
            p_s = prefill / inf["prefill_tok_s"]
            p_start = max(self.now, r.prefill_free)
            r.prefill_free = p_start + p_s
            r.prefill_log.append((p_start, p_s))
            while r.prefill_log and r.prefill_log[0][0] < self.now - 60:
                r.prefill_log.popleft()
            steal = min(0.8, sum(x for _, x in r.prefill_log) / 60)   # share of the replica's compute going to prefill
            rate = inf["decode_tok_s"] / (1 + inf["batch_slowdown"] * r.active) * (1 - steal)
            dur = (r.prefill_free - self.now) + ep.turn_tokens / rate
            self._busy(r, self.now, dur)
            self.at(self.now + dur, "gen_done", ep.key, ep.epoch)

    def _prefill(self, ep: Episode, r: Replica) -> int:
        world = self.w["tasks"]
        prefix_key = f"room:{ep.task.room_seed}:{ep.task.room_docs}"
        prefix = world["system_prompt_tokens"] + world["room_tokens_per_doc"] * ep.task.room_docs
        if ep.full_prefill:
            hit = prefix_key in r.cache
            if hit:
                r.cache.move_to_end(prefix_key)
                self.m["prefill_cached"] += prefix
            else:
                r.cache[prefix_key] = prefix
                r.cache_tokens += prefix
                while r.cache_tokens > self.c["inference"]["prefix_cache_tokens"] and len(r.cache) > 1:
                    _, t = r.cache.popitem(last=False)
                    r.cache_tokens -= t
            new = (0 if hit else prefix) + 150 + ep.ctx_tokens   # task text + whatever the episode had already read
            ep.full_prefill = False
            ep.ctx_tokens += 150 + (prefix if ep.ctx_tokens == 0 else 0)
        else:
            new = ep.pending_prefill
        ep.pending_prefill = 0
        self.m["prefill_tokens"] += new
        return new

    def _busy(self, r: Replica, start: float, dur: float) -> None:
        self.m["slot_busy_s"] += dur
        t, end = start, min(start + dur, self.c["budget_s"])
        while t < end:
            b = int(t // BIN_S)
            nxt = min(end, (b + 1) * BIN_S)
            self.bins[r.id][b] += (nxt - t) / (r.slots * BIN_S)
            t = nxt

    def on_gen_done(self, key, epoch) -> None:
        ep = self.in_flight.get(key)
        if ep is None or ep.epoch != epoch:
            return
        r = self.replicas[ep.replica]
        r.active -= 1
        ep.gen_tokens += ep.turn_tokens
        ep.ctx_tokens += ep.turn_tokens
        self.m["gen_tokens"] += ep.turn_tokens
        ep.phase = "tool"
        tl = self.c["tools"]
        tool = ep.action.get("tool", "submit")
        k = (self.seed, key[0], key[1], ep.attempt, ep.ctx.turn)
        dur = lognormal(tl["latency_s"].get(tool, 0.5), 0.5, *k, "tool")
        if u(*k, "toolfail") < tl["failure_rate"]:
            dur += tl["timeout_s"]
            self.m["tool_failures"] += 1
        self.at(self.now + dur, "tool_done", key, ep.epoch)
        self.pump(r)
        self._maybe_finish_drain(r)

    def on_tool_done(self, key, epoch) -> None:
        ep = self.in_flight.get(key)
        if ep is None or ep.epoch != epoch:
            return
        obs = ep.env.step(ep.action)
        ep.ctx.turn += 1
        n = tok_count(obs)
        ep.pending_prefill += n
        ep.ctx_tokens += n
        if ep.env.done:
            self.finish(ep)
            return
        try:
            ep.action = ep.agent.send(obs)
        except StopIteration:
            self.finish(ep)
            return
        self.enqueue(ep)

    def finish(self, ep: Episode) -> None:
        ep.phase = "done"
        del self.in_flight[ep.key]
        r = self.replicas[ep.replica]
        r.assigned.discard(ep.key)
        self.m["episodes_done"] += 1
        sample = Sample(ep.env.reward, list(ep.versions), ep.ctx_tokens, ep.gen_tokens)
        g = self.buffer.add(ep.key[0], sample, self.now)
        if self.keep_examples and len(self.examples) < self.keep_examples and u(self.seed, "example", ep.key) < 0.01:
            self.examples.append({"task": ep.task.prompt, "kind": ep.task.kind, "room_docs": ep.task.room_docs, "reward": ep.env.reward,
                                  "versions": sorted(set(ep.versions)), "turns": len(ep.env.history), "seconds": round(self.now - ep.started),
                                  "steps": [{"action": s.action, "observation": s.observation[:220]} for s in ep.env.history[:14]]})
        self._maybe_finish_drain(r)
        if self.d["mode"] == "sync":
            if g is not None:
                self.round_outstanding -= 1
                if self.round_outstanding == 0:
                    self.sync_round_done()
            return
        self.try_train()
        self.fill()

    # ---------------------------------------------------------------- sync mode
    def sync_start_round(self) -> None:
        need = self.B - self.buffer.useful_ready(self.version)
        launched = 0
        for _ in range(max(need, 0)):
            if self.launch_group():
                launched += 1
        self.round_outstanding = launched
        self.phase = "generate"
        if launched == 0:
            self.at(self.now + 30, "sync_retry")

    def on_sync_retry(self) -> None:
        if self.phase == "generate" and self.round_outstanding == 0:
            self.sync_start_round()

    def sync_round_done(self) -> None:
        if self.buffer.useful_ready(self.version) >= self.B:
            self.phase = "train"
            self.try_train()
        else:
            self.sync_start_round()

    # ---------------------------------------------------------------- training
    def try_train(self) -> None:
        if self.trainer_busy or not self.trainer_up:
            return
        if self.d["mode"] == "sync" and self.phase != "train":
            return
        if self.buffer.useful_ready(self.version) < self.B:
            return
        groups = self.buffer.take(self.B, self.version)
        tr = self.c["trainer"]
        toks = sum(g.tokens for g in groups)
        dur = tr["step_base_s"] + toks / tr["train_tok_s"]
        ck = tr["checkpoint"][self.d["checkpoint"]]
        if (self.step_no + 1) % ck["every"] == 0:
            dur += ck["cost_s"]
            self.m["ckpt_s"] += ck["cost_s"]
        self.trainer_busy = True
        self.m["trainer_busy_s"] += dur
        self.at(self.now + dur, "train_done", groups, self.trainer_epoch, (self.step_no + 1) % ck["every"] == 0)

    def on_train_done(self, groups, epoch, checkpointed) -> None:
        if epoch != self.trainer_epoch:
            return
        self.trainer_busy = False
        new = self.version + 1
        info = self.learner.step(groups, self.version, new)
        for g in groups:
            for s in g.samples:
                lag = s.lag(self.version)
                self.m["lag_sum"] += lag
                self.m["lag_n"] += 1
                self.m["lag_max"] = max(self.m["lag_max"], s.oldest_lag(self.version))
                self.m["trained_tokens"] += s.gen_tokens
        self.m["groups_trained"] += len(groups)
        self.version = new
        self.step_no += 1
        if checkpointed:
            self.ckpt_version = new
        self.steps_log.append((self.now, self.version, round(self.learner.skill, 4)))
        self.publish()
        if self.d["mode"] == "sync":
            return
        self.try_train()
        self.fill()

    def publish(self) -> None:
        self.published = self.version
        inf = self.c["inference"]
        mode = self.d["update"]
        if mode == "broadcast":
            for r in self.replicas:
                if r.up:
                    r.busy_until = self.now + inf["weight_sync_s"]
                    r.version = self.version
                    self.m["update_idle_slot_s"] += inf["weight_sync_s"] * r.slots
            self.at(self.now + inf["weight_sync_s"], "sync_resume")
        elif mode == "inflight":
            for r in self.replicas:
                if r.up:
                    r.busy_until = max(r.busy_until, self.now + inf["inflight_pause_s"])
                    r.version = self.version
                    self.m["update_idle_slot_s"] += inf["inflight_pause_s"] * r.slots
                    self.at(r.busy_until, "pump", r.id)
        else:  # drain: stop taking episodes, finish the ones in flight, then load
            for r in self.replicas:
                if r.up and r.version < self.published:
                    r.draining = True
                    self._maybe_finish_drain(r)

    def _maybe_finish_drain(self, r: Replica) -> None:
        if r.draining and not r.assigned and r.up:
            r.draining = False
            dur = self.c["inference"]["weight_sync_s"]
            r.busy_until = self.now + dur
            r.version = self.published
            self.at(r.busy_until, "pump", r.id)
            self.at(r.busy_until, "refill")

    def on_refill(self) -> None:
        self.fill()

    def on_pump(self, rid) -> None:
        self.pump(self.replicas[rid])

    def on_sync_resume(self) -> None:
        for r in self.replicas:
            self.pump(r)
        if self.d["mode"] == "sync":
            self.sync_start_round()

    # ---------------------------------------------------------------- failures
    def on_replica_fail(self, rid) -> None:
        r = self.replicas[rid]
        if not r.up:
            return
        self.m["replica_failures"] += 1
        r.up = False
        r.queue.clear()
        r.active = 0
        r.cache.clear()
        r.cache_tokens = 0
        r.draining = False
        victims = [self.in_flight[k] for k in list(r.assigned) if k in self.in_flight]
        r.assigned.clear()
        self.at(self.now + self.c["failures"]["replica_recover_s"], "replica_up", rid)
        for ep in victims:
            if self.d["resume"]:
                self._resume(ep)
            else:
                self._restart(ep)
        self.fill()

    def _resume(self, ep: Episode) -> None:
        """The episode's transcript is checkpointed per turn: carry on elsewhere, re-reading the context."""
        lost = ep.turn_tokens if ep.phase == "gen" else 0
        self.m["wasted_gen_tokens"] += lost
        nid = self.router.choose(f"room:{ep.task.room_seed}:{ep.task.room_docs}", self._views())
        if nid is None:
            self._restart(ep)
            return
        ep.replica = nid
        self.replicas[nid].assigned.add(ep.key)
        ep.full_prefill = True
        if ep.phase in ("gen", "queued"):
            ep.epoch += 1
            self.enqueue(ep)

    def _restart(self, ep: Episode) -> None:
        """No checkpoint: everything generated so far is lost and the episode starts again."""
        self.m["wasted_gen_tokens"] += ep.gen_tokens + (ep.turn_tokens if ep.phase == "gen" else 0)
        self.m["episodes_restarted"] += 1
        ep.epoch += 1
        del self.in_flight[ep.key]
        if ep.replica is not None:
            self.replicas[ep.replica].assigned.discard(ep.key)
        # the new attempt carries the epoch on, so events still queued for the old attempt are ignored
        self.start_episode(ep.key, ep.task, None, ep.attempt + 1, ep.epoch)

    def on_replica_up(self, rid) -> None:
        r = self.replicas[rid]
        r.up = True
        r.version = self.published
        r.busy_until = self.now + self.c["inference"]["weight_sync_s"]
        self.at(r.busy_until, "pump", rid)
        self.at(r.busy_until, "refill")

    def on_trainer_fail(self) -> None:
        self.m["trainer_failures"] += 1
        lost = self.version - self.ckpt_version
        self.m["steps_lost"] += lost + (1 if self.trainer_busy else 0)
        self.trainer_epoch += 1
        self.trainer_busy = False
        self.trainer_up = False
        self.learner.revert(self.ckpt_version)
        # versions keep counting up so lag stays meaningful; the skill of the new versions restarts from the checkpoint
        self.at(self.now + self.c["trainer"]["restart_s"], "trainer_up")

    def on_trainer_up(self) -> None:
        self.trainer_up = True
        self.learner.by_version[self.version] = self.learner.skill
        if self.d["mode"] == "sync" and self.phase == "train":
            if self.buffer.useful_ready(self.version) >= self.B:
                self.try_train()
            else:
                self.sync_start_round()
        elif self.d["mode"] == "sync" and self.phase == "generate" and self.round_outstanding == 0:
            self.sync_start_round()
        else:
            self.try_train()
            self.fill()

    # ---------------------------------------------------------------- evaluation and results
    def on_eval(self) -> None:
        e = self.w["eval"]
        p = eval_pass(round(self.learner.skill * 100), self.seed, e["tasks"], self._mix_key, self._docs)
        self.evals.append((self.now, p, self.version))

    def result(self, wall: float) -> dict:
        m, budget, inf = self.m, self.c["budget_s"], self.c["inference"]
        slots = inf["slots"] * inf["replicas"]
        target = self.w["eval"]["target_pass"]
        reach = next((t for t, p, _ in self.evals if p >= target), None)
        return {
            "design": self.name, "seconds": round(wall, 1), "steps": self.step_no, "final_skill": round(self.learner.skill, 4),
            "final_pass": self.evals[-1][1] if self.evals else 0.0,
            "hours_to_target": round(reach / 3600, 2) if reach is not None else None,
            "slot_utilisation": round(m["slot_busy_s"] / (slots * budget), 4),
            "trainer_utilisation": round(m["trainer_busy_s"] / budget, 4),
            "episodes": int(m["episodes_done"]),
            "gen_tokens_m": round(m["gen_tokens"] / 1e6, 3),
            "trained_share": round(m["trained_tokens"] / max(m["gen_tokens"], 1), 4),
            "wasted_gen_tokens_m": round(m["wasted_gen_tokens"] / 1e6, 3),
            "prefill_tokens_m": round(m["prefill_tokens"] / 1e6, 2),
            "prefill_cache_hit_tokens_m": round(m["prefill_cached"] / 1e6, 2),
            "mean_lag": round(m["lag_sum"] / max(m["lag_n"], 1), 3), "max_lag": int(m["lag_max"]),
            "groups_filtered": self.buffer.filtered, "groups_dropped_stale": self.buffer.dropped,
            "episodes_restarted": int(m["episodes_restarted"]), "replica_failures": int(m["replica_failures"]),
            "trainer_failures": int(m["trainer_failures"]), "steps_lost": int(m["steps_lost"]),
            "cold_starts": int(m["cold_starts"]), "sandbox_hours": round(m["sandbox_s"] / 3600, 2),
            "checkpoint_minutes": round(m["ckpt_s"] / 60, 1), "update_idle_slot_hours": round(m["update_idle_slot_s"] / 3600, 1),
            "bad_steps": self.learner.bad_steps, "tool_failures": int(m["tool_failures"]),
            "evals": [{"hour": round(t / 3600, 2), "pass": p, "version": v} for t, p, v in self.evals],
            "steps_log": [{"hour": round(t / 3600, 3), "version": v, "skill": s} for t, v, s in self.steps_log[::5]],
        }


def run_design(world: dict, cluster: dict, design: dict, seed: int, name: str, keep_examples: int = 0, heat: bool = False) -> dict:
    sim = Sim(world, cluster, design, seed, name, keep_examples)
    if design["mode"] == "sync":
        sim.at(0.0, "sync_retry")
    res = sim.run()
    if keep_examples:
        res["examples"] = sim.examples
    if heat:
        res["heat"] = [[round(x, 3) for x in row] for row in sim.bins]
    return res
