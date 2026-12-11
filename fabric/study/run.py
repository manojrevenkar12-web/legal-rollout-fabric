"""The study: every design on every seed of a split, on the same cluster, budget, tasks, failures and luck."""
from __future__ import annotations

import os
import time
from multiprocessing import Pool

from ..sim.cluster import run_design

NUMERIC = ("steps", "final_pass", "slot_utilisation", "trainer_utilisation", "episodes", "gen_tokens_m", "trained_share",
           "wasted_gen_tokens_m", "prefill_tokens_m", "prefill_cache_hit_tokens_m", "mean_lag", "max_lag", "groups_filtered",
           "groups_dropped_stale", "episodes_restarted", "replica_failures", "trainer_failures", "steps_lost", "cold_starts",
           "sandbox_hours", "checkpoint_minutes", "update_idle_slot_hours", "bad_steps")


def _job(args):
    world, cluster, design, seed, name, first = args
    return name, seed, run_design(world, cluster, design, seed, name, keep_examples=24 if first and name == "fabric" else 0,
                                  heat=first and name in ("fabric", "sync", "async_drain"))


def run_split(world: dict, cluster: dict, designs: dict, split: str, procs: int | None = None) -> dict:
    t0 = time.time()
    seeds = world["seeds"][split]
    jobs = [(world, cluster, d, s, n, s == seeds[0]) for n, d in designs["designs"].items() for s in seeds]
    with Pool(procs or min(os.cpu_count() or 1, 4)) as p:
        out = p.map(_job, jobs)
    res: dict = {"split": split, "seeds": seeds, "budget_hours": cluster["budget_s"] / 3600, "target": world["eval"]["target_pass"],
                 "designs": {}, "per_seed": {}}
    for name in designs["designs"]:
        rs = [r for n, _, r in sorted(out, key=lambda x: x[1]) if n == name]
        agg = {k: round(sum(r[k] for r in rs) / len(rs), 4) for k in NUMERIC}
        agg["max_lag"] = max(r["max_lag"] for r in rs)
        reached = [r["hours_to_target"] for r in rs if r["hours_to_target"] is not None]
        agg["target_reached"] = len(reached)
        agg["hours_to_target"] = round(sum(reached) / len(reached), 2) if len(reached) == len(rs) else None
        agg["steps_per_hour"] = round(agg["steps"] / res["budget_hours"], 2)
        hours = [e["hour"] for e in rs[0]["evals"]]
        agg["evals"] = [{"hour": h, "pass": round(sum(r["evals"][i]["pass"] for r in rs) / len(rs), 4)} for i, h in enumerate(hours)]
        res["designs"][name] = agg
        res["per_seed"][name] = {str(s): {k: r[k] for k in ("steps", "final_pass", "slot_utilisation", "hours_to_target")}
                                 for (_, s, r) in [(n, s, r) for n, s, r in out if n == name]}
        first = rs[0]
        if "examples" in first:
            res["examples"] = first["examples"]
        if "heat" in first:
            res.setdefault("heat", {})[name] = first["heat"]
    D = res["designs"]
    f = D["fabric"]
    res["derived"] = {
        "steps_ratio_vs_sync": round(f["steps"] / D["sync"]["steps"], 3),
        "pass_gain_vs_sync": round(f["final_pass"] - D["sync"]["final_pass"], 4),
        "steps_ratio_vs_drain": round(f["steps"] / D["async_drain"]["steps"], 3),
        "util_gain_vs_drain": round(f["slot_utilisation"] - D["async_drain"]["slot_utilisation"], 4),
        "util_gain_vs_no_partial": round(f["slot_utilisation"] - D["fabric_no_partial"]["slot_utilisation"], 4),
        "prefill_ratio_vs_no_prefix": round(f["prefill_tokens_m"] / D["fabric_no_prefix"]["prefill_tokens_m"], 4),
        "steps_ratio_vs_no_prefix": round(f["steps"] / D["fabric_no_prefix"]["steps"], 4),
        "failure_waste_ratio_vs_restart": round(f["wasted_gen_tokens_m"] / max(D["fabric_no_resume"]["wasted_gen_tokens_m"], 1e-9), 4),
        "failure_waste_share_restart": round(D["fabric_no_resume"]["wasted_gen_tokens_m"] / D["fabric_no_resume"]["gen_tokens_m"], 5),
        "cold_start_share": round(f["cold_starts"] / f["episodes"], 5),
        "cold_start_share_sync": round(D["sync"]["cold_starts"] / D["sync"]["episodes"], 5),
        "pass_diff_vs_no_bound": round(abs(f["final_pass"] - D["fabric_no_bound"]["final_pass"]), 4),
        "max_lag_no_bound_minus_fabric": D["fabric_no_bound"]["max_lag"] - f["max_lag"],
    }
    res["seconds"] = round(time.time() - t0, 1)
    return res
