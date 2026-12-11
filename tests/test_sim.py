import copy

from fabric.sim.cluster import Sim, run_design


def test_every_design_runs_and_is_deterministic(small):
    w, c, d = small
    for name, design in d.items():
        a = run_design(w, c, design, 11, name)
        b = run_design(w, c, design, 11, name)
        a.pop("seconds"), b.pop("seconds")
        assert a == b, name
        assert a["episodes"] > 0


def test_sync_never_trains_on_stale_data_and_fabric_stays_bounded(small):
    w, c, d = small
    c["budget_s"] = 3600
    assert run_design(w, c, d["sync"], 11, "sync")["max_lag"] == 0
    assert run_design(w, c, d["fabric"], 11, "fabric")["max_lag"] <= d["fabric"]["staleness_bound"] + 2


def test_in_flight_updates_keep_slots_busier_than_draining(small):
    w, c, d = small
    c["budget_s"] = 3600
    assert run_design(w, c, d["fabric"], 11, "f")["slot_utilisation"] > run_design(w, c, d["fabric_no_partial"], 11, "n")["slot_utilisation"] + 0.2


def test_resume_wastes_less_than_restart_when_replicas_fail(small):
    w, c, d = small
    c["budget_s"] = 3600
    c["failures"]["replica_mtbf_s"] = 1800
    resume = run_design(w, c, d["fabric"], 11, "f")
    restart = run_design(w, c, d["fabric_no_resume"], 11, "r")
    assert resume["replica_failures"] == restart["replica_failures"] > 0
    assert resume["wasted_gen_tokens_m"] < restart["wasted_gen_tokens_m"]
    assert resume["episodes_restarted"] == 0 < restart["episodes_restarted"]


def test_failures_never_add_capacity(small):
    """A replica failure can only cost work: the stale-event bug this guards against once made restarts faster."""
    w, c, d = small
    c["budget_s"] = 3600
    quiet = copy.deepcopy(c)
    quiet["failures"]["replica_mtbf_s"] = 1e12
    quiet["failures"]["trainer_mtbf_s"] = 1e12
    noisy = copy.deepcopy(c)
    noisy["failures"]["replica_mtbf_s"] = 1800
    for name in ("fabric", "fabric_no_resume"):
        s = Sim(w, noisy, d[name], 11, name)
        s.run()
        assert min(r.active for r in s.replicas) >= 0
        assert run_design(w, noisy, d[name], 11, name)["episodes"] <= run_design(w, quiet, d[name], 11, name)["episodes"]


def test_prefix_routing_computes_less_prefill(small):
    w, c, d = small
    c["budget_s"] = 3600
    assert run_design(w, c, d["fabric"], 11, "f")["prefill_tokens_m"] < 0.7 * run_design(w, c, d["fabric_no_prefix"], 11, "n")["prefill_tokens_m"]


def test_trainer_failure_rolls_back_to_the_last_checkpoint(small):
    w, c, d = small
    c["budget_s"] = 3600
    c["failures"]["trainer_mtbf_s"] = 1500
    r = run_design(w, c, d["async_drain"], 11, "a")
    assert r["trainer_failures"] > 0 and r["steps_lost"] > 0
