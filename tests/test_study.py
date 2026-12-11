import json
import pathlib
import shutil

from fabric import cli
from fabric.study.claims import evaluate
from fabric.study.reproduce import check

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_heldout_refuses_without_a_lock_and_after_changes(tmp_path):
    cli.set_results(tmp_path)
    try:
        assert cli.main(["heldout"]) == 1
        shutil.copy(ROOT / "results" / "dev.json", tmp_path / "dev.json")
        (tmp_path / "heldout.lock").write_text(json.dumps({"claims": "x", "dev": "y"}))
        assert cli.main(["heldout"]) == 1
    finally:
        cli.set_results(ROOT / "results")


def test_claims_need_every_check():
    [c] = evaluate({"a": 1, "b": 2}, [{"id": "x", "text": "", "checks": [{"path": "a", "op": "<", "ref": "b"}, {"path": "b", "op": "<=", "value": 1}]}])
    assert not c["holds"] and [k["ok"] for k in c["checks"]] == [True, False]
    [m] = evaluate({}, [{"id": "m", "text": "", "checks": [{"path": "missing", "op": ">=", "value": 0}]}])
    assert not m["holds"]


def test_committed_dev_results_meet_every_claim_and_reproduce_check_works():
    r = json.loads((ROOT / "results" / "dev.json").read_text())
    claims = cli.load("claims")["claims"]
    assert all(c["holds"] for c in evaluate(r, claims))
    assert check(r, json.loads(json.dumps(r)), claims, {"rel": 0, "abs": 1e-9})["ok"]
    off = json.loads(json.dumps(r))
    off["designs"]["fabric"]["steps"] += 1
    assert not check(r, off, claims, {"rel": 0, "abs": 1e-9})["ok"]
