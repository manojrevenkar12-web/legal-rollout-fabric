import json

import pytest
from fastapi.testclient import TestClient

from fabric.data.store import TrajectoryStore
from fabric.service.app import create_app
from fabric.train.ckpt import CheckpointManager


def test_checkpoints_are_atomic_rotated_and_verified(tmp_path):
    m = CheckpointManager(tmp_path, keep=2)
    for s in (1, 2, 3):
        m.save(s, f"weights-{s}".encode(), {"loss": s})
    assert sorted(p.name for p in tmp_path.glob("*.ckpt")) == ["step-00000002.ckpt", "step-00000003.ckpt"]
    assert m.latest()[:2] == (3, b"weights-3")
    (tmp_path / "step-00000003.ckpt").write_bytes(b"torn")
    assert m.latest()[:2] == (2, b"weights-2")
    assert not list(tmp_path.glob("*.tmp"))


def test_store_is_content_addressed_with_lineage(tmp_path):
    s = TrajectoryStore(tmp_path)
    recs = [{"task": "T1", "reward": 1.0}, {"task": "T2", "reward": 0.0}]
    a = s.put("legal-v1", recs, {"env": "abc", "policy": [3, 4], "seed": 11})
    assert s.put("legal-v1", recs, {"env": "abc"}) == a and len(s.entries("legal-v1")) == 1
    v1 = s.version("legal-v1")
    s.put("legal-v1", recs[:1], {"env": "abc"})
    assert s.version("legal-v1") != v1 and s.read(a) == recs
    (tmp_path / "shards" / f"{a}.jsonl").write_text("tampered\n")
    with pytest.raises(ValueError):
        s.read(a)


def test_service_launches_tracks_and_serves_runs(tmp_path):
    TrajectoryStore(tmp_path / "store").put("legal-v1", [{"x": 1}], {"env": "e"})
    api = TestClient(create_app(str(tmp_path / "runs.db"), str(tmp_path / "store")))
    assert api.get("/health").json()["ok"]
    assert "fabric" in api.get("/designs").json()
    assert api.post("/runs", json={"design": "nope"}).status_code == 422
    assert api.post("/runs", json={"design": "fabric", "hours": 99}).status_code == 422
    r = api.post("/runs?wait=true", json={"design": "fabric", "seed": 11, "hours": 0.3}).json()
    run = api.get(f"/runs/{r['id']}").json()
    assert run["status"] == "done" and run["result"]["episodes"] > 0 and "evals" not in run["result"]
    assert api.get(f"/runs/{r['id']}/evals").json()[0]["hour"] == 0.0
    assert isinstance(api.get(f"/runs/{r['id']}/examples").json(), list)
    assert [x["id"] for x in api.get("/runs").json()] == [r["id"]]
    assert api.get("/runs/missing").status_code == 404
    assert api.get("/datasets").json()[0]["dataset"] == "legal-v1"
