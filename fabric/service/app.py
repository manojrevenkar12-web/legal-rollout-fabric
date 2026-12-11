"""The team's run service: launch and track rollout runs, browse their evals, list training data.

POST /runs starts a run of a design on the simulated cluster (a real cluster adapter would take the same
request); runs are kept in SQLite with their status and results. GET /runs/{id}/evals and /examples are what
the eval browser reads; /datasets lists trajectory shards with their lineage from the store.
"""
from __future__ import annotations

import json
import pathlib
import sqlite3
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..data.store import TrajectoryStore
from ..envs.env import env_version
from ..sim.cluster import run_design

ROOT = pathlib.Path(__file__).resolve().parents[2]


class RunRequest(BaseModel):
    design: str
    seed: int = Field(11, ge=0, le=10_000)
    hours: float = Field(1.0, gt=0, le=12)


def load(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / f"{name}.yml").read_text())


def create_app(db_path: str = ":memory:", store_root: str | None = None, workers: int = 2) -> FastAPI:
    app = FastAPI(title="legal-rollout-fabric", version="1.0")
    db = sqlite3.connect(db_path, check_same_thread=False)
    lock = threading.Lock()
    db.execute("create table if not exists runs (id text primary key, design text, seed int, hours real, status text, "
               "created real, finished real, env text, result text, error text)")
    pool = ThreadPoolExecutor(max_workers=workers)
    store = TrajectoryStore(store_root) if store_root else None
    designs = load("designs")["designs"]

    def update(run_id: str, **cols) -> None:
        with lock:
            db.execute(f"update runs set {', '.join(f'{k} = ?' for k in cols)} where id = ?", (*cols.values(), run_id))
            db.commit()

    def execute(run_id: str, req: RunRequest) -> None:
        update(run_id, status="running")
        try:
            cluster = load("cluster")
            cluster["budget_s"] = req.hours * 3600
            res = run_design(load("world"), cluster, designs[req.design], req.seed, req.design, keep_examples=20)
            update(run_id, status="done", finished=time.time(), result=json.dumps(res))
        except Exception as e:  # noqa: BLE001 - a failed run is recorded, not lost
            update(run_id, status="failed", finished=time.time(), error=f"{type(e).__name__}: {e}")

    def get(run_id: str) -> dict:
        with lock:
            row = db.execute("select id, design, seed, hours, status, created, finished, env, result, error from runs where id = ?",
                             (run_id,)).fetchone()
        if not row:
            raise HTTPException(404, f"no run {run_id}")
        keys = ["id", "design", "seed", "hours", "status", "created", "finished", "env", "result", "error"]
        out = dict(zip(keys, row))
        out["result"] = json.loads(out["result"]) if out["result"] else None
        return out

    @app.get("/health")
    def health() -> dict:
        return {"ok": True, "env_version": env_version()}

    @app.get("/designs")
    def list_designs() -> dict:
        return designs

    @app.post("/runs", status_code=202)
    def launch(req: RunRequest, wait: bool = False) -> dict:
        if req.design not in designs:
            raise HTTPException(422, f"unknown design {req.design}; choose one of {sorted(designs)}")
        run_id = uuid.uuid4().hex[:12]
        with lock:
            db.execute("insert into runs values (?, ?, ?, ?, 'queued', ?, null, ?, null, null)",
                       (run_id, req.design, req.seed, req.hours, time.time(), env_version()))
            db.commit()
        fut = pool.submit(execute, run_id, req)
        if wait:
            fut.result()
        return {"id": run_id, "status": get(run_id)["status"]}

    @app.get("/runs")
    def runs(status: str | None = None) -> list[dict]:
        with lock:
            rows = db.execute("select id, design, seed, hours, status, created from runs order by created desc").fetchall()
        out = [dict(zip(["id", "design", "seed", "hours", "status", "created"], r)) for r in rows]
        return [r for r in out if status is None or r["status"] == status]

    @app.get("/runs/{run_id}")
    def run(run_id: str) -> dict:
        r = get(run_id)
        if r["result"]:
            r["result"] = {k: v for k, v in r["result"].items() if k not in ("examples", "evals", "steps_log", "heat")}
        return r

    @app.get("/runs/{run_id}/evals")
    def evals(run_id: str) -> list[dict]:
        r = get(run_id)
        if r["status"] != "done":
            raise HTTPException(409, f"run {run_id} is {r['status']}")
        return r["result"]["evals"]

    @app.get("/runs/{run_id}/examples")
    def examples(run_id: str, min_reward: float = 0.0, max_reward: float = 1.0) -> list[dict]:
        r = get(run_id)
        if r["status"] != "done":
            raise HTTPException(409, f"run {run_id} is {r['status']}")
        return [e for e in r["result"].get("examples", []) if min_reward <= e["reward"] <= max_reward]

    @app.get("/datasets")
    def datasets() -> list[dict]:
        if store is None:
            return []
        names = sorted({e["dataset"] for e in store.entries()})
        return [{"dataset": n, "version": store.version(n), "shards": store.entries(n)} for n in names]

    return app
