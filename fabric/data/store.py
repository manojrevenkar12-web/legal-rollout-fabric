"""A content-addressed store for trajectories, with lineage.

A shard is canonical JSON lines named by its SHA-256; the manifest records, per shard, the dataset it belongs
to, the environment version, the policy versions, the seed and the record count. The same records always give
the same shard id, so a dataset version is a list of shard ids and can be rebuilt or compared exactly.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import time


class TrajectoryStore:
    def __init__(self, root: str | pathlib.Path) -> None:
        self.root = pathlib.Path(root)
        (self.root / "shards").mkdir(parents=True, exist_ok=True)
        self.manifest = self.root / "manifest.jsonl"

    def put(self, dataset: str, records: list[dict], lineage: dict) -> str:
        body = "".join(json.dumps(r, sort_keys=True, separators=(",", ":"), default=str) + "\n" for r in records).encode()
        sid = hashlib.sha256(body).hexdigest()[:20]
        path = self.root / "shards" / f"{sid}.jsonl"
        if not path.exists():
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(body)
            tmp.replace(path)
        if sid not in {e["shard"] for e in self.entries(dataset)}:
            with open(self.manifest, "a") as f:
                f.write(json.dumps({"dataset": dataset, "shard": sid, "records": len(records), "lineage": lineage,
                                    "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, sort_keys=True) + "\n")
        return sid

    def entries(self, dataset: str | None = None) -> list[dict]:
        if not self.manifest.exists():
            return []
        rows = [json.loads(line) for line in self.manifest.read_text().splitlines() if line.strip()]
        return [r for r in rows if dataset is None or r["dataset"] == dataset]

    def read(self, shard: str) -> list[dict]:
        body = (self.root / "shards" / f"{shard}.jsonl").read_bytes()
        if hashlib.sha256(body).hexdigest()[:20] != shard:
            raise ValueError(f"shard {shard} is corrupted")
        return [json.loads(line) for line in body.decode().splitlines()]

    def version(self, dataset: str) -> str:
        """A dataset version: the hash of its shard ids, in order."""
        return hashlib.sha256(",".join(e["shard"] for e in self.entries(dataset)).encode()).hexdigest()[:12]
