"""Checkpoints that survive a crash mid-write.

A checkpoint is written to a temporary file, flushed and fsynced, then renamed into place; a manifest records
its step and SHA-256. Loading takes the newest checkpoint whose hash still matches, so a torn or corrupted file
costs one checkpoint interval, not the run. Old checkpoints beyond `keep` are deleted.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib


class CheckpointManager:
    def __init__(self, root: str | os.PathLike, keep: int = 3) -> None:
        self.root = pathlib.Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.keep = keep
        self.manifest = self.root / "manifest.json"

    def _entries(self) -> list[dict]:
        return json.loads(self.manifest.read_text()) if self.manifest.exists() else []

    def _write_atomic(self, path: pathlib.Path, data: bytes) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    def save(self, step: int, data: bytes, meta: dict | None = None) -> pathlib.Path:
        path = self.root / f"step-{step:08d}.ckpt"
        self._write_atomic(path, data)
        entries = [e for e in self._entries() if e["step"] != step]
        entries.append({"step": step, "file": path.name, "sha256": hashlib.sha256(data).hexdigest(), "meta": meta or {}})
        entries.sort(key=lambda e: e["step"])
        for old in entries[:-self.keep]:
            (self.root / old["file"]).unlink(missing_ok=True)
        entries = entries[-self.keep:]
        self._write_atomic(self.manifest, json.dumps(entries, indent=1).encode())
        return path

    def latest(self) -> tuple[int, bytes, dict] | None:
        """The newest checkpoint that is intact, or None."""
        for e in reversed(self._entries()):
            p = self.root / e["file"]
            if not p.exists():
                continue
            data = p.read_bytes()
            if hashlib.sha256(data).hexdigest() == e["sha256"]:
                return e["step"], data, e["meta"]
        return None
