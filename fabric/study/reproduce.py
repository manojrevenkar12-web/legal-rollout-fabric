"""Check that a rerun reproduces committed results: numbers within tolerance, every claim outcome the same."""
from __future__ import annotations

from .claims import evaluate


def _walk(a, b, path, out, rel, abs_):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k in ("seconds",):
                continue
            if k not in b:
                out.append(f"{path}.{k} missing")
                continue
            _walk(a[k], b[k], f"{path}.{k}", out, rel, abs_)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            _walk(x, y, f"{path}.{i}", out, rel, abs_)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if abs(a - b) > max(abs_, rel * abs(a)):
            out.append(f"{path}: {a} vs {b}")
    elif a != b:
        out.append(f"{path}: {a!r} vs {b!r}")


def check(committed: dict, rerun: dict, claims: list[dict], tol: dict) -> dict:
    problems: list[str] = []
    _walk(committed, rerun, "", problems, tol["rel"], tol["abs"])
    a = {c["id"]: c["holds"] for c in evaluate(committed, claims)}
    b = {c["id"]: c["holds"] for c in evaluate(rerun, claims)}
    problems += [f"claim {k}: {a[k]} vs {b.get(k)}" for k in a if a[k] != b.get(k)]
    return {"ok": not problems, "problems": problems}
