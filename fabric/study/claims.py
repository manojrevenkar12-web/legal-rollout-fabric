"""Pre-registered claims: a claim holds only if every one of its checks holds against a results file."""
from __future__ import annotations

OPS = {">=": lambda a, b: a >= b, ">": lambda a, b: a > b, "<=": lambda a, b: a <= b, "<": lambda a, b: a < b, "==": lambda a, b: a == b}


def get(d, path: str):
    for p in path.split("."):
        d = d[int(p)] if isinstance(d, list) else d.get(p) if isinstance(d, dict) else None
    return d


def evaluate(results: dict, claims: list[dict]) -> list[dict]:
    out = []
    for c in claims:
        checks = []
        for k in c["checks"]:
            lhs = get(results, k["path"])
            rhs = get(results, k["ref"]) * k.get("factor", 1) if "ref" in k else k["value"]
            ok = lhs is not None and rhs is not None and OPS[k["op"]](lhs, rhs)
            checks.append({"path": k["path"], "op": k["op"], "lhs": None if lhs is None else round(float(lhs), 4),
                           "rhs": None if rhs is None else round(float(rhs), 4), "ok": ok})
        out.append({"id": c["id"], "text": c["text"], "holds": all(x["ok"] for x in checks), "checks": checks})
    return out
