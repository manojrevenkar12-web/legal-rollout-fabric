"""fabric: run the study and the service.

  python -m fabric.cli dev | claims | lock | heldout | readme | export | reproduce <committed.json> | serve
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

import yaml

from .study.claims import evaluate
from .study.reproduce import check
from .study.run import run_split

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def set_results(p: pathlib.Path) -> None:
    global RES
    RES = pathlib.Path(p)


def load(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / f"{name}.yml").read_text())


def write(p: pathlib.Path, d: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, indent=1) + "\n")


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def report(split: str) -> int:
    r = json.loads((RES / f"{split}.json").read_text())
    ev = evaluate(r, load("claims")["claims"])
    held = sum(e["holds"] for e in ev)
    write(RES / f"claims-{split}.json", {"split": split, "held": held, "total": len(ev), "claims": ev})
    for e in ev:
        print(("HOLDS " if e["holds"] else "FAILS ") + e["id"] + "  " + "; ".join(f"{c['lhs']} {c['op']} {c['rhs']}" for c in e["checks"]))
    print(f"{held}/{len(ev)} claims hold on {split}")
    return 0 if held == len(ev) else 1


def lock_record() -> dict:
    return {"claims": sha(ROOT / "configs" / "claims.yml"), "dev": sha(RES / "dev.json")}


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else ""
    if cmd == "dev":
        r = run_split(load("world"), load("cluster"), load("designs"), "dev")
        write(RES / "dev.json", r)
        print(f"dev: {len(r['seeds'])} seeds x {len(r['designs'])} designs, {r['budget_hours']} h each, {r['seconds']} s")
        return 0
    if cmd == "claims":
        return report("dev")
    if cmd == "lock":
        if (RES / "heldout.json").exists():
            print("held-out results exist; the lock cannot move")
            return 1
        if report("dev"):
            print("refusing to lock: not every claim holds on dev")
            return 1
        write(RES / "heldout.lock", lock_record())
        print("locked:", lock_record())
        return 0
    if cmd == "heldout":
        lock = RES / "heldout.lock"
        if not lock.exists():
            print("run `lock` first")
            return 1
        if (RES / "heldout.json").exists():
            print("the held-out seeds have been run once already")
            return 1
        if json.loads(lock.read_text()) != lock_record():
            print("claims or dev results changed after the lock")
            return 1
        r = run_split(load("world"), load("cluster"), load("designs"), "heldout")
        write(RES / "heldout.json", r)
        print(f"held-out: {r['seconds']} s")
        report("heldout")
        return 0
    if cmd == "readme":
        from .report.readme import render
        render(ROOT)
        print("README.md and docs/charts regenerated")
        return 0
    if cmd == "export":
        from .report.export import export
        export(ROOT)
        print("public/data/results.json written")
        return 0
    if cmd == "reproduce":
        res = check(json.loads(pathlib.Path(argv[1]).read_text()), json.loads((RES / "dev.json").read_text()), load("claims")["claims"],
                    load("cluster").get("reproduction", {"rel": 0.0, "abs": 1e-9}))
        print("dev study reproduced" if res["ok"] else "DIFFERS\n" + "\n".join(res["problems"][:20]))
        return 0 if res["ok"] else 1
    if cmd == "serve":
        import uvicorn
        from .service.app import create_app
        uvicorn.run(create_app(str(ROOT / "runs.db"), str(ROOT / "store")), host="0.0.0.0", port=8000)
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
