"""Write the dashboard's data file from results/. The dashboard never computes a number itself."""
from __future__ import annotations

import json
import pathlib

from .readme import LABEL, NOTE, ORDER


def export(root: pathlib.Path) -> None:
    res = root / "results"
    split = "heldout" if (res / "heldout.json").exists() else "dev"
    r = json.loads((res / f"{split}.json").read_text())
    cl = json.loads((res / f"claims-{split}.json").read_text()) if (res / f"claims-{split}.json").exists() else {"claims": [], "held": 0, "total": 0}
    keep = ("steps", "steps_per_hour", "final_pass", "hours_to_target", "target_reached", "slot_utilisation", "trainer_utilisation", "episodes",
            "prefill_tokens_m", "wasted_gen_tokens_m", "mean_lag", "max_lag", "cold_starts", "sandbox_hours", "steps_lost", "checkpoint_minutes")
    data = {
        "split": split, "seeds": r["seeds"], "hours": r["budget_hours"], "target": r.get("target", 0.72), "lead": "fabric",
        "designs": [{"id": k, "label": LABEL[k], "note": NOTE.get(k, "The fabric with this one part changed."), **{x: r["designs"][k][x] for x in keep},
                     "evals": r["designs"][k]["evals"]} for k in ORDER],
        "heat": {k: [[round(sum(row[i:i + 2]) / 2, 3) for i in range(0, 240, 2)] for row in v] for k, v in r.get("heat", {}).items()},
        "examples": r.get("examples", []), "derived": r["derived"], "claims": cl["claims"], "held": cl["held"], "total": cl["total"],
    }
    out = root / "public" / "data"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
