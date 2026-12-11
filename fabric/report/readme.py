"""Generate README.md and docs/charts/*.svg from results/. Edit docs/README.template.md, never README.md."""
from __future__ import annotations

import json
import pathlib

ORDER = ["sync", "async_drain", "fabric_no_partial", "fabric_no_bound", "fabric_no_prefix", "fabric_no_resume", "fabric"]
LABEL = {"sync": "Synchronous RL", "async_drain": "Async, drain to update", "fabric_no_partial": "Fabric, drain to update",
         "fabric_no_bound": "Fabric, no staleness bound", "fabric_no_prefix": "Fabric, least-loaded routing",
         "fabric_no_resume": "Fabric, restart on failure", "fabric": "Fabric (all of it)"}
NOTE = {
    "sync": "generate a batch, wait for its slowest episode, train, broadcast weights with generation stopped.",
    "async_drain": "generation never waits for the trainer; a replica loads new weights after draining its episodes. No staleness bound, least-loaded routing, episodes restart on failure, cold sandboxes, blocking checkpoints.",
    "fabric": "in-flight weight updates with per-turn version tags (partial rollouts), staleness-bounded admission, prefix-affinity routing with a load bound, per-turn episode checkpoints and resume, data-room-affine warm sandboxes, async checkpoints.",
}
INK, HI, BASE, QUIET, RUST = "#15181d", "#0f6b5c", "#9c5d12", "#b9c0c6", "#a23b2a"


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;")


def _svg(w: int, h: int, title: str, body: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{_esc(title)}" '
            f'font-family="Inter, Helvetica, Arial, sans-serif"><rect width="{w}" height="{h}" fill="#ffffff"/>'
            f'<text x="16" y="26" font-size="15" font-weight="600" fill="{INK}">{_esc(title)}</text>{body}</svg>\n')


def bars(rows: list[tuple[str, float, str]], title: str, fmt, w: int = 780, x0: int = 270) -> str:
    h = 46 + 30 * len(rows)
    mx = max(r[1] for r in rows) * 1.2 or 1
    body = ""
    for k, (label, v, tone) in enumerate(rows):
        y = 44 + 30 * k
        bw = (w - x0 - 100) * max(v, 0) / mx
        col = HI if tone == "lead" else BASE if tone == "base" else QUIET
        body += (f'<text x="{x0 - 10}" y="{y + 15}" font-size="13" text-anchor="end" fill="{INK}" font-weight="{600 if tone == "lead" else 400}">{_esc(label)}</text>'
                 f'<rect x="{x0}" y="{y + 3}" width="{max(bw, 1):.1f}" height="18" rx="3" fill="{col}"/>'
                 f'<text x="{x0 + bw + 8:.1f}" y="{y + 16}" font-size="13" fill="{INK}">{fmt(v)}</text>')
    return _svg(w, h, title, body)


def lines(series: list[tuple[str, list[tuple[float, float]], str, str]], title: str, target: float, w: int = 780, h: int = 320) -> str:
    l, r, t, b = 48, 190, 40, 36
    xmax = max(x for _, pts, _, _ in series for x, _ in pts)
    x = lambda v: l + (w - l - r) * v / xmax
    y = lambda v: h - b - (h - t - b) * v
    body = ""
    for g in (0, 0.25, 0.5, 0.75, 1.0):
        body += f'<line x1="{l}" x2="{w - r}" y1="{y(g):.1f}" y2="{y(g):.1f}" stroke="#e4e7ea"/><text x="{l - 8}" y="{y(g) + 4:.1f}" font-size="11" text-anchor="end" fill="#5b636b">{int(g * 100)}%</text>'
    for hr in range(0, int(xmax) + 1, 2):
        body += f'<text x="{x(hr):.1f}" y="{h - 14}" font-size="11" text-anchor="middle" fill="#5b636b">{hr} h</text>'
    body += f'<line x1="{l}" x2="{w - r}" y1="{y(target):.1f}" y2="{y(target):.1f}" stroke="{INK}" stroke-dasharray="3 4"/><text x="{w - r + 8}" y="{y(target) + 4:.1f}" font-size="11" fill="{INK}">target {int(target * 100)}%</text>'
    for name, pts, col, dash in series:
        body += f'<polyline fill="none" stroke="{col}" stroke-width="{3 if col == HI else 2}" stroke-dasharray="{dash}" points="{" ".join(f"{x(a):.1f},{y(c):.1f}" for a, c in pts)}"/>'
        body += f'<text x="{w - r + 8}" y="{y(pts[-1][1]) + 4:.1f}" font-size="12" fill="{col}">{_esc(name)}</text>'
    return _svg(w, h, title, body)


def heat(rows_by: dict[str, list[list[float]]], title: str, minutes: int = 120, w: int = 780, per: int = 2) -> str:
    """Decode-slot occupancy per replica, `per` minutes a cell, one panel per design."""
    rows_by = {k: [[sum(r[i:i + per]) / per for i in range(0, minutes, per)] for r in rows] for k, rows in rows_by.items()}
    cells = minutes // per
    cell = (w - 190) / cells
    rh, gap = 9, 28
    body, y0 = "", 44
    for name, rows in rows_by.items():
        body += f'<text x="16" y="{y0 + len(rows) * rh / 2 + 4:.1f}" font-size="13" fill="{INK}">{_esc(LABEL[name])}</text>'
        for i, row in enumerate(rows):
            for m, v in enumerate(row[:cells]):
                a = max(0.04, min(1.0, v))
                body += f'<rect x="{170 + m * cell:.2f}" y="{y0 + i * rh}" width="{cell + 0.2:.2f}" height="{rh - 1}" fill="{HI}" fill-opacity="{a:.2f}"/>'
        y0 += len(rows) * rh + gap
    for t in range(0, minutes + 1, 30):
        body += f'<text x="{170 + t / per * cell:.1f}" y="{y0 - 10}" font-size="11" text-anchor="middle" fill="#5b636b">{t} min</text>'
    return _svg(w, y0 + 4, title, body)


def _pct(v: float) -> str:
    return f"{round(100 * v)}%"


def render(root: pathlib.Path) -> None:
    res = root / "results"
    split = "heldout" if (res / "heldout.json").exists() else "dev"
    r = json.loads((res / f"{split}.json").read_text())
    cl = json.loads((res / f"claims-{split}.json").read_text()) if (res / f"claims-{split}.json").exists() else None
    D, X = r["designs"], r["derived"]
    f, s, a = D["fabric"], D["sync"], D["async_drain"]
    tone = lambda k: "lead" if k == "fabric" else "base" if k == "sync" else "other"
    charts = root / "docs" / "charts"
    charts.mkdir(parents=True, exist_ok=True)
    (charts / "steps.svg").write_text(bars([(LABEL[k], D[k]["steps_per_hour"], tone(k)) for k in ORDER], "Training steps per hour, same GPUs and budget", lambda v: f"{v:.1f}"))
    (charts / "utilisation.svg").write_text(bars([(LABEL[k], D[k]["slot_utilisation"], tone(k)) for k in ORDER], "Decode-slot utilisation on the inference replicas", _pct))
    (charts / "prefill.svg").write_text(bars([(LABEL[k], D[k]["prefill_tokens_m"], tone(k)) for k in ORDER], "Prefill tokens computed (millions)", lambda v: f"{v:.0f}M"))
    (charts / "evals.svg").write_text(lines([(LABEL[k], [(e["hour"], e["pass"]) for e in D[k]["evals"]], col, dash) for k, col, dash in
                                            [("sync", BASE, ""), ("async_drain", QUIET, "6 4"), ("fabric_no_partial", RUST, "2 3"), ("fabric", HI, "")]],
                                           "Held-out eval pass rate over wall-clock hours (mean of 3 seeds)", r.get("target", 0.72)))
    if "heat" in r:
        (charts / "occupancy.svg").write_text(heat({k: r["heat"][k] for k in ("sync", "async_drain", "fabric") if k in r["heat"]},
                                                   "Decode-slot occupancy per replica, first two hours (darker = busier)"))

    def row(k: str) -> str:
        d = D[k]
        name = f"**{LABEL[k]}**" if k == "fabric" else LABEL[k]
        tt = f"{d['hours_to_target']} h" if d["hours_to_target"] is not None else f"{d['target_reached']} of {len(r['seeds'])} seeds"
        return (f"| {name} | {d['steps_per_hour']:.1f} | {_pct(d['slot_utilisation'])} | {_pct(d['trainer_utilisation'])} | {_pct(d['final_pass'])} | {tt} "
                f"| {d['mean_lag']:.2f} / {d['max_lag']} | {d['prefill_tokens_m']:.0f}M | {d['wasted_gen_tokens_m']:.2f}M | {int(d['cold_starts']):,} |")

    findings = "- Every claim held." if cl and all(c["holds"] for c in cl["claims"]) else "\n".join(
        f"- ❌ **{c['id']}**: " + "; ".join(f"`{k['path']}` was {k['lhs']} against {k['op']} {k['rhs']}" for k in c["checks"] if not k["ok"])
        for c in (cl["claims"] if cl else []) if not c["holds"]) or "- Not evaluated yet."
    ex = next((e for e in r.get("examples", []) if len(e["versions"]) > 1 and e["reward"] >= 1), (r.get("examples") or [None])[0])
    vals = {
        "split": "held-out" if split == "heldout" else "dev",
        "run_note": ("The held-out seeds were run once, after the claims and the dev results were locked." if split == "heldout"
                     else "These are the dev seeds, used to build and tune; the held-out run has not happened yet."),
        "seeds": ", ".join(map(str, r["seeds"])), "hours": int(r["budget_hours"]),
        "table": "\n".join(row(k) for k in ORDER),
        "claims": "\n".join(f"- {'✅' if c['holds'] else '❌'} **{c['id']}**: {c['text']}" for c in cl["claims"]) if cl else "Not evaluated yet.",
        "held": f"{cl['held']} of {cl['total']}" if cl else "–", "findings": findings,
        "designs": "\n".join(f"- **{LABEL[k]}**: {NOTE.get(k, 'the fabric with this one part changed.')}" for k in ORDER),
        "sph_f": f"{f['steps_per_hour']:.1f}", "sph_s": f"{s['steps_per_hour']:.1f}", "sph_a": f"{a['steps_per_hour']:.1f}",
        "x_sync": f"{X['steps_ratio_vs_sync']:.1f}", "x_drain": f"{X['steps_ratio_vs_drain']:.2f}",
        "u_f": _pct(f["slot_utilisation"]), "u_s": _pct(s["slot_utilisation"]), "u_np": _pct(D["fabric_no_partial"]["slot_utilisation"]),
        "p_f": _pct(f["final_pass"]), "p_s": _pct(s["final_pass"]), "p_a": _pct(a["final_pass"]),
        "t_f": f["hours_to_target"], "target": _pct(r.get("target", 0.72)),
        "pre_ratio": _pct(X["prefill_ratio_vs_no_prefix"]), "pre_f": f"{f['prefill_tokens_m']:.0f}M", "pre_n": f"{D['fabric_no_prefix']['prefill_tokens_m']:.0f}M",
        "waste_ratio": _pct(X["failure_waste_ratio_vs_restart"]), "waste_share": f"{100 * X['failure_waste_share_restart']:.2f}%",
        "cold_f": int(f["cold_starts"]), "cold_s": f"{int(s['cold_starts']):,}", "sbx_s": f"{s['sandbox_hours']:.1f}", "sbx_f": f"{f['sandbox_hours']:.1f}",
        "lag_f": f["max_lag"], "lag_nb": D["fabric_no_bound"]["max_lag"], "pass_nb": _pct(D["fabric_no_bound"]["final_pass"]),
        "tr_f": _pct(f["trainer_utilisation"]), "ckpt_s": f"{s['checkpoint_minutes']:.1f}", "ckpt_f": f"{f['checkpoint_minutes']:.1f}",
        "lost_s": f"{s['steps_lost']:.1f}", "lost_f": f"{f['steps_lost']:.1f}", "seconds": round(r["seconds"] / 60),
        "ex_kind": ex["kind"] if ex else "", "ex_turns": ex["turns"] if ex else 0, "ex_versions": ", ".join(map(str, ex["versions"])) if ex else "",
        "ex_seconds": ex["seconds"] if ex else 0,
    }
    text = (root / "docs" / "README.template.md").read_text()
    for k, v in vals.items():
        text = text.replace("{{" + k + "}}", str(v))
    (root / "README.md").write_text(text)
