"use client";
import { useState } from "react";
import { color, designColor } from "@/shared/tokens";
import { pct } from "@/shared/format";
import type { Design } from "@/features/results/types";
import s from "./EvalChart.module.css";

const SHOW = [{ id: "sync", dash: "" }, { id: "async_drain", dash: "6 4" }, { id: "fabric_no_partial", dash: "2 3" }, { id: "fabric", dash: "" }];
const W = 760, H = 300, P = { l: 44, r: 170, t: 14, b: 30 };

export function EvalChart({ designs, target }: { designs: Design[]; target: number }) {
  const [hover, setHover] = useState<number | null>(null);
  const by = Object.fromEntries(designs.map((d) => [d.id, d]));
  const series = SHOW.filter((x) => by[x.id]).map((x) => ({ ...x, d: by[x.id]!, col: x.id === "fabric_no_partial" ? color.fail : designColor(x.id) }));
  const pts = series[0]?.d.evals ?? [];
  const xmax = pts.at(-1)?.hour ?? 1;
  const x = (h: number) => P.l + ((W - P.l - P.r) * h) / xmax;
  const y = (v: number) => H - P.b - (H - P.t - P.b) * v;
  const at = hover ?? pts.length - 1;
  return (
    <figure className={s.figure}>
      <ul className={s.legend} aria-label="Legend">
        {series.map((sr) => <li key={sr.id}><svg width="22" height="8" aria-hidden><line x1="0" x2="22" y1="4" y2="4" stroke={sr.col} strokeWidth="2" strokeDasharray={sr.dash} /></svg>{sr.d.label}</li>)}
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} className={s.svg} role="img" aria-label="Held-out eval pass rate by wall-clock hour for four designs" onMouseLeave={() => setHover(null)}>
        {[0, 0.25, 0.5, 0.75, 1].map((g) => (
          <g key={g}><line x1={P.l} x2={W - P.r} y1={y(g)} y2={y(g)} stroke={color.line} /><text x={P.l - 8} y={y(g) + 4} textAnchor="end" className={s.tick}>{Math.round(g * 100)}%</text></g>
        ))}
        {pts.filter((p) => Number.isInteger(p.hour) && p.hour % 2 === 0).map((p) => <text key={p.hour} x={x(p.hour)} y={H - 8} textAnchor="middle" className={s.tick}>{p.hour} h</text>)}
        <line x1={P.l} x2={W - P.r} y1={y(target)} y2={y(target)} stroke={color.ink} strokeDasharray="3 4" />
        <text x={W - P.r + 8} y={y(target) + 4} className={s.end}>target {pct(target)}</text>
        {hover !== null && <line x1={x(pts[hover]!.hour)} x2={x(pts[hover]!.hour)} y1={P.t} y2={H - P.b} stroke={color.inkSoft} strokeDasharray="2 3" />}
        {series.map((sr) => (
          <g key={sr.id}>
            <polyline fill="none" stroke={sr.col} strokeWidth={sr.id === "fabric" ? 2.5 : 2} strokeDasharray={sr.dash} points={sr.d.evals.map((e) => `${x(e.hour)},${y(e.pass)}`).join(" ")} />
            <circle cx={x(sr.d.evals[at]!.hour)} cy={y(sr.d.evals[at]!.pass)} r="4" fill={sr.col} stroke={color.panel} strokeWidth="2" />
          </g>
        ))}
        {pts.map((p, i) => (
          <rect key={i} x={x(p.hour) - (W - P.l - P.r) / (2 * Math.max(pts.length - 1, 1))} y={P.t} width={(W - P.l - P.r) / Math.max(pts.length - 1, 1)} height={H - P.t - P.b} fill="transparent" onMouseEnter={() => setHover(i)} />
        ))}
      </svg>
      <div className={s.readout} aria-live="polite">
        <b>{pts[at] ? `${pts[at]!.hour} h` : ""}</b>
        {series.map((sr) => <span key={sr.id}>{sr.d.label} <b>{pct(sr.d.evals[at]?.pass ?? 0)}</b></span>)}
      </div>
    </figure>
  );
}
