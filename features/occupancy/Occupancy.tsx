"use client";
import { motion, useReducedMotion } from "motion/react";
import { useState } from "react";
import { color, motion as m } from "@/shared/tokens";
import { pct } from "@/shared/format";
import type { Design } from "@/features/results/types";
import s from "./Occupancy.module.css";

const ROWS = ["sync", "async_drain", "fabric"];
const CELL_MIN = 2;

/** Where the GPU time goes: decode-slot occupancy per replica, one band per design, on the same failures and luck. */
export function Occupancy({ heat, designs }: { heat: Record<string, number[][]>; designs: Design[] }) {
  const still = useReducedMotion();
  const [hover, setHover] = useState<{ d: string; r: number; c: number } | null>(null);
  const rows = ROWS.filter((k) => heat[k]?.length);
  const cells = heat[rows[0] ?? ""]?.[0]?.length ?? 0;
  const W = 900, cw = W / Math.max(cells, 1), rh = 10, gap = 26;
  const by = Object.fromEntries(designs.map((d) => [d.id, d]));
  let y = 0;
  const bands = rows.map((k) => { const top = y; y += heat[k]!.length * rh + gap; return { k, top }; });
  const H = y - gap;
  const v = hover ? heat[hover.d]?.[hover.r]?.[hover.c] ?? 0 : null;
  return (
    <figure className={s.figure}>
      <div className={s.grid}>
        <div className={s.labels}>
          {bands.map(({ k, top }) => (
            <div key={k} className={s.label} style={{ top, height: heat[k]!.length * rh }}>
              <span className={s.name}>{by[k]?.label}</span>
              <span className={s.util}>{pct(by[k]?.slot_utilisation ?? 0)} busy</span>
            </div>
          ))}
        </div>
        <svg viewBox={`0 0 ${W} ${H}`} className={s.svg} role="img" preserveAspectRatio="none" style={{ height: H }}
          aria-label="Decode-slot occupancy per inference replica over the first four hours, for synchronous RL, async with draining, and the fabric"
          onMouseLeave={() => setHover(null)}
          onMouseMove={(e) => {
            const b = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
            const px = ((e.clientX - b.left) / b.width) * W, py = ((e.clientY - b.top) / b.height) * H;
            const band = bands.find(({ k, top }) => py >= top && py < top + heat[k]!.length * rh);
            setHover(band ? { d: band.k, r: Math.floor((py - band.top) / rh), c: Math.min(cells - 1, Math.floor(px / cw)) } : null);
          }}>
          <defs>
            <clipPath id="sweep">
              <motion.rect x={0} y={0} height={H} initial={still ? { width: W } : { width: 0 }} animate={{ width: W }}
                transition={{ duration: still ? 0 : m.sweep, ease: m.move, delay: still ? 0 : 0.2 }} />
            </clipPath>
          </defs>
          <g clipPath="url(#sweep)">
            {bands.map(({ k, top }) => heat[k]!.map((row, r) => row.map((x, c) => (
              <rect key={`${k}-${r}-${c}`} x={c * cw} y={top + r * rh} width={cw + 0.3} height={rh - 1.5}
                fill={color.fabric} fillOpacity={Math.max(0.05, Math.min(1, x))} />
            ))))}
          </g>
          {hover && <rect x={hover.c * cw} y={bands.find((b) => b.k === hover.d)!.top + hover.r * rh} width={cw} height={rh - 1.5} fill="none" stroke={color.ink} strokeWidth={1.5} />}
        </svg>
      </div>
      <div className={s.axis} aria-hidden><span>0 min</span><span>{(cells * CELL_MIN) / 2} min</span><span>{cells * CELL_MIN} min</span></div>
      <p className={s.readout} aria-live="polite">
        {hover && v !== null
          ? `${by[hover.d]?.label}, replica ${hover.r + 1}, minutes ${hover.c * CELL_MIN}–${(hover.c + 1) * CELL_MIN}: ${pct(v)} of decode slots busy`
          : "Each row is an inference replica; each cell two minutes. Darker means more of its 16 decode slots were generating. Point at a cell for its value."}
      </p>
    </figure>
  );
}
