import { int, one, pct } from "@/shared/format";
import type { Design } from "@/features/results/types";
import s from "./DesignsTable.module.css";

export function DesignsTable({ designs, lead, seeds }: { designs: Design[]; lead: string; seeds: number }) {
  return (
    <div className={s.wrap}>
      <table>
        <thead>
          <tr>
            <th>Design</th>
            <th className="num">Steps per hour</th>
            <th className="num">Slots busy</th>
            <th className="num">Trainer busy</th>
            <th className="num">Final eval pass</th>
            <th className="num">Hours to target</th>
            <th className="num">Max lag</th>
            <th className="num">Prefill tokens</th>
            <th className="num">Tokens lost to failures</th>
          </tr>
        </thead>
        <tbody>
          {designs.map((d) => (
            <tr key={d.id} className={d.id === lead ? s.lead : undefined}>
              <td><span className={s.name}>{d.label}</span><span className={s.note}>{d.note}</span></td>
              <td className="num">{one(d.steps_per_hour)}</td>
              <td className="num">{pct(d.slot_utilisation)}</td>
              <td className="num">{pct(d.trainer_utilisation)}</td>
              <td className="num">{pct(d.final_pass)}</td>
              <td className="num">{d.hours_to_target !== null ? one(d.hours_to_target) : `${d.target_reached} of ${seeds} seeds`}</td>
              <td className="num">{d.max_lag}</td>
              <td className="num">{int(d.prefill_tokens_m)}M</td>
              <td className="num">{d.wasted_gen_tokens_m.toFixed(2)}M</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
