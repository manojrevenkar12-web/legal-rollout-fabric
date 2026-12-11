"use client";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { useMemo, useState } from "react";
import { Empty } from "@/shared/ui/states";
import { motion as m } from "@/shared/tokens";
import { pct } from "@/shared/format";
import type { Episode } from "@/features/results/types";
import s from "./EpisodeBrowser.module.css";

const KINDS: [string, string][] = [["all", "All tasks"], ["coc_consent", "Change-of-control consents"], ["notice_deadline", "Notice deadline"],
  ["cap_review", "Liability-cap review"], ["chronology", "Chronology"]];

const show = (a: Record<string, unknown>) => {
  const { tool, ...args } = a;
  return `${String(tool)}(${Object.entries(args).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(", ")})`;
};

/** Episodes from the fabric run: the task, every tool call and what it returned, the reward, and which policy versions wrote it. */
export function EpisodeBrowser({ episodes }: { episodes: Episode[] }) {
  const [kind, setKind] = useState("all");
  const [open, setOpen] = useState<number | null>(null);
  const still = useReducedMotion();
  const counts = useMemo(() => Object.fromEntries(KINDS.map(([k]) => [k, k === "all" ? episodes.length : episodes.filter((e) => e.kind === k).length])), [episodes]);
  const shown = episodes.map((e, i) => ({ e, i })).filter(({ e }) => kind === "all" || e.kind === kind);
  return (
    <div>
      <div className={s.filters} role="group" aria-label="Filter episodes by task">
        {KINDS.map(([k, label]) => (
          <button key={k} className={s.filter} aria-pressed={kind === k} onClick={() => { setKind(k); setOpen(null); }}>
            {label} <span className={s.count}>{counts[k]}</span>
          </button>
        ))}
      </div>
      {shown.length === 0 ? (
        <Empty title="No sampled episodes of this task" detail="The browser keeps a 1% sample of the first seed's episodes. Pick another task." action={{ label: "Show all tasks", onClick: () => setKind("all") }} />
      ) : (
        <ul className={s.list}>
          {shown.map(({ e, i }) => {
            const isOpen = open === i;
            return (
              <li key={i} className={s.item}>
                <button className={s.head} aria-expanded={isOpen} onClick={() => setOpen(isOpen ? null : i)}>
                  <span className={s.task}>{e.task}</span>
                  <span className={s.meta}>{e.turns} turns, {e.seconds} s, {e.room_docs} documents</span>
                  <span className={s.versions} title="Policy versions that generated this episode">v{e.versions.join(", v")}</span>
                  <span className={e.reward >= 1 ? s.pass : s.miss}>{e.reward >= 1 ? "Passed" : `Reward ${pct(e.reward)}`}</span>
                </button>
                <AnimatePresence initial={false}>
                  {isOpen && (
                    <motion.ol className={s.steps} initial={still ? { opacity: 0 } : { height: 0, opacity: 0 }} animate={{ height: "auto", opacity: 1 }}
                      exit={still ? { opacity: 0 } : { height: 0, opacity: 0 }} transition={{ duration: m.standard, ease: m.move }}>
                      {e.steps.map((st, j) => (
                        <li key={j}><code className="mono">{show(st.action)}</code><pre className={`mono ${s.obs}`}>{st.observation}</pre></li>
                      ))}
                      {e.turns > e.steps.length && <li className={s.more}>{e.turns - e.steps.length} more turns not kept in the sample</li>}
                    </motion.ol>
                  )}
                </AnimatePresence>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
