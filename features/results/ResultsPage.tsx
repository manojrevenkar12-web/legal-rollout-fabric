"use client";
import { ClaimsList } from "@/features/claims/ClaimsList";
import { DesignsTable } from "@/features/designs/DesignsTable";
import { EpisodeBrowser } from "@/features/episodes/EpisodeBrowser";
import { EvalChart } from "@/features/evals/EvalChart";
import { Occupancy } from "@/features/occupancy/Occupancy";
import { one, pct } from "@/shared/format";
import { Empty, ErrorState, Loading } from "@/shared/ui/states";
import { useJson } from "@/shared/useJson";
import type { Results } from "./types";
import s from "./ResultsPage.module.css";

export function ResultsPage({ url = "/data/results.json" }: { url?: string }) {
  const r = useJson<Results>(url);
  if (r.state === "loading") return <Loading lines={7} label="Loading the study" />;
  if (r.state === "error") return <ErrorState title="The study results did not load" detail={`${r.message}. Run python -m fabric.cli export to write them.`} onRetry={r.retry} />;
  const d = r.data;
  if (!d.designs.length) return <Empty title="No study results yet" detail="Run python -m fabric.cli dev, then python -m fabric.cli export." />;
  const by = Object.fromEntries(d.designs.map((x) => [x.id, x]));
  const f = by.fabric!, sy = by.sync!, dr = by.async_drain!;
  return (
    <>
      <h1 className={s.title}>Where the GPU time goes in RL post-training on legal agent tasks</h1>
      <p className={s.intro}>
        Seven rollout systems ran the same {d.hours}-hour job on the same simulated cluster, with the same tasks and the same failures. Synchronous RL waits
        for each batch's slowest episode. The fabric updates weights in flight, bounds staleness, routes by data room and resumes episodes after failures.
      </p>
      {Object.keys(d.heat).length > 0 && <Occupancy heat={d.heat} designs={d.designs} />}

      <section aria-labelledby="h-evals">
        <h2 id="h-evals">Busy GPUs become training steps, and steps become a better model</h2>
        <p className="lede">
          The fabric ran {one(f.steps_per_hour)} training steps an hour, against {one(sy.steps_per_hour)} for synchronous RL and {one(dr.steps_per_hour)} for
          async with draining. It reached a {pct(d.target)} held-out pass rate in {f.hours_to_target !== null ? `${one(f.hours_to_target)} hours` : "under the budget on some seeds"} and
          ended at {pct(f.final_pass)}; synchronous RL ended at {pct(sy.final_pass)}. The skill model behind these curves is stated in the README; the step counts are what the systems produced.
        </p>
        <EvalChart designs={d.designs} target={d.target} />
      </section>

      <section aria-labelledby="h-designs">
        <h2 id="h-designs">Seven designs, mean of {d.seeds.length} seeds</h2>
        <p className="lede">Each ablation removes one part of the fabric. These are the {d.split === "heldout" ? "held-out" : "dev"} seeds ({d.seeds.join(", ")}).</p>
        <DesignsTable designs={d.designs} lead={d.lead} seeds={d.seeds.length} />
      </section>

      <section aria-labelledby="h-episodes">
        <h2 id="h-episodes">Episodes, as the trainer sees them</h2>
        <p className="lede">A sample of episodes from the fabric run. Each is a real environment episode: tool calls, what the tools returned, the grader's reward and the policy versions that wrote it.</p>
        <EpisodeBrowser episodes={d.examples} />
      </section>

      <section aria-labelledby="h-claims">
        <h2 id="h-claims">{d.held} of {d.total} pre-registered claims held</h2>
        <p className="lede">The claims were locked by hash before the held-out seeds were run. A failed claim stays failed.</p>
        <ClaimsList claims={d.claims} />
      </section>
    </>
  );
}
