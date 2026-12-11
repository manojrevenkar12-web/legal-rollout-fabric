# legal-rollout-fabric

**Rollout infrastructure for RL post-training of open-weight models on long-horizon legal work.** It runs agent episodes in reproducible data-room environments, keeps inference replicas busy while the trainer updates the weights, keeps the data fresh, and recovers from failures without regenerating work.

Post-training a model for agentic legal work is mostly an infrastructure problem. A due-diligence episode can take a hundred tool calls over a forty-document data room, while a deadline question takes six. In synchronous RL every batch waits for its slowest episode, so most GPUs sit idle most of the time. Fully asynchronous RL keeps them busy, but it trains on data from older policies, and it has to deal with replicas that die mid-episode and prompts that repeat the same 30,000-token data room thousands of times.

This repository builds those pieces and measures which of them matter:

- **Legal agent environments** (`fabric/envs`): data rooms of agreements with change-of-control, liability-cap, term and notice clauses written in varied wording. Tasks: change-of-control consents, a notice deadline, a liability-cap playbook review and a chronology. Tools: search (paged), open, `calc` and submit; `calc` evaluates date arithmetic in a sandbox with an AST allow-list plus a subprocess with CPU, memory, file and time limits. The graders are exact: F1 over cited clauses, or exact dates and order. An episode is reproducible from its environment version (a hash of the environment code) and task id.
- **Rollout fabric** (`fabric/rollout`):
  - **In-flight weight updates with per-turn version tags (partial rollouts).** A long episode keeps going across updates, and the trainer knows which policy produced each turn.
  - **Staleness-bounded admission.** New episodes start only if they can be trained within the bound.
  - **Prefix-affinity routing.** Episodes on the same data room share a replica's KV prefix cache, with a load bound so no replica queues while another idles.
  - **Per-turn episode checkpoints.** A dead worker's episode resumes elsewhere by replaying its recorded actions through the deterministic environment.
  - **Retries.** Failed model calls are retried with idempotency keys.
  - **An asyncio live runner** that talks to any OpenAI-compatible server (vLLM, SGLang).
- **Training side** (`fabric/train`, `fabric/data`):
  - a real GRPO loop in PyTorch: group sampling with behaviour log-probs and policy versions, zero-advantage groups filtered, a clipped ratio objective over several epochs, and token-level averaging;
  - checkpoints that are atomic, hashed and resumed bit for bit;
  - a content-addressed trajectory store with lineage (environment version, policy versions, seed).
- **The team's tools** (`fabric/service`, `app`):
  - a FastAPI service to launch and track runs and browse evals and datasets;
  - a Next.js dashboard with the results, a replica-occupancy view and an episode browser.

## Results ({{split}})

{{run_note}} Every design ran on seeds {{seeds}} with the same cluster: 8 inference replicas of 4 GPUs with 16 decode slots each, a 32-GPU trainer, {{hours}} hours of wall clock, the same task stream, the same replica and trainer failures and the same keyed luck. Numbers are means over the seeds.

| Design | Steps per hour | Slot utilisation | Trainer busy | Final eval pass | Time to {{target}} | Mean / max lag | Prefill tokens | Tokens lost to failures | Cold sandbox starts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{{table}}

![Training steps per hour](docs/charts/steps.svg)

![Eval pass rate over time](docs/charts/evals.svg)

![Decode-slot occupancy per replica](docs/charts/occupancy.svg)

![Decode-slot utilisation](docs/charts/utilisation.svg)

The dashboard (`npm run dev`) shows the same study, with hover readouts and an episode browser:

![Dashboard: occupancy per replica](docs/screens/occupancy.png)

![Dashboard: episode browser](docs/screens/episodes.png)

![Prefill tokens computed](docs/charts/prefill.svg)

What the numbers say:

- **The fabric trains {{x_sync}} times faster than synchronous RL** ({{sph_f}} against {{sph_s}} steps an hour). Synchronous RL keeps decode slots busy {{u_s}} of the time, because every batch waits for its longest episode; the fabric keeps them busy {{u_f}}. It reaches a {{target}} held-out pass rate in {{t_f}} hours and ends at {{p_f}}, against {{p_s}} for synchronous RL.
- **In-flight updates are the biggest single lever.** The same fabric that drains replicas before loading new weights keeps slots busy only {{u_np}} of the time, because one long episode holds a whole replica. A plain async system with draining gets {{sph_a}} steps an hour and ends at {{p_a}}; the fabric gets {{x_drain}} times its steps.
- **Prefix-affinity routing computes {{pre_ratio}} of the prefill tokens** of least-loaded routing ({{pre_f}} against {{pre_n}}), and costs no steps.
- **Resume loses {{waste_ratio}} of the tokens that restarting loses** when replicas fail. At one failure an hour, though, even restarting wastes only {{waste_share}} of generated tokens (see Limits).
- **Warm sandboxes:** {{cold_f}} cold starts against {{cold_s}} for synchronous RL ({{sbx_f}} sandbox-hours of start-up against {{sbx_s}}).
- **Staleness stays bounded:** no trained sample lags by more than {{lag_f}} versions; without the bound, the maximum is {{lag_nb}}. The bound has a price, and the occupancy chart shows it: while the trainer restarts after a failure, the fabric stops starting episodes rather than generate data it could not train on in time.
- **Checkpoints:** asynchronous snapshots every 5 steps cost the fabric {{ckpt_f}} trainer-minutes per run and lost {{lost_f}} steps on average to trainer failures. Blocking checkpoints every 25 steps cost synchronous RL {{ckpt_s}} minutes over its far fewer steps and lost {{lost_s}}.

A typical episode from the dashboard's browser: a {{ex_kind}} task that took {{ex_turns}} turns and {{ex_seconds}} seconds, generated by policy versions {{ex_versions}}. It is one trajectory, trained with per-turn importance weights.

## Pre-registered claims: {{held}} held

Written in `configs/claims.yml` and locked by hash (`results/heldout.lock`) before the held-out seeds were run.

{{claims}}

Findings from the claims:

{{findings}}

## Limits

- **The cluster and the learning are simulated; the environments are not.** Inference timing (continuous batching, prefill competing with decode, KV prefix caching), tool latency, failures and the effect of a step on the policy's skill are stated models in `configs/` and `fabric/sim`. The episodes are real: a scripted agent works the real environments through the real tools, so horizons, context lengths and rewards come from the tasks. The systems results (steps, utilisation, prefill, waste, lag) are what this study supports. The learning curves only illustrate them, because the skill model is mine.
- **The staleness bound rarely binds here.** The trainer keeps up with generation, so removing the bound changes the final pass rate very little ({{pass_nb}} against {{p_f}}). The bound matters in backlogs, such as after a trainer restart; this cluster rarely has them.
- **Failures cost little at this rate.** One replica failure an hour wastes under 1% of tokens even with restarts. Resume matters more for longer episodes, larger replicas and spot capacity.
- **The trainer is idle {{tr_f}} of the time.** The fabric is bound by inference, and the GPU split between trainer and replicas is not tuned; an autoscaler that moves GPUs between them is the next lever.
- **The synchronous baseline does not truncate horizons and does not colocate training with inference.** Both would narrow its gap.
- **The GRPO trainer is real but tiny.** It is a linear policy on CPU that shows the loop, the objective and resume; it is not the model in the simulation.

## Designs

{{designs}}

## Run it

```bash
pip install -r requirements.txt                       # numpy-free; torch is optional (GRPO tests)
python -m pytest -q                                   # environments, sandbox, router, buffer, live runner, simulation, store, service, study
python -m fabric.cli dev                              # 7 designs x 3 seeds x {{hours}} h simulated (about {{seconds}} minutes on 2 cores)
python -m fabric.cli claims                           # check the claims on dev
python -m fabric.cli readme && python -m fabric.cli export
python -m fabric.cli serve                            # run service on :8000 (POST /runs, GET /runs/{id}/evals, /datasets)
npm ci && npm run dev                                 # dashboard on :3000
```

The live runner against a real server:

```python
from fabric.rollout.live import LiveRollout, OpenAICompatClient, EpisodeCheckpoints
runner = LiveRollout(OpenAICompatClient("http://vllm:8000", "legal-policy"), EpisodeCheckpoints("ckpt/episodes"), concurrency=256)
```

## Repository

| Path | What it is |
|---|---|
| `fabric/envs` | Data rooms, tasks, graders, the environment and the sandboxed calc tool |
| `fabric/rollout` | Router, staleness-bounded group buffer, live asyncio runner with retries and resume |
| `fabric/sim` | The discrete-event cluster simulation and the stated learning model |
| `fabric/train`, `fabric/data` | GRPO in PyTorch, checkpoint manager, trajectory store |
| `fabric/service` | FastAPI run service over SQLite |
| `fabric/study`, `fabric/report` | The study, claims, reproduction check, README and dashboard data |
| `app`, `features`, `shared` | Next.js dashboard; tokens in `shared/tokens.ts` |
| `docs/adr`, `HELDOUT_LOG.md` | Decisions and the record of the held-out run |

README.md is generated from `docs/README.template.md`; do not edit it by hand.
