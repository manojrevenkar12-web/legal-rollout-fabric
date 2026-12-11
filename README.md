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

## Results (held-out)

The held-out seeds were run once, after the claims and the dev results were locked. Every design ran on seeds 73, 74, 75 with the same cluster: 8 inference replicas of 4 GPUs with 16 decode slots each, a 32-GPU trainer, 8 hours of wall clock, the same task stream, the same replica and trainer failures and the same keyed luck. Numbers are means over the seeds.

| Design | Steps per hour | Slot utilisation | Trainer busy | Final eval pass | Time to 72% | Mean / max lag | Prefill tokens | Tokens lost to failures | Cold sandbox starts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Synchronous RL | 6.5 | 13% | 12% | 37% | 0 of 3 seeds | 0.00 / 0 | 38M | 0.09M | 8,432 |
| Async, drain to update | 17.2 | 40% | 33% | 66% | 0 of 3 seeds | 1.44 / 7 | 64M | 0.43M | 23,192 |
| Fabric, drain to update | 17.7 | 42% | 33% | 68% | 0 of 3 seeds | 1.41 / 4 | 49M | 0.12M | 40 |
| Fabric, no staleness bound | 28.8 | 93% | 56% | 80% | 6.0 h | 1.40 / 11 | 78M | 0.08M | 40 |
| Fabric, least-loaded routing | 27.5 | 94% | 53% | 80% | 6.0 h | 1.23 / 4 | 156M | 0.08M | 40 |
| Fabric, restart on failure | 28.0 | 93% | 54% | 81% | 6.0 h | 1.24 / 4 | 73M | 0.84M | 40 |
| **Fabric (all of it)** | 28.1 | 93% | 55% | 81% | 6.0 h | 1.25 / 4 | 77M | 0.08M | 40 |

![Training steps per hour](docs/charts/steps.svg)

![Eval pass rate over time](docs/charts/evals.svg)

![Decode-slot occupancy per replica](docs/charts/occupancy.svg)

![Decode-slot utilisation](docs/charts/utilisation.svg)

The dashboard (`npm run dev`) shows the same study, with hover readouts and an episode browser:

![Dashboard: occupancy per replica](docs/screens/occupancy.png)

![Dashboard: episode browser](docs/screens/episodes.png)

![Prefill tokens computed](docs/charts/prefill.svg)

What the numbers say:

- **The fabric trains 4.3 times faster than synchronous RL** (28.1 against 6.5 steps an hour). Synchronous RL keeps decode slots busy 13% of the time, because every batch waits for its longest episode; the fabric keeps them busy 93%. It reaches a 72% held-out pass rate in 6.0 hours and ends at 81%, against 37% for synchronous RL.
- **In-flight updates are the biggest single lever.** The same fabric that drains replicas before loading new weights keeps slots busy only 42% of the time, because one long episode holds a whole replica. A plain async system with draining gets 17.2 steps an hour and ends at 66%; the fabric gets 1.63 times its steps.
- **Prefix-affinity routing computes 49% of the prefill tokens** of least-loaded routing (77M against 156M), and costs no steps.
- **Resume loses 10% of the tokens that restarting loses** when replicas fail. At one failure an hour, though, even restarting wastes only 0.41% of generated tokens (see Limits).
- **Warm sandboxes:** 40 cold starts against 8,432 for synchronous RL (4.9 sandbox-hours of start-up against 18.7).
- **Staleness stays bounded:** no trained sample lags by more than 4 versions; without the bound, the maximum is 11. The bound has a price, and the occupancy chart shows it: while the trainer restarts after a failure, the fabric stops starting episodes rather than generate data it could not train on in time.
- **Checkpoints:** asynchronous snapshots every 5 steps cost the fabric 4.5 trainer-minutes per run and lost 1.3 steps on average to trainer failures. Blocking checkpoints every 25 steps cost synchronous RL 2.5 minutes over its far fewer steps and lost 2.0.

A typical episode from the dashboard's browser: a cap_review task that took 13 turns and 70 seconds, generated by policy versions 0, 1. It is one trajectory, trained with per-turn importance weights.

## Pre-registered claims: 10 of 10 held

Written in `configs/claims.yml` and locked by hash (`results/heldout.lock`) before the held-out seeds were run.

- ✅ **fabric_trains_far_faster_than_sync**: On the same GPUs and budget, the fabric completes at least 3 times as many training steps as synchronous RL, and its final eval pass rate is at least 30 points higher.
- ✅ **only_the_fabric_reaches_target**: The fabric reaches the target eval pass rate within 8 hours on every seed; synchronous RL reaches it on none.
- ✅ **inflight_updates_remove_drain_bubbles**: Updating weights in flight (partial rollouts) instead of draining replicas raises decode-slot utilisation by at least 30 points and gives at least 1.4 times the steps of a plain async system.
- ✅ **prefix_routing_halves_prefill**: Prefix-affinity routing computes at most 60% of the prefill tokens of least-loaded routing, without costing training steps (at least 98% as many).
- ✅ **resume_saves_failed_work**: Resuming episodes from per-turn checkpoints loses at most 25% of the generated tokens that restarting them loses when replicas fail.
- ✅ **warm_sandboxes_remove_cold_starts**: With data-room-affine warm sandboxes, at most 1% of episodes pay a cold sandbox start.
- ✅ **staleness_stays_bounded**: No trained sample in the fabric lags the trainer by more than 4 policy versions.
- ✅ **limit_bound_rarely_binds**: Limit: while the trainer keeps up, the staleness bound changes the final eval pass rate by at most 3 points; it matters in backlogs, which this cluster rarely has.
- ✅ **limit_failures_cost_little**: Limit: at one replica failure an hour, even restarting episodes from scratch wastes under 1% of generated tokens.
- ✅ **limit_trainer_idles**: Limit: the fabric is bound by inference; its trainer is busy at most 70% of the time, because the GPU split between trainer and replicas is not tuned.

Findings from the claims:

- Every claim held.

## Limits

- **The cluster and the learning are simulated; the environments are not.** Inference timing (continuous batching, prefill competing with decode, KV prefix caching), tool latency, failures and the effect of a step on the policy's skill are stated models in `configs/` and `fabric/sim`. The episodes are real: a scripted agent works the real environments through the real tools, so horizons, context lengths and rewards come from the tasks. The systems results (steps, utilisation, prefill, waste, lag) are what this study supports. The learning curves only illustrate them, because the skill model is mine.
- **The staleness bound rarely binds here.** The trainer keeps up with generation, so removing the bound changes the final pass rate very little (80% against 81%). The bound matters in backlogs, such as after a trainer restart; this cluster rarely has them.
- **Failures cost little at this rate.** One replica failure an hour wastes under 1% of tokens even with restarts. Resume matters more for longer episodes, larger replicas and spot capacity.
- **The trainer is idle 55% of the time.** The fabric is bound by inference, and the GPU split between trainer and replicas is not tuned; an autoscaler that moves GPUs between them is the next lever.
- **The synchronous baseline does not truncate horizons and does not colocate training with inference.** Both would narrow its gap.
- **The GRPO trainer is real but tiny.** It is a linear policy on CPU that shows the loop, the objective and resume; it is not the model in the simulation.

## Designs

- **Synchronous RL**: generate a batch, wait for its slowest episode, train, broadcast weights with generation stopped.
- **Async, drain to update**: generation never waits for the trainer; a replica loads new weights after draining its episodes. No staleness bound, least-loaded routing, episodes restart on failure, cold sandboxes, blocking checkpoints.
- **Fabric, drain to update**: the fabric with this one part changed.
- **Fabric, no staleness bound**: the fabric with this one part changed.
- **Fabric, least-loaded routing**: the fabric with this one part changed.
- **Fabric, restart on failure**: the fabric with this one part changed.
- **Fabric (all of it)**: in-flight weight updates with per-turn version tags (partial rollouts), staleness-bounded admission, prefix-affinity routing with a load bound, per-turn episode checkpoints and resume, data-room-affine warm sandboxes, async checkpoints.

## Run it

```bash
pip install -r requirements.txt                       # numpy-free; torch is optional (GRPO tests)
python -m pytest -q                                   # environments, sandbox, router, buffer, live runner, simulation, store, service, study
python -m fabric.cli dev                              # 7 designs x 3 seeds x 8 h simulated (about 6 minutes on 2 cores)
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
