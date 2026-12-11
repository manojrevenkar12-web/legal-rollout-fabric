# 0001: Real environments, simulated cluster

**Decision.** The environments, tools, graders, sandbox, router, buffer, live runner, checkpoints, store, service and GRPO loop are real code. The GPU cluster and the effect of a training step on the policy are simulated, as a discrete-event model whose parameters are in `configs/`.

**Why.** The question is which rollout-system choices matter for long-horizon agentic RL, and that needs many 8-hour runs of seven designs on identical failures and luck. That is not affordable on GPUs here, and on GPUs it would not be repeatable. Driving the simulation with real episodes (real horizons, context lengths and rewards from the tasks) keeps the workload honest, which is where simulations usually go wrong.

**Cost.** Systems numbers depend on the timing model: continuous-batching slowdown, prefill competing with decode, and tool latency. The learning curves depend on a skill model I chose. The README says both.
