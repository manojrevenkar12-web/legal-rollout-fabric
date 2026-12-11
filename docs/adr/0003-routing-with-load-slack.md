# 0003: Prefix-affinity routing with an absolute load slack

**Decision.** An episode goes to its data room's first choice in rendezvous-hash order, among the replicas whose load is within 2 episodes of the least-loaded one.

**Why.** Tasks on one data room share a prompt prefix of up to 30,000 tokens, and so do all samples of a GRPO group, so affinity saves most prefill. The first version used a relative bound (consistent hashing with bounded loads, cap = 1.25 x average). With long episodes, a 25% overload persisted for minutes: hot replicas queued while cold ones idled, and the fabric lost 8% of its decode utilisation to the routing meant to save compute. With the absolute slack, it computes half the prefill tokens and loses no steps.

**Also found while building this:** an episode restarted after a replica failure began at epoch 0 again, so events still queued for its previous attempt woke it up, and slots went negative. Restarting therefore looked faster than resuming. A test now checks that failures never add capacity.
