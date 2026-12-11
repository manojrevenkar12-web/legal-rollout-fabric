# 0002: In-flight weight updates with a staleness bound

**Decision.** Replicas load new weights immediately, pausing a few seconds while weights are pushed. Episodes in flight continue with the new weights, and every turn is tagged with the version that generated it. New episodes are admitted only while in-flight plus waiting samples could be trained within the bound (2 versions); a group whose oldest turn lags by more than bound + 2 is dropped.

**Why.** With episodes from 6 to 100+ turns, draining a replica before an update holds all its slots for its longest episode. In the study that alone halves slot utilisation. Without a bound, a backlog (after a trainer restart, say) turns into training on data many versions old.

**Cost.** Mixed-version trajectories need per-turn importance weights. The bound idles generation during trainer outages, which is visible in the occupancy chart. While the trainer keeps up, the bound barely changes the results (a limit claim).
