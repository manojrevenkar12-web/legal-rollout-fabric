# SKILLS.md

## Add a legal task
1. Generate it in `fabric/envs/tasks.py` (`make_task`, `truth`, `grade`) and add its weight to `configs/world.yml`.
2. Add a scripted agent for it in `fabric/policy/sim.py` that acts only on tool output.
3. Test the grader at both ends (a perfect answer scores 1, a wrong one less) and that the agent passes more often with more skill.
4. The environment version changes: rerun the dev study.

## Add a rollout-system design
Add it to `configs/designs.yml` using existing switches, or add a switch in `fabric/sim/cluster.py` with a test that isolates its effect (see `tests/test_sim.py`). Add it to `ORDER` and `LABEL` in `fabric/report/readme.py`.

## Connect a real model server
`LiveRollout(OpenAICompatClient(base_url, model), EpisodeCheckpoints(dir))`. The server must return the policy version in an `x-policy-version` header (or `policy_version` in the body) so turns are tagged.

## Regenerate reports
`python -m fabric.cli dev && python -m fabric.cli claims && python -m fabric.cli readme && python -m fabric.cli export`

## Run the held-out seeds (once)
`python -m fabric.cli lock`, commit, `python -m fabric.cli heldout`, regenerate reports, write up `HELDOUT_LOG.md`, commit.

## Refresh dashboard screenshots
`npx next build && npx next start -p 3100 &` then `CHROME=/usr/bin/google-chrome python scripts/screenshots.py http://localhost:3100`.
