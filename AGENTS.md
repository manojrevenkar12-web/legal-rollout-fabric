# AGENTS.md

## Fast feedback

```bash
python -m pytest -q                 # about 80 s; the GRPO tests run only where torch is installed
npx tsc --noEmit && npx vitest run  # dashboard
python -m fabric.cli claims         # claims against the committed dev results
```

## Invariants

1. **Environments hold no randomness and record their version.** An episode is reproducible from (environment version, task id). A change to `fabric/envs` changes `env_version()`, and the live runner refuses to resume an episode recorded under another version.
2. **Agent code never escapes the sandbox.** `calc` expressions pass the AST allow-list in `fabric/envs/sandbox.py`; the live runner evaluates them in a limited subprocess. Never widen the allow-list without a test that shows the escape it could open is still closed.
3. **Every generated turn carries its policy version.** The buffer, the staleness bound and importance weighting depend on it.
4. **All designs share the same luck.** Randomness is keyed (`fabric/keyed.py`) by seed and decision point, never by call order; failures are scheduled per seed before a run starts.
5. **The simulation is deterministic.** The same configs and seed give identical results; CI reruns the dev study and requires an exact match. A cancelled event is recognised by its epoch, and an episode restarted after a failure carries its epoch on (a test guards this).
6. **Settings live in config.** Cluster, world, designs and claims are in `configs/*.yml`.
7. **Generated files are generated.** `README.md`, `docs/charts/*.svg`, `public/data/results.json` and `results/*.json` come from `python -m fabric.cli`.
8. **Held-out runs once.** `lock` hashes the claims and dev results; `heldout` refuses without a matching lock and refuses a second run. A failed claim is reported, never rewritten.

## Conventions

- Python 3.13, standard library first; FastAPI for the service; PyTorch only in `fabric/train/grpo.py`.
- Dashboard: Next.js, feature folders under `features/`, tokens in `shared/tokens.ts`, loading/error/empty states on every data view, `motion/react` with reduced motion respected.
- Commits: author Manoj Kumar Prakash; message says what changed and why.
