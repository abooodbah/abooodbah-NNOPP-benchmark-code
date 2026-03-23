# Observed Runtime Layout

The observed benchmark scripts default to a repo-local runtime tree under `results/observed/batch_v1/`.

That tree is expected to contain:

- `raw_runs/` for per-repeat execution outputs
- `aggregate_runs/` for per-config aggregate summaries
- `slurm_logs/` when the Slurm submission helpers are used

The scripts in `tools/` treat this tree as disposable runtime state. It is intentionally excluded from version control and from this staged public bundle.
