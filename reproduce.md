# Reproduction Guide

This bundle supports three code paths: deterministic literature-mode scoring, observed benchmark execution, and judge-adapter training. The code is staged so each path can be understood and exercised without exposing the private project workspace.

## Environment Setup

Install the Python packages listed in `environments/requirements.txt`. The observed benchmark path also expects a CUDA-capable PyTorch build and, when needed, DeepSpeed plus the local runtime tools available on the target machine.

## Deterministic Literature Mode

1. Prepare local corpus manifests and source PDFs outside this repository.
2. Build packet and evidence-card exports with:

```bash
python tools/build_focal_packets.py
python tools/build_auxiliary_packets.py
```

3. Run the deterministic engine:

```bash
python tools/run_deterministic_engine.py
```

4. Verify the engine reference remains stable:

```bash
python -m unittest tests/test_deterministic_engine_reference.py
```

The deterministic scripts write into `results/deterministic/` by default and expect packet bundles under `artifacts/focal/` and `artifacts/auxiliary/`.

## Observed Benchmark Execution

The observed path is designed for local or cluster execution on hardware you control. The helper assets live under `tools/assets/observed/`, including the execution matrix, smoke-test helpers, bootstrap script, telemetry profile, and Slurm templates.

The usual sequence is:

1. Materialize the observed artifact layout with `tools/materialize_mature_stack_artifacts.py`.
2. Run a smoke pass with `tools/run_smoke_unit.py`.
3. Launch or submit benchmark units with `tools/launch_observed_batch.py` or `tools/submit_slurm_units.py`.
4. Aggregate results with `tools/aggregate_observed_results.py`.
5. Validate and summarize the realized run tree with `tools/validate_experiment_artifacts.py` and `tools/summarize_postrun.py`.

The staged repo does not ship public benchmark results. It only provides the harness and templates needed to regenerate them.

## Judge Adapter Utilities

The judge-adapter scripts assume a rebuilt public-safe dataset bundle, not the private internal training bundle. Once that dataset exists, the expected flow is:

```bash
python tools/build_judge_dataset.py
python tools/train_judge_adapter.py
python tools/evaluate_judge_adapter.py
python tools/summarize_judge_runs.py
```

These scripts write under `datasets/judge/`, `artifacts/judge_adapters/`, and `results/judge/` by default.
