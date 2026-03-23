# NNoPP Benchmark Code Bundle

This repository includes the code surface for the NNoPP benchmark. It includes the deterministic literature-mode engine, the observed execution harness, the judge-adapter training utilities, and the minimal documentation needed to understand how those it all ties together.

The bundle only provides code. It does not redistribute source PDFs, blinded focal labels, raw runtime logs, or private project-management state. Inputs such as corpus manifests, packet/card exports, and judged datasets are expected to be rebuilt or supplied separately upon request.

## Layout

- `tools/` contains the pipeline scripts and observed-runtime helper assets.
- `engine/reference/` contains the deterministic reference engine, locked fixtures, and the reference-contract notes used by the regression test.
- `tests/` contains a small regression test for the deterministic engine.
- `docs/` contains short public-facing notes for annotation, anchor identifiers, and observed-runtime layout.
- `environments/` contains dependency guidance for the Python code in this bundle.

## Quick Start

Install the Python dependencies in `environments/requirements.txt`, then run the deterministic regression test:

```bash
python -m unittest tests/test_deterministic_engine_reference.py
```

From there:

- Use `tools/build_focal_packets.py` and `tools/build_auxiliary_packets.py` to materialize packet and evidence-card exports from local corpus inputs.
- Use `tools/run_deterministic_engine.py` to score packet bundles with the deterministic reference engine.
- Use the observed-runtime scripts under `tools/` and `tools/assets/observed/` to prepare and launch measured benchmark runs on your own hardware.
- Use the judge-adapter scripts under `tools/` only after you have rebuilt a public-safe judge dataset bundle.

## Included Here

- Project-authored Python pipeline code.
- Observed-runtime helper templates and smoke-test helpers.
- A deterministic engine reference implementation with locked regression fixtures.
- Minimal setup and reproduction notes for public readers.

## Not Included Here

- Source papers or any PDF redistribution.
- Focal holdout labels or any reconstruction of them.
- Raw telemetry trees, remote host details, or runtime snapshots from the private workspace.
- Full corpus, annotation, or judge-data bundles in their private internal form.
