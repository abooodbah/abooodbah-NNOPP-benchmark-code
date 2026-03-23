# Anchor Suite Spec

The observed benchmark code in this bundle uses a small anchor catalog to keep data-parallel, tensor-parallel, and pipeline-parallel runs aligned under a shared reporting contract.

The anchor identifiers are:

- `ANCHOR-DP-MATURE` for the mature-stack data-parallel path
- `ANCHOR-TP-MATURE` for the mature-stack tensor-parallel path
- `ANCHOR-PP-MATURE` for the mature-stack pipeline-parallel path

Each realized run is expected to produce a run manifest, build checks, portability checks, summary metrics, and any optional sidecars required by the chosen telemetry profile.
