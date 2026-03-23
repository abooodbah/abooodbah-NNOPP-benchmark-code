# Deterministic Engine Input Contract

The deterministic reference engine consumes one paper packet at a time and emits criterion-level results for the seven benchmark criteria: novelty, portability, performance, scalability, complexity, usefulness, and sustainability.

Each criterion result must include:

- `criterion_name`
- `evidence_status`
- `missing_data_flag`
- `evidence_span_ids`
- `score_candidate`
- `notes`

The engine follows two fixed rules:

1. Preserve reported constants when the packet already carries them.
2. Never fabricate scores from missing or narrative-only evidence.

When explicit measurements are available, the engine may derive audit values such as speedup, efficiency, `PPSE`, or `MBEPR`. When the evidence is incomplete, the engine must return `partial` or `unavailable` rather than inventing a scalar score.
