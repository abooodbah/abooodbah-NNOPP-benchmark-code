# DDP Regression Specification

The deterministic regression fixture checks that the reference engine preserves the locked distributed data-parallel case-study constants.

The fixed formulas are:

- `speedup = T1 / Tp`
- `strong_scaling_efficiency = speedup / p`
- `PPSE = throughput_ratio / power_ratio`
- `MBEPR = memory_bandwidth_ratio / power_ratio`

The fixture expects the engine to preserve the published DDP constants for the 2-device and 4-device points, including the known discrepancy where the reported 4-device efficiency does not match the directly derived efficiency.

Passing behavior means:

- the reported constants remain the chosen values
- the derived audit values are still emitted
- the discrepancy is surfaced rather than silently overwritten
