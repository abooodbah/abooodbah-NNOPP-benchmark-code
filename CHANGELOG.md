# Changelog

## 0.1.0

- Added a public-safe code bundle for deterministic scoring, observed benchmark execution, and judge-adapter utilities.
- Rebased internal workspace paths to neutral repository paths.
- Removed agent-facing and internal workflow language from the staged public files.

## 2026-07 revision extension

- `extension/pvc_anchors/`: Intel Data Center GPU Max 1550 anchor study on TACC
  Stampede3 under the shared workload contract. Native xccl DDP ladder
  (1/2/4/8 tile-ranks), host-staged gloo fallback lane, communication
  decomposition and all-reduce bus-bandwidth benchmarks, observed packets, and
  the deterministic engine outputs. Preserved failure artifacts cover the
  point-to-point IPC exchange chain and multi-node initialization.
- `extension/verified_extraction/`: extractor-verifier-compiler lane
  (gpt-oss-20b extractor, deterministic verifier), 72 ground-truth results
  cards with planted-error variants and labels, fidelity scoring, and the
  92-card corpus-scale audit outputs.
- `extension/qa_number_check.py`: scripted cross-check tying every
  claim-bearing manuscript number to these artifacts.
