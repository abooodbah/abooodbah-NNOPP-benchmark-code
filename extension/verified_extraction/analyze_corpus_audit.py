#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Score the corpus-scale verified-extraction audit.

Consumes corpus_results.jsonl (E-V-C over all 92 evidence cards) and reports:
  - per-criterion counts of papers with at least one verified record
  - the auditability delta versus the rule-based structured slots (which the
    deterministic literature pass scored as unavailable for performance and
    sustainability on all 92 papers)
  - the auditable-subset comparison: papers whose verified perf_comparator
    records support a speedup-at-scale entry, listed with their evidence
  - rejection-reason distribution (the verifier's diagnostic stream)
Writes corpus_audit.json for the paper tables.
"""

import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    rows = [json.loads(l) for l in open(HERE / "corpus_results.jsonl", encoding="utf-8")]
    by_crit = Counter()
    papers_with = {t: set() for t in ("perf_comparator", "scal_series", "port_support", "sust_telemetry")}
    reject_reasons = Counter()
    llm_errors = []
    comparison = []
    for r in rows:
        pid = r["paper_id"]
        if r.get("status") != "ok":
            llm_errors.append(pid)
            continue
        for rec in r.get("accepted", []):
            t = rec.get("record_type")
            by_crit[t] += 1
            papers_with[t].add(pid)
            if t == "perf_comparator" and rec.get("speedup") is not None:
                comparison.append({
                    "paper_id": pid,
                    "baseline_label": rec.get("baseline_label"),
                    "treatment_label": rec.get("treatment_label"),
                    "speedup": rec.get("speedup"),
                    "scale_label": rec.get("scale_label"),
                    "hardware_label": rec.get("hardware_label"),
                    "metric": rec.get("metric"),
                    "evidence_ids": rec.get("evidence_ids"),
                })
        for rec in r.get("rejected", []):
            for reason in rec.get("verify_reasons", []):
                reject_reasons[reason.split(":")[0]] += 1

    out = {
        "n_papers": len(rows),
        "llm_errors": llm_errors,
        "accepted_records_by_type": dict(by_crit),
        "papers_with_verified_evidence": {k: sorted(v) for k, v in papers_with.items()},
        "papers_with_verified_counts": {k: len(v) for k, v in papers_with.items()},
        "rule_based_baseline": {
            "performance_scoreable": 0,
            "sustainability_scoreable": 0,
            "note": "deterministic literature pass: performance and sustainability "
                    "unavailable for all 92 papers under the typed-field rule",
        },
        "rejection_reason_distribution": dict(reject_reasons.most_common()),
        "auditable_comparison_rows": sorted(comparison, key=lambda x: -(x["speedup"] or 0)),
    }
    (HERE / "corpus_audit.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in
                      ("n_papers", "accepted_records_by_type",
                       "papers_with_verified_counts",
                       "rejection_reason_distribution")}, indent=1))
    print("comparison rows:", len(comparison))


if __name__ == "__main__":
    main()
