import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = ROOT / "engine" / "reference"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import deterministic_engine_reference as engine


CRITERIA = (
    "novelty",
    "portability",
    "performance",
    "scalability",
    "complexity",
    "usefulness",
    "sustainability",
)
DETERMINISTIC_PRIMARY = (
    "portability",
    "performance",
    "scalability",
    "sustainability",
)
OUTPUT_DIR = ROOT / "results" / "deterministic"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _timestamp():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _sort_key(paper_id):
    prefix, _, suffix = paper_id.partition("-")
    try:
        return prefix, int(suffix)
    except ValueError:
        return prefix, suffix


def _packet_bundle(packet_dir, corpus_name):
    rows = []
    for path in sorted(packet_dir.glob("*.json")):
        packet = json.loads(path.read_text(encoding="utf-8"))
        result = engine.evaluate_packet(packet)
        rows.append(
            {
                "paper_id": packet["paper_id"],
                "packet_ref": str(path.relative_to(ROOT)).replace("\\", "/"),
                "card_ref": packet.get("derived_views", {}).get("evidence_card_ref"),
                "corpus_role": packet.get("corpus_role"),
                "assigned_split": packet.get("corpus_split_policy", {}).get("assigned_split"),
                "engine_result": result,
            }
        )
    rows.sort(key=lambda row: _sort_key(row["paper_id"]))
    return {
        "bundle_version": "deterministic_literature_bundle_v1",
        "built_at": _timestamp(),
        "built_by": "project_release",
        "engine_ref": "engine/reference/deterministic_engine_reference.py",
        "contract_refs": [
            "engine/reference/engine_input_contract.md",
            "engine/reference/ddp_regression_spec.md",
            "engine/reference/evidence_status_definitions.md",
        ],
        "corpus_name": corpus_name,
        "packet_count": len(rows),
        "results": rows,
    }


def _criterion_summary(results):
    status_counts = {
        criterion: Counter({"observed": 0, "partial": 0, "unavailable": 0})
        for criterion in CRITERIA
    }
    candidate_counts = Counter()
    for row in results:
        criterion_results = row["engine_result"]["criterion_results"]
        for criterion in CRITERIA:
            result = criterion_results[criterion]
            status_counts[criterion][result["evidence_status"]] += 1
            if _has_substantive_candidate(criterion, result.get("score_candidate")):
                candidate_counts[criterion] += 1
    return status_counts, candidate_counts


def _has_substantive_candidate(criterion_name, candidate):
    if candidate is None:
        return False
    if criterion_name in {"novelty", "usefulness"}:
        return candidate.get("mapped_candidate") is not None
    if criterion_name == "portability":
        return any(
            candidate.get(field) is not None
            for field in (
                "platform_coverage_score",
                "performance_consistency_score",
                "mapped_candidate",
            )
        )
    if criterion_name == "performance":
        for scale in candidate.get("per_scale", []):
            if any(
                scale.get(field) is not None
                for field in (
                    "reported_speedup",
                    "derived_speedup",
                    "chosen_speedup",
                    "reported_efficiency_percent",
                    "derived_efficiency_percent",
                    "chosen_efficiency_percent",
                )
            ):
                return True
        return candidate.get("baseline_runtime_seconds") is not None
    if criterion_name == "scalability":
        if any(
            candidate.get(field) is not None
            for field in ("scale_coverage_score", "efficiency_trend_slope", "scalability_index_candidate")
        ):
            return True
        for scale in candidate.get("per_scale", []):
            if scale.get("chosen_efficiency_percent") is not None:
                return True
        return False
    if criterion_name == "complexity":
        return any(
            candidate.get(field) is not None
            for field in (
                "algorithmic_complexity_points",
                "implementation_complexity_points",
                "operational_complexity_points",
                "mapped_candidate",
            )
        )
    if criterion_name == "sustainability":
        if any(candidate.get(field) is not None for field in ("official_application_profile", "compute_rue", "memory_rue")):
            return True
        for scale in candidate.get("per_scale", []):
            if any(
                scale.get(field) is not None
                for field in (
                    "reported_ppse",
                    "derived_ppse",
                    "chosen_ppse",
                    "reported_mbepr",
                    "derived_mbepr",
                    "chosen_mbepr",
                )
            ):
                return True
        return False
    return False


def _collect_discrepancies(row):
    paper_id = row["paper_id"]
    discrepancies = []
    criteria = row["engine_result"]["criterion_results"]

    performance = criteria["performance"].get("score_candidate") or {}
    for scale in performance.get("per_scale", []):
        fields = (
            ("speedup", scale.get("reported_speedup"), scale.get("derived_speedup"), 0.01),
            (
                "strong_scaling_efficiency_percent",
                scale.get("reported_efficiency_percent"),
                scale.get("derived_efficiency_percent"),
                0.5,
            ),
        )
        for metric_name, reported, derived, tolerance in fields:
            if reported is None or derived is None:
                continue
            if abs(reported - derived) > tolerance:
                discrepancies.append(
                    {
                        "paper_id": paper_id,
                        "criterion_name": "performance",
                        "scale_label": scale.get("scale_label"),
                        "metric_name": metric_name,
                        "reported_value": reported,
                        "derived_value": derived,
                        "chosen_value": scale.get(
                            "chosen_efficiency_percent"
                            if metric_name == "strong_scaling_efficiency_percent"
                            else "chosen_speedup"
                        ),
                        "flags": scale.get("flags", []),
                    }
                )

    sustainability = criteria["sustainability"].get("score_candidate") or {}
    for scale in sustainability.get("per_scale", []):
        fields = (
            ("ppse", scale.get("reported_ppse"), scale.get("derived_ppse"), 0.01, scale.get("chosen_ppse")),
            (
                "mbepr",
                scale.get("reported_mbepr"),
                scale.get("derived_mbepr"),
                0.01,
                scale.get("chosen_mbepr"),
            ),
        )
        for metric_name, reported, derived, tolerance, chosen in fields:
            if reported is None or derived is None:
                continue
            if abs(reported - derived) > tolerance:
                discrepancies.append(
                    {
                        "paper_id": paper_id,
                        "criterion_name": "sustainability",
                        "scale_label": scale.get("scale_label"),
                        "metric_name": metric_name,
                        "reported_value": reported,
                        "derived_value": derived,
                        "chosen_value": chosen,
                        "flags": [],
                    }
                )

    return discrepancies


def _merge_record(row, criterion_name):
    result = row["engine_result"]["criterion_results"][criterion_name]
    has_candidate = _has_substantive_candidate(criterion_name, result.get("score_candidate"))
    if has_candidate:
        disposition = "ready_with_candidate"
    elif result["evidence_status"] == "unavailable":
        disposition = "ready_unavailable"
    else:
        disposition = "ready_partial_null"
    return {
        "merge_record_version": "deterministic_merge_record_v1",
        "merge_record_id": f"MERGE-{row['paper_id']}-{criterion_name}",
        "paper_id": row["paper_id"],
        "criterion_name": criterion_name,
        "corpus_role": row["corpus_role"],
        "packet_ref": row["packet_ref"],
        "card_ref": row["card_ref"],
        "scoring_regime": "deterministic_primary",
        "merge_target_namespace": "external_deterministic_result",
        "merge_disposition": disposition,
        "has_substantive_candidate": has_candidate,
        "criterion_result": result,
        "provenance": {
            "built_at": _timestamp(),
            "built_by": "project_release",
            "engine_ref": "engine/reference/deterministic_engine_reference.py",
        },
    }


def _write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _write_coverage_log(path, bundles):
    lines = [
        "# DETERMINISTIC_COVERAGE_LOG_v1",
        "",
        f"**Date:** `{_timestamp()}`",
        "**Prepared:** project release",
        "",
        "## Purpose",
        "Summarize criterion-level deterministic evidence coverage for the frozen auxiliary and focal packet sets without promoting missing evidence into scores.",
        "",
    ]

    global_totals = {
        criterion: Counter({"observed": 0, "partial": 0, "unavailable": 0})
        for criterion in CRITERIA
    }
    global_candidates = Counter()

    for bundle in bundles:
        status_counts, candidate_counts = _criterion_summary(bundle["results"])
        lines.extend(
            [
                f"## {bundle['corpus_name'].title()} Corpus",
                "",
                "| Criterion | Observed | Partial | Unavailable | Non-null candidates |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for criterion in CRITERIA:
            lines.append(
                f"| `{criterion}` | {status_counts[criterion]['observed']} | {status_counts[criterion]['partial']} | {status_counts[criterion]['unavailable']} | {candidate_counts[criterion]} |"
            )
            global_totals[criterion].update(status_counts[criterion])
            global_candidates[criterion] += candidate_counts[criterion]
        lines.append("")

        sparsest = []
        for row in bundle["results"]:
            partial_or_unavailable = sum(
                1
                for criterion in CRITERIA
                if row["engine_result"]["criterion_results"][criterion]["evidence_status"] != "observed"
            )
            sparsest.append((partial_or_unavailable, row["paper_id"]))
        sparsest.sort(reverse=True)
        lines.append("Most coverage-limited papers in this corpus:")
        for count, paper_id in sparsest[:8]:
            lines.append(f"- `{paper_id}` has `{count}` criteria still marked `partial` or `unavailable`.")
        lines.append("")

    lines.extend(
        [
            "## Combined Totals",
            "",
            "| Criterion | Observed | Partial | Unavailable | Non-null candidates |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for criterion in CRITERIA:
        lines.append(
            f"| `{criterion}` | {global_totals[criterion]['observed']} | {global_totals[criterion]['partial']} | {global_totals[criterion]['unavailable']} | {global_candidates[criterion]} |"
        )
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_discrepancy_log(path, bundles):
    rows = []
    for bundle in bundles:
        for row in bundle["results"]:
            for discrepancy in _collect_discrepancies(row):
                discrepancy["corpus_name"] = bundle["corpus_name"]
                rows.append(discrepancy)

    lines = [
        "# DETERMINISTIC_DISCREPANCY_LOG_v1",
        "",
        f"**Date:** `{_timestamp()}`",
        "**Prepared:** project release",
        "",
        "## Purpose",
        "Record reported-versus-derived numeric differences preserved by the literature-mode deterministic engine instead of silently reconciling them.",
        "",
    ]

    if not rows:
        lines.extend(
            [
                "## Summary",
                "",
                "No reported-versus-derived numeric discrepancies exceeded the task tolerance in the current auxiliary and focal packet sets.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "## Summary",
                "",
                f"Detected `{len(rows)}` discrepancy rows across the executed packet sets.",
                "",
                "| Corpus | Paper ID | Criterion | Scale | Metric | Reported | Derived | Chosen | Flags |",
                "| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |",
            ]
        )
        for row in rows:
            flags = ", ".join(row["flags"]) if row["flags"] else ""
            lines.append(
                f"| `{row['corpus_name']}` | `{row['paper_id']}` | `{row['criterion_name']}` | `{row['scale_label']}` | `{row['metric_name']}` | {row['reported_value']} | {row['derived_value']} | {row['chosen_value']} | {flags} |"
            )
        lines.append("")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def _write_build_index(path, auxiliary_bundle, focal_bundle, merge_records, discrepancies):
    aux_status, aux_candidates = _criterion_summary(auxiliary_bundle["results"])
    focal_status, focal_candidates = _criterion_summary(focal_bundle["results"])

    def status_total(status_counts, target_status):
        return sum(counter[target_status] for counter in status_counts.values())

    lines = [
        "# DETERMINISTIC_ENGINE_BUILD_INDEX_v1",
        "",
        f"**Date:** `{_timestamp()}`",
        "**Prepared:** project release",
        "",
        "## Purpose",
        "Index the literature-mode deterministic engine execution across the frozen auxiliary and focal packet sets.",
        "",
        "## Execution Summary",
        "",
        "| Measure | Value |",
        "| --- | ---: |",
        f"| Auxiliary packets processed | {auxiliary_bundle['packet_count']} |",
        f"| Focal packets processed | {focal_bundle['packet_count']} |",
        f"| Total packets processed | {auxiliary_bundle['packet_count'] + focal_bundle['packet_count']} |",
        f"| Deterministic-primary merge records | {len(merge_records)} |",
        f"| Discrepancy rows logged | {len(discrepancies)} |",
        f"| Auxiliary observed criterion states | {status_total(aux_status, 'observed')} |",
        f"| Auxiliary partial criterion states | {status_total(aux_status, 'partial')} |",
        f"| Auxiliary unavailable criterion states | {status_total(aux_status, 'unavailable')} |",
        f"| Focal observed criterion states | {status_total(focal_status, 'observed')} |",
        f"| Focal partial criterion states | {status_total(focal_status, 'partial')} |",
        f"| Focal unavailable criterion states | {status_total(focal_status, 'unavailable')} |",
        "",
        "## Output Files",
        "",
        "- `results/deterministic/AUXILIARY_DETERMINISTIC_RESULTS_BUNDLE_v1.json`",
        "- `results/deterministic/FOCAL_DETERMINISTIC_RESULTS_BUNDLE_v1.json`",
        "- `results/deterministic/DETERMINISTIC_MERGE_READY_RECORDS_v1.jsonl`",
        "- `results/deterministic/DETERMINISTIC_DISCREPANCY_LOG_v1.md`",
        "- `results/deterministic/DETERMINISTIC_COVERAGE_LOG_v1.md`",
        "",
        "## Deterministic-Primary Candidate Counts",
        "",
        "| Criterion | Auxiliary non-null candidates | Focal non-null candidates |",
        "| --- | ---: | ---: |",
    ]
    for criterion in DETERMINISTIC_PRIMARY:
        lines.append(f"| `{criterion}` | {aux_candidates[criterion]} | {focal_candidates[criterion]} |")
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- This execution reused the locked reference engine from `engine reference` without changing formulas or evidence-status semantics.",
            "- The batch outputs preserve `partial` and `unavailable` states; no narrative-only claims were promoted into numeric scores.",
            "- Merge-ready records are emitted only for deterministic-primary criteria: `portability`, `performance`, `scalability`, and `sustainability`.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    auxiliary_bundle = _packet_bundle(
        ROOT / "artifacts" / "auxiliary" / "paper_packets",
        "auxiliary",
    )
    focal_bundle = _packet_bundle(
        ROOT / "artifacts" / "focal" / "paper_packets",
        "focal",
    )

    merge_records = []
    for bundle in (auxiliary_bundle, focal_bundle):
        for row in bundle["results"]:
            for criterion_name in DETERMINISTIC_PRIMARY:
                merge_records.append(_merge_record(row, criterion_name))
    merge_records.sort(key=lambda row: (_sort_key(row["paper_id"]), row["criterion_name"]))

    auxiliary_path = OUTPUT_DIR / "AUXILIARY_DETERMINISTIC_RESULTS_BUNDLE_v1.json"
    focal_path = OUTPUT_DIR / "FOCAL_DETERMINISTIC_RESULTS_BUNDLE_v1.json"
    merge_path = OUTPUT_DIR / "DETERMINISTIC_MERGE_READY_RECORDS_v1.jsonl"
    discrepancy_path = OUTPUT_DIR / "DETERMINISTIC_DISCREPANCY_LOG_v1.md"
    coverage_path = OUTPUT_DIR / "DETERMINISTIC_COVERAGE_LOG_v1.md"
    build_index_path = OUTPUT_DIR / "DETERMINISTIC_ENGINE_BUILD_INDEX_v1.md"

    _write_json(auxiliary_path, auxiliary_bundle)
    _write_json(focal_path, focal_bundle)
    _write_jsonl(merge_path, merge_records)
    discrepancies = _write_discrepancy_log(discrepancy_path, (auxiliary_bundle, focal_bundle))
    _write_coverage_log(coverage_path, (auxiliary_bundle, focal_bundle))
    _write_build_index(
        build_index_path,
        auxiliary_bundle,
        focal_bundle,
        merge_records,
        discrepancies,
    )

    print(
        json.dumps(
            {
                "auxiliary_packets": auxiliary_bundle["packet_count"],
                "focal_packets": focal_bundle["packet_count"],
                "merge_records": len(merge_records),
                "discrepancies": len(discrepancies),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
