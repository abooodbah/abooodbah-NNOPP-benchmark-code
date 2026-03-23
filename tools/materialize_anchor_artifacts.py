from __future__ import annotations

import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "results" / "observed" / "baseline_runs"
PACKET_DIR = ROOT / "results" / "observed" / "paper_packets"
CARD_DIR = ROOT / "results" / "observed" / "evidence_cards"
DERIVED_DIR = ROOT / "results" / "observed" / "derived"
SUMMARY_PATH = ROOT / "results" / "observed" / "anchor_execution_summary.md"
ENGINE_PATH = ROOT / "engine" / "reference" / "deterministic_engine_reference.py"
SCALE_CATALOG = [1, 2, 4, 8, 16, 32]

ANCHORS: dict[str, dict[str, Any]] = {
    "ANCHOR-DP-001": {
        "title": "Observed Anchor DDP Reference Run",
        "parallelism_type": "data_parallel",
        "parallelism_summary": "Single-node PyTorch DDP anchor run on the staged H100 host using a synthetic transformer training-step workload.",
        "framework_stack": ["PyTorch", "torch.distributed", "CUDA"],
        "implementation_complexity_points": 1,
        "operational_complexity_points": 1,
        "code_intrusiveness_note": "Single benchmark script launched through torch.distributed.run.",
        "dependency_burden_note": "PyTorch distributed runtime only on one node.",
        "configuration_overhead_note": "Fixed single-node ladder with one frozen workload profile.",
        "debuggability_note": "Standard DDP path completed without benchmark-package changes after staging.",
        "usefulness_status": "partial",
        "usefulness_note": "Anchor is useful as an observed-mode regression baseline for data-parallel scaling and telemetry plumbing.",
        "usefulness_slots": {
            "applicability_breadth": "yes",
            "generalizability": "unclear",
            "real_world_relevance": "yes",
            "ease_of_adoption": "yes",
            "community_impact": "unclear",
        },
    },
    "ANCHOR-PP-001": {
        "title": "Observed Anchor Pipeline Parallel Failure Record",
        "parallelism_type": "pipeline_parallel",
        "parallelism_summary": "Single-node pipeline-parallel anchor attempt on the staged H100 host; execution stopped with an explicit benchmark-package NotImplementedError before measured pipeline telemetry could be collected.",
        "framework_stack": ["PyTorch", "torch.distributed", "CUDA"],
        "implementation_complexity_points": 2,
        "operational_complexity_points": 3,
        "code_intrusiveness_note": "A pipeline training path must be implemented in the workspace benchmark package before measured runs can proceed.",
        "dependency_burden_note": "Pipeline execution requires stage-partition support or a separate runtime beyond the current benchmark script.",
        "configuration_overhead_note": "Stage layout, microbatch schedule, and bubble instrumentation are still absent in the current package.",
        "debuggability_note": "Baseline attempt failed explicitly in run_training with a NotImplementedError rather than a silent omission.",
        "usefulness_status": "unavailable",
        "usefulness_note": "This anchor currently contributes an explicit failure sentinel for missing pipeline-parallel implementation coverage rather than usable measured performance evidence.",
        "usefulness_slots": {
            "applicability_breadth": "unclear",
            "generalizability": "unclear",
            "real_world_relevance": "unclear",
            "ease_of_adoption": "no",
            "community_impact": "unclear",
        },
    },
    "ANCHOR-TP-001": {
        "title": "Observed Anchor Tensor Parallel Reference Run",
        "parallelism_type": "tensor_parallel",
        "parallelism_summary": "Single-node tensor-parallel anchor run on the staged H100 host using the DTensor path in the workspace benchmark package on a synthetic transformer training-step workload.",
        "framework_stack": ["PyTorch", "torch.distributed", "DTensor", "CUDA"],
        "implementation_complexity_points": 2,
        "operational_complexity_points": 2,
        "code_intrusiveness_note": "DTensor sharding rules were added for the feed-forward layers in the workspace benchmark script.",
        "dependency_burden_note": "Tensor-parallel execution depends on the DTensor parallel API in the staged PyTorch build.",
        "configuration_overhead_note": "Shard degree must match world size, and the same workload profile is frozen across all scales.",
        "debuggability_note": "The optimizer foreach path had to be disabled to avoid mixed Tensor and DTensor failures during the TP retry.",
        "usefulness_status": "partial",
        "usefulness_note": "Anchor is useful as an observed tensor-parallel communication and memory-sharding baseline, even though scaling stayed flat to regressive in this workload shape.",
        "usefulness_slots": {
            "applicability_breadth": "yes",
            "generalizability": "unclear",
            "real_world_relevance": "yes",
            "ease_of_adoption": "unclear",
            "community_impact": "unclear",
        },
    },
}


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def relpath(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def scale_label_value(label: str) -> int:
    return int(label.split("-", 1)[1])


def mean_power(device_metrics_path: Path) -> float | None:
    if not device_metrics_path.exists():
        return None
    values: list[float] = []
    with device_metrics_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                values.append(float(row["power_watts"]))
            except (KeyError, TypeError, ValueError):
                continue
    return sum(values) / len(values) if values else None


def linear_regression_slope(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys, strict=True))
    denominator = sum((x - x_mean) ** 2 for x in xs)
    if denominator == 0:
        return None
    return numerator / denominator


def make_yes_no_slot(value: str, evidence_span_ids: list[str]) -> dict[str, Any]:
    return {"value": value, "evidence_span_ids": evidence_span_ids}


def collect_records(anchor_id: str) -> list[dict[str, Any]]:
    anchor_dir = RUNS_DIR / anchor_id
    records: list[dict[str, Any]] = []
    for scale_dir in sorted([item for item in anchor_dir.iterdir() if item.is_dir()], key=lambda item: scale_label_value(item.name)):
        run_manifest = load_json(scale_dir / "run_manifest.json")
        build_check = load_json(scale_dir / "build_check.json")
        portability_check = load_json(scale_dir / "portability_check.json")
        summary_metrics = load_json(scale_dir / "summary_metrics.json") if (scale_dir / "summary_metrics.json").exists() else None
        failure_report = load_json(scale_dir / "failure_report.json") if (scale_dir / "failure_report.json").exists() else None
        avg_power = None
        if summary_metrics is not None:
            avg_power = summary_metrics.get("power_aggregate_watts", {}).get("mean")
        if avg_power is None:
            avg_power = mean_power(scale_dir / "device_metrics.csv")
        records.append(
            {
                "scale_dir": scale_dir,
                "scale_label": run_manifest["scale_label"],
                "device_count": run_manifest["device_count"],
                "node_count": run_manifest["node_count"],
                "run_manifest": run_manifest,
                "build_check": build_check,
                "portability_check": portability_check,
                "summary_metrics": summary_metrics,
                "failure_report": failure_report,
                "avg_power": avg_power,
            }
        )
    return records


def build_spans(anchor_id: str, records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    spans: list[dict[str, Any]] = []
    span_map: dict[str, str] = {}
    for record in records:
        scale_label = record["scale_label"]
        scale_dir = record["scale_dir"]
        if record["summary_metrics"] is not None:
            summary = record["summary_metrics"]
            evidence_id = f"EVID-{anchor_id}-{scale_label}-SUMMARY"
            excerpt = (
                f"{scale_label} mean step time {summary['runtime_aggregate_ms']['mean'] / 1000.0:.6f}s, "
                f"throughput {summary['throughput_aggregate_tokens_per_s']['mean']:.2f} tokens/s, "
                f"average power {summary['power_aggregate_watts']['mean']:.2f}W."
            )
            source_locator = {
                "summary_metrics": relpath(scale_dir / "summary_metrics.json"),
                "run_manifest": relpath(scale_dir / "run_manifest.json"),
                "build_check": relpath(scale_dir / "build_check.json"),
                "portability_check": relpath(scale_dir / "portability_check.json"),
            }
            criterion_tags = ["performance", "scalability", "sustainability", "portability"]
            claim_type = "measured_anchor_ladder_summary"
            extractor_note = None
        else:
            failure = record["failure_report"]
            evidence_id = f"EVID-{anchor_id}-{scale_label}-FAILURE"
            excerpt = (
                f"{scale_label} failed during {failure['phase']} with {failure['error_class']}: "
                f"{failure['error_message']}"
            )
            source_locator = {
                "run_manifest": relpath(scale_dir / "run_manifest.json"),
                "build_check": relpath(scale_dir / "build_check.json"),
                "portability_check": relpath(scale_dir / "portability_check.json"),
                "failure_report": relpath(scale_dir / "failure_report.json"),
            }
            criterion_tags = ["performance", "scalability", "portability", "complexity", "usefulness"]
            claim_type = "explicit_anchor_failure"
            extractor_note = "Failure is preserved explicitly and not treated as a silent omission."
        spans.append(
            {
                "evidence_id": evidence_id,
                "criterion_tags": criterion_tags,
                "source_kind": "measured_run",
                "source_locator": source_locator,
                "evidence_mode": "observed",
                "claim_type": claim_type,
                "normalized_excerpt": excerpt,
                "verbatim_excerpt": None,
                "extractor_note": extractor_note,
            }
        )
        span_map[scale_label] = evidence_id
    return spans, span_map


def build_measurements(records: list[dict[str, Any]], span_map: dict[str, str]) -> tuple[list[dict[str, Any]], float | None]:
    baseline_runtime = None
    for record in records:
        if record["scale_label"] == "SCALE-1" and record["summary_metrics"] is not None:
            baseline_runtime = record["summary_metrics"]["runtime_aggregate_ms"]["mean"] / 1000.0
            break
    measurements: list[dict[str, Any]] = []
    for record in records:
        summary = record["summary_metrics"]
        runtime_seconds = summary["runtime_aggregate_ms"]["mean"] / 1000.0 if summary is not None else None
        throughput_value = summary["throughput_aggregate_tokens_per_s"]["mean"] if summary is not None else None
        speedup = None
        efficiency = None
        if baseline_runtime is not None and runtime_seconds not in (None, 0):
            speedup = baseline_runtime / runtime_seconds
            efficiency = (speedup / record["device_count"]) * 100.0
        measurements.append(
            {
                "scale_label": record["scale_label"],
                "processor_or_device_count": record["device_count"],
                "node_count": record["node_count"],
                "execution_time_seconds": runtime_seconds,
                "throughput_value": throughput_value,
                "speedup_vs_baseline": speedup,
                "strong_scaling_efficiency": efficiency,
                "system_power_watts": record["avg_power"],
                "avg_memory_bandwidth_gbps": None,
                "evidence_mode": "observed",
                "evidence_span_ids": [span_map[record["scale_label"]]],
            }
        )
    return measurements, baseline_runtime


def build_card(packet: dict[str, Any]) -> dict[str, Any]:
    criteria = packet["raw_extraction"]["criteria_evidence"]
    study_context = packet["raw_extraction"]["study_context"]
    scale_measurements = packet["raw_extraction"]["scale_measurements"]
    evidence_spans = [
        {
            "evidence_id": item["evidence_id"],
            "criterion_tags": item["criterion_tags"],
            "source_kind": item["source_kind"],
            "source_locator": item["source_locator"],
            "evidence_mode": item["evidence_mode"],
            "claim_type": item["claim_type"],
            "normalized_excerpt": item["normalized_excerpt"],
        }
        for item in packet["raw_extraction"]["evidence_spans"]
    ]
    return {
        "evidence_card_version": "evidence_card_v1",
        "card_id": f"CARD-{packet['paper_id']}",
        "paper_id": packet["paper_id"],
        "packet_ref": relpath(PACKET_DIR / f"PACKET-{packet['paper_id']}.json"),
        "corpus_role": packet["corpus_role"],
        "blinding_flags": {
            "historical_scores_visible": False,
            "human_labels_visible": False,
            "model_outputs_visible": False,
        },
        "bibliographic_stub": {
            "title": packet["bibliography"]["title"],
            "year": packet["bibliography"]["year"],
            "venue": packet["bibliography"]["venue"],
            "reference_number_in_source": packet["bibliography"]["reference_number_in_source"],
        },
        "study_stub": {
            "model_family": packet["paper_profile"]["model_family"],
            "task_family": packet["paper_profile"]["task_family"],
            "parallelism_type": packet["paper_profile"]["parallelism_type"],
            "parallelism_summary": packet["paper_profile"]["parallelism_summary"],
            "datasets": [item["dataset_name"] for item in study_context["datasets"]],
            "hardware_platform_mentions": [item["platform_label"] for item in study_context["hardware_platform_mentions"]],
            "baseline_definition_summary": study_context["baseline_definition"]["baseline_label"],
            "scale_levels_tested": [item["scale_label"] for item in scale_measurements],
        },
        "criteria_cards": {
            "novelty": {
                "criterion_name": "novelty",
                "evidence_status": criteria["novelty"]["evidence_status"],
                "missing_data_flag": criteria["novelty"]["missing_data_flag"],
                "evidence_span_ids": criteria["novelty"]["evidence_span_ids"],
                "evidence_summary_points": criteria["novelty"]["normalized_observations"],
                "structured_slots": {
                    "algorithmic_novelty": criteria["novelty"]["algorithmic_novelty_claim"],
                    "conceptual_innovation": criteria["novelty"]["conceptual_innovation_claim"],
                    "design_originality": criteria["novelty"]["design_originality_claim"],
                    "field_impact": criteria["novelty"]["field_impact_claim"],
                    "unmet_need_or_new_capability": criteria["novelty"]["unmet_need_claim"],
                },
            },
            "portability": {
                "criterion_name": "portability",
                "evidence_status": criteria["portability"]["evidence_status"],
                "missing_data_flag": criteria["portability"]["missing_data_flag"],
                "evidence_span_ids": criteria["portability"]["evidence_span_ids"],
                "evidence_summary_points": criteria["portability"]["normalized_observations"],
                "structured_slots": {
                    "platform_support_overview": criteria["portability"]["platform_support"],
                    "platform_coverage_score": criteria["portability"]["platform_coverage_score"],
                    "performance_consistency_score": criteria["portability"]["performance_consistency_score"],
                    "portability_index": criteria["portability"]["portability_index"],
                    "configuration_effort_summary": criteria["portability"]["configuration_effort_notes"],
                },
            },
            "performance": {
                "criterion_name": "performance",
                "evidence_status": criteria["performance"]["evidence_status"],
                "missing_data_flag": criteria["performance"]["missing_data_flag"],
                "evidence_span_ids": criteria["performance"]["evidence_span_ids"],
                "evidence_summary_points": criteria["performance"]["normalized_observations"],
                "structured_slots": {
                    "baseline_label": criteria["performance"]["baseline_ref"],
                    "reported_runtime_points": criteria["performance"]["reported_runtimes"],
                    "reported_speedup_points": criteria["performance"]["reported_speedup_values"],
                    "reported_efficiency_points": criteria["performance"]["reported_efficiency_values"],
                    "quality_guardrail_summary": criteria["performance"]["quality_target_or_accuracy_guardrail"],
                },
            },
            "scalability": {
                "criterion_name": "scalability",
                "evidence_status": criteria["scalability"]["evidence_status"],
                "missing_data_flag": criteria["scalability"]["missing_data_flag"],
                "evidence_span_ids": criteria["scalability"]["evidence_span_ids"],
                "evidence_summary_points": criteria["scalability"]["normalized_observations"],
                "structured_slots": {
                    "scale_levels_tested": criteria["scalability"]["scale_levels_tested"],
                    "reported_efficiency_by_scale": criteria["scalability"]["strong_scaling_efficiency_by_scale"],
                    "efficiency_trend_summary": criteria["scalability"]["efficiency_trend_summary"],
                    "scale_coverage_score": criteria["scalability"]["scale_coverage_score"],
                    "scalability_index": criteria["scalability"]["scalability_index"],
                },
            },
            "complexity": {
                "criterion_name": "complexity",
                "evidence_status": criteria["complexity"]["evidence_status"],
                "missing_data_flag": criteria["complexity"]["missing_data_flag"],
                "evidence_span_ids": criteria["complexity"]["evidence_span_ids"],
                "evidence_summary_points": criteria["complexity"]["normalized_observations"],
                "structured_slots": {
                    "algorithmic_complexity_signal": criteria["complexity"]["algorithmic_complexity_points"],
                    "code_intrusiveness_signal": criteria["complexity"]["code_intrusiveness_note"],
                    "dependency_burden_signal": criteria["complexity"]["dependency_burden_note"],
                    "configuration_overhead_signal": criteria["complexity"]["configuration_overhead_note"],
                    "debuggability_signal": criteria["complexity"]["debuggability_note"],
                },
            },
            "usefulness": {
                "criterion_name": "usefulness",
                "evidence_status": criteria["usefulness"]["evidence_status"],
                "missing_data_flag": criteria["usefulness"]["missing_data_flag"],
                "evidence_span_ids": criteria["usefulness"]["evidence_span_ids"],
                "evidence_summary_points": criteria["usefulness"]["normalized_observations"],
                "structured_slots": {
                    "applicability_breadth": criteria["usefulness"]["applicability_breadth"],
                    "generalizability": criteria["usefulness"]["generalizability"],
                    "real_world_relevance": criteria["usefulness"]["real_world_relevance"],
                    "ease_of_adoption": criteria["usefulness"]["ease_of_adoption"],
                    "community_impact": criteria["usefulness"]["community_impact"],
                },
            },
            "sustainability": {
                "criterion_name": "sustainability",
                "evidence_status": criteria["sustainability"]["evidence_status"],
                "missing_data_flag": criteria["sustainability"]["missing_data_flag"],
                "evidence_span_ids": criteria["sustainability"]["evidence_span_ids"],
                "evidence_summary_points": criteria["sustainability"]["normalized_observations"],
                "structured_slots": {
                    "official_application_profile_summary": criteria["sustainability"]["official_application_profile"],
                    "compute_rue": criteria["sustainability"]["compute_rue"],
                    "memory_rue": criteria["sustainability"]["memory_rue"],
                    "ppse": criteria["sustainability"]["ppse"],
                    "mbepr": criteria["sustainability"]["mbepr"],
                    "power_summary_points": criteria["sustainability"]["power_measurements"],
                    "memory_bandwidth_summary_points": criteria["sustainability"]["memory_bandwidth_measurements"],
                },
            },
        },
        "evidence_spans": evidence_spans,
        "consumer_rules": {
            "annotation_use_allowed": True,
            "model_grader_use_allowed": True,
            "historical_scores_hidden": True,
            "writeback_target": "packet annotation namespace only",
            "note": "Read-only observed anchor evidence export for downstream review; not a scoring artifact.",
        },
    }


def build_packet(anchor_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    config = ANCHORS[anchor_id]
    now = utc_now()
    records = collect_records(anchor_id)
    spans, span_map = build_spans(anchor_id, records)
    measurements, baseline_runtime = build_measurements(records, span_map)
    successful_measurements = [item for item in measurements if item["execution_time_seconds"] is not None]
    last_record = records[-1]
    last_span = span_map[last_record["scale_label"]]
    baseline_span_ids = [span_map["SCALE-1"]] if "SCALE-1" in span_map else []

    speedup_points: list[dict[str, Any]] = []
    efficiency_points: list[dict[str, Any]] = []
    ppse_points: list[dict[str, Any]] = []
    mbepr_points: list[dict[str, Any]] = []
    power_points: list[dict[str, Any]] = []

    baseline_throughput = None
    baseline_power = None
    for item in measurements:
        if item["scale_label"] == "SCALE-1":
            baseline_throughput = item["throughput_value"]
            baseline_power = item["system_power_watts"]
            break

    for item in measurements:
        if item["system_power_watts"] is not None:
            power_points.append({"scale_label": item["scale_label"], "value": item["system_power_watts"]})
        if item["processor_or_device_count"] == 1:
            continue
        speedup_points.append({"scale_label": item["scale_label"], "value": item["speedup_vs_baseline"]})
        efficiency_points.append({"scale_label": item["scale_label"], "value": item["strong_scaling_efficiency"]})
        ppse_value = None
        if (
            baseline_throughput not in (None, 0)
            and baseline_power not in (None, 0)
            and item["throughput_value"] not in (None, 0)
            and item["system_power_watts"] not in (None, 0)
        ):
            throughput_ratio = item["throughput_value"] / baseline_throughput
            power_ratio = item["system_power_watts"] / baseline_power
            ppse_value = throughput_ratio / power_ratio
        ppse_points.append({"scale_label": item["scale_label"], "value": ppse_value})
        mbepr_points.append({"scale_label": item["scale_label"], "value": None})

    efficiency_pairs = [
        (scale_label_value(item["scale_label"]), item["value"] / 100.0)
        for item in efficiency_points
        if item["value"] is not None
    ]
    efficiency_slope = None
    if efficiency_pairs:
        efficiency_slope = linear_regression_slope(
            [item[0] for item in efficiency_pairs],
            [item[1] for item in efficiency_pairs],
        )

    novelty = {
        "criterion_name": "novelty",
        "evidence_status": "unavailable",
        "missing_data_flag": "requires_observed_run",
        "evidence_span_ids": [],
        "normalized_observations": [],
        "literature_mode_allowed": True,
        "observed_mode_fields_needed": [],
        "algorithmic_novelty_claim": make_yes_no_slot("unclear", []),
        "conceptual_innovation_claim": make_yes_no_slot("unclear", []),
        "design_originality_claim": make_yes_no_slot("unclear", []),
        "field_impact_claim": make_yes_no_slot("unclear", []),
        "unmet_need_claim": make_yes_no_slot("unclear", []),
    }

    if anchor_id == "ANCHOR-DP-001":
        performance_note = "Observed DDP anchor captured runtime and throughput across 1, 2, 4, and 8 GPUs on one H100 node."
        scalability_note = "DDP scale ladder completed across all planned scales on one node."
    elif anchor_id == "ANCHOR-TP-001":
        performance_note = "Observed tensor-parallel anchor captured runtime and throughput across 1, 2, 4, and 8 GPUs on one H100 node."
        scalability_note = "Tensor-parallel scale ladder completed across all planned scales on one node, with flat-to-regressive scaling under this bounded workload."
    else:
        performance_note = "Pipeline-parallel baseline failed before runtime or throughput could be measured on the staged H100 lane."
        scalability_note = "Pipeline-parallel ladder could not progress beyond the baseline attempt because the training path is not implemented in the workspace benchmark package."

    performance_status = "observed" if baseline_runtime is not None and len(successful_measurements) >= 2 else "unavailable"
    scalability_status = "observed" if len([item for item in efficiency_points if item["value"] is not None]) >= 2 else "unavailable"

    portability_support = [
        {
            "platform_label": last_record["portability_check"]["platform_label"],
            "verification_tier": last_record["portability_check"]["verification_tier"],
            "support_quality": last_record["portability_check"]["support_quality"],
            "check_type": last_record["portability_check"]["check_type"],
            "result_status": last_record["portability_check"]["result_status"],
            "performance_value": measurements[-1]["throughput_value"] if measurements else None,
            "required_nondefault_changes": last_record["portability_check"].get("required_nondefault_changes", []),
            "log_ref": relpath(last_record["scale_dir"] / "portability_check.json"),
        }
    ]

    portability = {
        "criterion_name": "portability",
        "evidence_status": "partial",
        "missing_data_flag": "not_missing" if successful_measurements else "external_resource_missing",
        "evidence_span_ids": [last_span],
        "normalized_observations": [
            "One platform lane was checked on the staged H100 host; no additional platform lane was verified in this pass."
        ]
        if successful_measurements
        else [
            "The staged H100 lane produced an explicit failure record before a pipeline-parallel measured run could complete."
        ],
        "literature_mode_allowed": False,
        "observed_mode_fields_needed": ["platform_support", "platform_coverage_score", "performance_consistency_score"],
        "target_platform_set": ["single_node_h100"],
        "platform_support": portability_support,
        "platform_coverage_score": 1.0 if successful_measurements else 0.0,
        "performance_consistency_score": None,
        "portability_index": None,
        "configuration_effort_notes": "Only the staged H100 lane was checked in this task, so portability remains partial by policy."
        if successful_measurements
        else "The H100 lane is explicitly marked failed for this anchor because the required pipeline-parallel training path is not implemented in the workspace benchmark package.",
    }

    performance = {
        "criterion_name": "performance",
        "evidence_status": performance_status,
        "missing_data_flag": "not_missing" if performance_status == "observed" else "external_resource_missing",
        "evidence_span_ids": [item["evidence_span_ids"][0] for item in successful_measurements] if successful_measurements else baseline_span_ids,
        "normalized_observations": [performance_note],
        "literature_mode_allowed": False,
        "observed_mode_fields_needed": ["scale_measurements"],
        "baseline_ref": "SCALE-1",
        "reported_runtimes": [],
        "reported_speedup_values": speedup_points,
        "reported_efficiency_values": efficiency_points,
        "quality_target_or_accuracy_guardrail": "Synthetic transformer training-step benchmark with fixed seed, optimizer family, precision, and sequence length.",
    }

    scalability = {
        "criterion_name": "scalability",
        "evidence_status": scalability_status,
        "missing_data_flag": "not_missing" if scalability_status == "observed" else "external_resource_missing",
        "evidence_span_ids": [item["evidence_span_ids"][0] for item in successful_measurements] if successful_measurements else baseline_span_ids,
        "normalized_observations": [scalability_note],
        "literature_mode_allowed": False,
        "observed_mode_fields_needed": ["strong_scaling_efficiency_by_scale"],
        "strong_scaling_efficiency_by_scale": efficiency_points,
        "scale_levels_tested": [item["scale_label"] for item in measurements],
        "efficiency_trend_slope": efficiency_slope,
        "efficiency_trend_summary": "Efficiency decreases as scale increases under the bounded v1 ladder."
        if efficiency_slope is not None and efficiency_slope < 0
        else ("Efficiency trend is flat to slightly positive under the bounded v1 ladder." if efficiency_slope is not None else None),
        "scale_coverage_score": len(measurements) / len(SCALE_CATALOG),
        "scalability_index": None,
    }

    complexity = {
        "criterion_name": "complexity",
        "evidence_status": "partial",
        "missing_data_flag": "not_missing",
        "evidence_span_ids": baseline_span_ids,
        "normalized_observations": [config["code_intrusiveness_note"]],
        "literature_mode_allowed": False,
        "observed_mode_fields_needed": ["implementation_complexity_points"],
        "algorithmic_complexity_points": None,
        "implementation_complexity_points": config["implementation_complexity_points"],
        "operational_complexity_points": config["operational_complexity_points"],
        "code_intrusiveness_note": config["code_intrusiveness_note"],
        "dependency_burden_note": config["dependency_burden_note"],
        "configuration_overhead_note": config["configuration_overhead_note"],
        "debuggability_note": config["debuggability_note"],
    }

    usefulness_status = config["usefulness_status"]
    useful_evidence_ids = [last_span] if usefulness_status != "unavailable" else baseline_span_ids
    usefulness = {
        "criterion_name": "usefulness",
        "evidence_status": usefulness_status,
        "missing_data_flag": "not_missing" if usefulness_status != "unavailable" else "external_resource_missing",
        "evidence_span_ids": useful_evidence_ids,
        "normalized_observations": [config["usefulness_note"]],
        "literature_mode_allowed": False,
        "observed_mode_fields_needed": [],
        "applicability_breadth": make_yes_no_slot(config["usefulness_slots"]["applicability_breadth"], useful_evidence_ids),
        "generalizability": make_yes_no_slot(config["usefulness_slots"]["generalizability"], useful_evidence_ids),
        "real_world_relevance": make_yes_no_slot(config["usefulness_slots"]["real_world_relevance"], useful_evidence_ids),
        "ease_of_adoption": make_yes_no_slot(config["usefulness_slots"]["ease_of_adoption"], baseline_span_ids),
        "community_impact": make_yes_no_slot(config["usefulness_slots"]["community_impact"], useful_evidence_ids),
    }

    sustainability = {
        "criterion_name": "sustainability",
        "evidence_status": "partial" if power_points else "unavailable",
        "missing_data_flag": "not_missing" if power_points else "external_resource_missing",
        "evidence_span_ids": [item["evidence_span_ids"][0] for item in successful_measurements] if successful_measurements else baseline_span_ids,
        "normalized_observations": [
            "Observed power telemetry was captured for every successful scale, but memory-bandwidth telemetry was not available in this pass."
        ]
        if successful_measurements
        else [
            "Some device power samples were captured during the failed pipeline-parallel baseline attempt, but no runtime or bandwidth evidence was available for a measured sustainability view."
        ]
        if power_points
        else ["No explicit power evidence was captured, so sustainability remains unavailable."],
        "literature_mode_allowed": False,
        "observed_mode_fields_needed": ["system_power_watts", "avg_memory_bandwidth_gbps"],
        "official_application_profile": None,
        "compute_rue": None,
        "memory_rue": None,
        "ppse": ppse_points,
        "mbepr": mbepr_points,
        "power_measurements": power_points,
        "memory_bandwidth_measurements": [],
    }

    packet = {
        "packet_schema_version": "paper_packet_v1",
        "paper_id": anchor_id,
        "packet_id": f"PACKET-{anchor_id}",
        "corpus_role": "anchor_case",
        "corpus_split_policy": {
            "exclude_from_model_training": True,
            "exclude_from_model_dev": True,
            "exclude_from_calibration": True,
            "exclude_from_judge_training": True,
            "annotation_visibility_of_historical_scores": "hidden",
        },
        "manifest_ref": {
            "manifest_path": "results/observed/anchor suite spec_anchor_suite_spec_v1.md",
            "manifest_row_id": anchor_id,
        },
        "bibliography": {
            "title": config["title"],
            "authors": ["NNoPP Benchmark"],
            "year": 2026,
            "venue": "Observed execution reference",
            "publication_type": "benchmark_run",
            "doi": None,
            "url": None,
            "reference_number_in_source": None,
        },
        "paper_profile": {
            "model_family": "transformer_or_llm",
            "task_family": ["language_modeling", "benchmarking"],
            "application_domain": ["nlp"],
            "parallelism_type": [config["parallelism_type"]],
            "parallelism_summary": config["parallelism_summary"],
            "framework_stack": config["framework_stack"],
            "code_artifact_mentions": [
                {
                    "artifact_label": "tools/anchor_bench.py",
                    "artifact_type": "workspace_benchmark_script",
                    "artifact_ref": "tools/anchor_bench.py",
                }
            ],
            "open_source_status": "available",
        },
        "raw_extraction": {
            "study_context": {
                "source_artifacts": [
                    {
                        "source_kind": "measured_run",
                        "path_or_citation": relpath(RUNS_DIR / anchor_id),
                        "evidence_mode": "observed",
                    }
                ],
                "baseline_definition": {
                    "baseline_type": "single_gpu_anchor_baseline",
                    "baseline_label": "SCALE-1",
                    "baseline_runtime_seconds": baseline_runtime,
                    "baseline_hardware": "single_node_h100",
                    "evidence_span_ids": baseline_span_ids,
                    "missing_data_flag": "not_missing" if baseline_runtime is not None else "external_resource_missing",
                },
                "comparison_systems": [],
                "datasets": [
                    {
                        "dataset_name": "synthetic_token_stream",
                        "dataset_role": "training_step_benchmark_input",
                        "dataset_scale": "fixed_random_seed_input",
                        "evidence_span_ids": baseline_span_ids,
                    }
                ],
                "hardware_platform_mentions": [
                    {
                        "platform_label": "single_node_h100",
                        "accelerator_type": "GPU",
                        "accelerator_count": 8,
                        "node_count": 1,
                        "interconnect": "NV18",
                        "support_quality": "native" if successful_measurements else "unsupported",
                        "evidence_span_ids": [last_span],
                    }
                ],
                "software_stack_mentions": config["framework_stack"],
                "deployment_scope": ["cluster", "single_node"],
                "mode_indicator": "observed",
            },
            "scale_measurements": measurements,
            "criteria_evidence": {
                "novelty": novelty,
                "portability": portability,
                "performance": performance,
                "scalability": scalability,
                "complexity": complexity,
                "usefulness": usefulness,
                "sustainability": sustainability,
            },
            "evidence_spans": spans,
        },
        "annotation_adjudication": {
            "annotation_status": "not_started",
            "human_annotations": [],
            "adjudication": {},
        },
        "quarantined_comparison_metadata": {
            "visibility": "hidden_from_annotators_and_models",
            "access_policy": "comparison_only_non_gold",
            "source_table": None,
            "historical_scores": {},
            "historical_rank": None,
            "missing_fields": [],
        },
        "derived_views": {
            "evidence_card_ref": relpath(CARD_DIR / f"CARD-{anchor_id}.json"),
            "last_card_exported_at": now,
            "export_rules_version": "evidence_card_v1",
        },
        "provenance": {
            "created_by": "project_release",
            "created_at": now,
            "updated_at": now,
            "source_of_truth_order": [
                "invited paper",
                "adjudicated human annotations",
                "deterministic metric code",
                "model outputs",
                "historical survey draft",
            ],
            "notes": [
                f"Observed anchor packet generated from anchor artifact telemetry under {relpath(RUNS_DIR / anchor_id)}.",
                "Packet remains separate from literature-mode records and does not overwrite any paper packet.",
                "Memory-bandwidth telemetry was unavailable in this pass, so sustainability remains bounded and non-final.",
            ],
        },
    }
    summary = {
        "anchor_id": anchor_id,
        "successful_scales": [item["scale_label"] for item in successful_measurements],
        "failed_scales": [item["scale_label"] for item in measurements if item["execution_time_seconds"] is None],
        "performance_status": performance["evidence_status"],
        "scalability_status": scalability["evidence_status"],
        "sustainability_status": sustainability["evidence_status"],
        "portability_status": portability["evidence_status"],
    }
    return packet, summary


def run_engine(packet_path: Path, output_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(ENGINE_PATH), str(packet_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    output_path.write_text(result.stdout, encoding="utf-8")


def write_summary(summaries: list[dict[str, Any]]) -> None:
    lines = [
        "# Anchor Execution Summary",
        "",
        f"**Date:** `{utc_now()}`",
        "**Prepared:** project release",
        "",
        "## Outcome",
        "- `ANCHOR-DP-001` completed the full `1/2/4/8` DDP ladder and was packaged into observed-mode packet, evidence-card, and deterministic-engine artifacts.",
        "- `ANCHOR-PP-001` produced an explicit pipeline-parallel failure record at the baseline attempt and was exported as a bounded failure packet rather than a silent omission.",
        "- `ANCHOR-TP-001` completed the full `1/2/4/8` tensor-parallel ladder after the optimizer foreach path was disabled for DTensor compatibility.",
        "",
        "## Export Index",
        "| Anchor | Successful scales | Failed scales | Performance | Scalability | Sustainability | Portability | Packet | Card | Engine |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for summary in summaries:
        anchor_id = summary["anchor_id"]
        lines.append(
            "| {anchor} | {success} | {failed} | {performance} | {scalability} | {sustainability} | {portability} | `{packet}` | `{card}` | `{engine}` |".format(
                anchor=anchor_id,
                success=", ".join(summary["successful_scales"]) if summary["successful_scales"] else "none",
                failed=", ".join(summary["failed_scales"]) if summary["failed_scales"] else "none",
                performance=summary["performance_status"],
                scalability=summary["scalability_status"],
                sustainability=summary["sustainability_status"],
                portability=summary["portability_status"],
                packet=relpath(PACKET_DIR / f"PACKET-{anchor_id}.json"),
                card=relpath(CARD_DIR / f"CARD-{anchor_id}.json"),
                engine=relpath(DERIVED_DIR / f"{anchor_id}_engine_result.json"),
            )
        )
    lines.extend(
        [
            "",
            "## Residual Risks",
            "- Only the staged H100 lane was exercised, so portability stays partial by policy.",
            "- No memory-bandwidth telemetry was captured in this pass, so sustainability remains bounded and does not claim full observed completeness.",
            "- The pipeline-parallel anchor is an explicit failure record, not a measured pipeline performance result.",
        ]
    )
    SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    PACKET_DIR.mkdir(parents=True, exist_ok=True)
    CARD_DIR.mkdir(parents=True, exist_ok=True)
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    for anchor_id in ("ANCHOR-DP-001", "ANCHOR-PP-001", "ANCHOR-TP-001"):
        packet, summary = build_packet(anchor_id)
        card = build_card(packet)
        packet_path = PACKET_DIR / f"PACKET-{anchor_id}.json"
        card_path = CARD_DIR / f"CARD-{anchor_id}.json"
        derived_path = DERIVED_DIR / f"{anchor_id}_engine_result.json"
        write_json(packet_path, packet)
        write_json(card_path, card)
        run_engine(packet_path, derived_path)
        summaries.append(summary)
    write_summary(summaries)
    print(json.dumps({"anchors": summaries, "summary_path": relpath(SUMMARY_PATH)}, indent=2))


if __name__ == "__main__":
    main()
