from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import materialize_anchor_artifacts as base

from runtime_paths import DEFAULT_LIVE_RUNTIME_ROOT, ROOT

DEFAULT_RUNTIME_ROOT = DEFAULT_LIVE_RUNTIME_ROOT

ANCHORS: dict[str, dict[str, Any]] = {
    "ANCHOR-DP-MATURE": {
        "title": "Observed Anchor DDP Mature-Stack Run",
        "parallelism_type": "data_parallel",
        "parallelism_summary": "Mature-stack data-parallel anchor run for the observed branch with repeated-trial and multi-node-aware aggregation.",
        "framework_stack": ["PyTorch", "DeepSpeed", "CUDA"],
        "implementation_complexity_points": 2,
        "operational_complexity_points": 2,
        "code_intrusiveness_note": "DeepSpeed DDP path executed through the observed controller contract.",
        "dependency_burden_note": "Requires PyTorch distributed plus DeepSpeed on the target Slurm cluster.",
        "configuration_overhead_note": "DeepSpeed config, launch metadata, and repeated-trial orchestration are archived per configuration.",
        "debuggability_note": "Runtime-native logs, failure reports, and repeated-trial summaries are retained per configuration.",
        "usefulness_status": "partial",
        "usefulness_note": "Useful as the mature-stack DDP reference lane.",
        "usefulness_slots": {
            "applicability_breadth": "yes",
            "generalizability": "unclear",
            "real_world_relevance": "yes",
            "ease_of_adoption": "unclear",
            "community_impact": "unclear",
        },
    },
    "ANCHOR-TP-MATURE": {
        "title": "Observed Anchor TP Mature-Stack Companion Run",
        "parallelism_type": "tensor_parallel",
        "parallelism_summary": "Tensor-parallel mature-stack companion lane exported under the same aggregate contract.",
        "framework_stack": ["PyTorch", "torch.distributed", "DTensor", "CUDA"],
        "implementation_complexity_points": 3,
        "operational_complexity_points": 2,
        "code_intrusiveness_note": "TP uses the observed companion torch-distributed tensor-parallel path.",
        "dependency_burden_note": "Requires the torch.distributed tensor-parallel stack on the target cluster.",
        "configuration_overhead_note": "Tensor degree and repeated-trial metadata are archived per configuration.",
        "debuggability_note": "Runtime-native logs and repeated-trial summaries are retained for every TP configuration.",
        "usefulness_status": "partial",
        "usefulness_note": "Useful as the mature-stack TP comparison lane.",
        "usefulness_slots": {
            "applicability_breadth": "yes",
            "generalizability": "unclear",
            "real_world_relevance": "yes",
            "ease_of_adoption": "unclear",
            "community_impact": "unclear",
        },
    },
    "ANCHOR-PP-MATURE": {
        "title": "Observed Anchor PP Mature-Stack Run",
        "parallelism_type": "pipeline_parallel",
        "parallelism_summary": "Pipeline-parallel mature-stack anchor exported as either executed evidence or runtime-native failure evidence.",
        "framework_stack": ["PyTorch", "DeepSpeed", "CUDA"],
        "implementation_complexity_points": 3,
        "operational_complexity_points": 3,
        "code_intrusiveness_note": "PP uses the DeepSpeed PipelineModule branch under the observed controller.",
        "dependency_burden_note": "Requires DeepSpeed pipeline execution support on the target cluster.",
        "configuration_overhead_note": "Stage count, microbatch count, and repeated-trial metadata are archived per configuration.",
        "debuggability_note": "If PP fails, the runtime-native failure is preserved explicitly.",
        "usefulness_status": "partial",
        "usefulness_note": "Useful as the mature-runtime PP evidence lane, including explicit failures.",
        "usefulness_slots": {
            "applicability_breadth": "yes",
            "generalizability": "unclear",
            "real_world_relevance": "yes",
            "ease_of_adoption": "unclear",
            "community_impact": "unclear",
        },
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-root", default=str(DEFAULT_RUNTIME_ROOT))
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def node_suffix(node_count: int) -> str:
    return "SINGLE_NODE" if node_count == 1 else f"{node_count}_NODES"


def measurement_label(scale_label: str, node_count: int) -> str:
    return f"{scale_label}_{node_suffix(node_count)}"


def collect_records(runtime_root: Path, anchor_id: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    aggregate_root = runtime_root / "aggregate_runs"
    if not aggregate_root.exists():
        return records
    for config_dir in sorted(item for item in aggregate_root.iterdir() if item.is_dir()):
        manifest_path = config_dir / "run_manifest.json"
        if not manifest_path.exists():
            continue
        manifest = read_json(manifest_path)
        if manifest.get("anchor_id") != anchor_id:
            continue
        node_count = int(manifest.get("node_count", 1))
        summary_path = config_dir / "summary_metrics.json"
        failure_path = config_dir / "failure_report.json"
        records.append(
            {
                "config_dir": config_dir,
                "manifest": manifest,
                "summary": read_json(summary_path) if summary_path.exists() else None,
                "failure": read_json(failure_path) if failure_path.exists() else None,
                "build_check": read_json(config_dir / "build_check.json") if (config_dir / "build_check.json").exists() else {"status": "missing"},
                "portability_check": read_json(config_dir / "portability_check.json") if (config_dir / "portability_check.json").exists() else {"result_status": "missing"},
                "bandwidth": read_json(config_dir / "bandwidth_capture.json") if (config_dir / "bandwidth_capture.json").exists() else {},
                "scale_label": str(manifest["scale_label"]),
                "measurement_label": measurement_label(str(manifest["scale_label"]), node_count),
                "device_count": int(manifest.get("device_count", 0) or 0),
                "node_count": node_count,
                "topology_label": str(manifest.get("topology_label", "unknown")),
            }
        )
    records.sort(key=lambda item: (item["device_count"], item["node_count"], item["manifest"]["config_id"]))
    return records


def select_baseline(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    successes = [item for item in records if item["summary"] is not None]
    for item in successes:
        if item["device_count"] == 1 and item["node_count"] == 1:
            return item
    for item in successes:
        if item["node_count"] == 1:
            return item
    return successes[0] if successes else None


def build_packet(anchor_id: str, runtime_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    config = ANCHORS[anchor_id]
    records = collect_records(runtime_root, anchor_id)
    if not records:
        raise FileNotFoundError(anchor_id)

    spans: list[dict[str, Any]] = []
    span_map: dict[str, str] = {}
    for record in records:
        label = record["measurement_label"]
        evidence_id = f"EVID-{anchor_id}-{label}"
        if record["summary"] is not None:
            summary = record["summary"]
            excerpt = (
                f"{label} mean step time {summary['runtime_aggregate_ms']['mean'] / 1000.0:.6f}s, "
                f"throughput {summary['throughput_aggregate_tokens_per_s']['mean']:.2f} tokens/s, "
                f"power {summary['power_aggregate_watts']['mean']:.2f}W."
            )
            if record["bandwidth"].get("avg_memory_bandwidth_gbps") is not None:
                excerpt += f" Local bandwidth {float(record['bandwidth']['avg_memory_bandwidth_gbps']):.2f} GB/s."
            source_locator = {
                "aggregate_dir": base.relpath(record["config_dir"]),
                "summary_metrics": base.relpath(record["config_dir"] / "summary_metrics.json"),
                "run_manifest": base.relpath(record["config_dir"] / "run_manifest.json"),
                "bandwidth_capture": base.relpath(record["config_dir"] / "bandwidth_capture.json"),
            }
            claim_type = "measured_anchor_ladder_summary"
            criterion_tags = ["performance", "scalability", "sustainability", "portability"]
            note = "Topology-aware labels keep one-node and two-node equal-world-size points distinct."
        else:
            failure = record["failure"] or {}
            excerpt = (
                f"{label} failed with {failure.get('error_class', 'unknown')}: "
                f"{failure.get('error_message', 'missing failure message')}."
            )
            source_locator = {
                "aggregate_dir": base.relpath(record["config_dir"]),
                "run_manifest": base.relpath(record["config_dir"] / "run_manifest.json"),
                "failure_report": base.relpath(record["config_dir"] / "failure_report.json"),
            }
            claim_type = "explicit_anchor_failure"
            criterion_tags = ["performance", "scalability", "portability", "complexity", "usefulness"]
            note = "Runtime-native failure retained explicitly."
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
                "extractor_note": note,
            }
        )
        span_map[label] = evidence_id

    baseline = select_baseline(records)
    baseline_label = baseline["measurement_label"] if baseline is not None else records[0]["measurement_label"]
    baseline_runtime = None
    baseline_throughput = None
    baseline_power = None
    baseline_bandwidth = None
    if baseline is not None and baseline["summary"] is not None:
        baseline_runtime = baseline["summary"]["runtime_aggregate_ms"]["mean"] / 1000.0
        baseline_throughput = baseline["summary"]["throughput_aggregate_tokens_per_s"]["mean"]
        baseline_power = baseline["summary"]["power_aggregate_watts"]["mean"]
        baseline_bandwidth = baseline["bandwidth"].get("avg_memory_bandwidth_gbps")

    measurements: list[dict[str, Any]] = []
    speedup_points: list[dict[str, Any]] = []
    efficiency_points: list[dict[str, Any]] = []
    power_points: list[dict[str, Any]] = []
    bandwidth_points: list[dict[str, Any]] = []
    ppse_points: list[dict[str, Any]] = []
    mbepr_points: list[dict[str, Any]] = []
    for record in records:
        summary = record["summary"]
        runtime_seconds = summary["runtime_aggregate_ms"]["mean"] / 1000.0 if summary is not None else None
        throughput = summary["throughput_aggregate_tokens_per_s"]["mean"] if summary is not None else None
        power = summary["power_aggregate_watts"]["mean"] if summary is not None else None
        bandwidth = record["bandwidth"].get("avg_memory_bandwidth_gbps")
        speedup = None
        efficiency = None
        if baseline_runtime not in (None, 0) and runtime_seconds not in (None, 0):
            speedup = baseline_runtime / runtime_seconds
            efficiency = (speedup / record["device_count"]) * 100.0 if record["device_count"] else None
        measurements.append(
            {
                "scale_label": record["measurement_label"],
                "processor_or_device_count": record["device_count"],
                "node_count": record["node_count"],
                "execution_time_seconds": runtime_seconds,
                "throughput_value": throughput,
                "speedup_vs_baseline": speedup,
                "strong_scaling_efficiency": efficiency,
                "system_power_watts": power,
                "avg_memory_bandwidth_gbps": bandwidth,
                "evidence_mode": "observed",
                "evidence_span_ids": [span_map[record["measurement_label"]]],
            }
        )
        if speedup is not None:
            speedup_points.append({"scale_label": record["measurement_label"], "value": speedup})
        if efficiency is not None:
            efficiency_points.append(
                {
                    "scale_label": record["measurement_label"],
                    "processor_or_device_count": record["device_count"],
                    "value": efficiency,
                }
            )
        if power is not None:
            power_points.append({"scale_label": record["measurement_label"], "value": power})
        if bandwidth is not None:
            bandwidth_points.append({"scale_label": record["measurement_label"], "value": bandwidth})
        if (
            baseline_throughput not in (None, 0)
            and baseline_power not in (None, 0)
            and throughput is not None
            and power not in (None, 0)
        ):
            ppse_points.append(
                {
                    "scale_label": record["measurement_label"],
                    "value": (throughput / baseline_throughput) / (power / baseline_power),
                }
            )
        if (
            baseline_bandwidth not in (None, 0)
            and baseline_power not in (None, 0)
            and bandwidth is not None
            and power not in (None, 0)
        ):
            mbepr_points.append(
                {
                    "scale_label": record["measurement_label"],
                    "value": (bandwidth / baseline_bandwidth) / (power / baseline_power),
                }
            )

    successful = [item for item in measurements if item["execution_time_seconds"] is not None]
    baseline_span_ids = [span_map[baseline_label]] if baseline_label in span_map else []
    last_span = [successful[-1]["evidence_span_ids"][0]] if successful else baseline_span_ids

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
        "manifest_ref": {"manifest_path": "results/observed/runtime/NNOPP_OBSERVED_RUNBOOK_v1.md", "manifest_row_id": anchor_id},
        "bibliography": {
            "title": config["title"],
            "authors": ["NNoPP Benchmark"],
            "year": 2026,
            "venue": "Observed mature-stack execution",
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
            "code_artifact_mentions": [{"artifact_label": "tools/run_mature_stack_anchor_bench.py", "artifact_type": "workspace_benchmark_script", "artifact_ref": "tools/run_mature_stack_anchor_bench.py"}],
            "open_source_status": "available",
        },
        "raw_extraction": {
            "study_context": {
                "source_artifacts": [{"source_kind": "measured_run", "path_or_citation": base.relpath(runtime_root / "aggregate_runs"), "evidence_mode": "observed"}],
                "baseline_definition": {
                    "baseline_type": "observed_anchor_baseline",
                    "baseline_label": baseline_label,
                    "baseline_runtime_seconds": baseline_runtime,
                    "baseline_hardware": baseline["topology_label"] if baseline is not None else None,
                    "evidence_span_ids": baseline_span_ids,
                    "missing_data_flag": "not_missing" if baseline_runtime is not None else "external_resource_missing",
                },
                "comparison_systems": [],
                "datasets": [{"dataset_name": "synthetic_token_stream", "dataset_role": "training_step_benchmark_input", "dataset_scale": "fixed_random_seed_input", "evidence_span_ids": baseline_span_ids}],
                "hardware_platform_mentions": [
                    {
                        "platform_label": record["topology_label"],
                        "accelerator_type": "GPU",
                        "accelerator_count": record["device_count"],
                        "node_count": record["node_count"],
                        "interconnect": "InfiniBand+NVLink/NVSwitch" if record["node_count"] > 1 else "NVLink/NVSwitch",
                        "support_quality": "native" if record["summary"] is not None else "unsupported",
                        "evidence_span_ids": [span_map[record["measurement_label"]]],
                    }
                    for record in records
                ],
                "software_stack_mentions": config["framework_stack"],
                "deployment_scope": ["cluster", "single_node", "multi_node"],
                "mode_indicator": "observed",
            },
            "scale_measurements": measurements,
            "criteria_evidence": {
                "novelty": {
                    "criterion_name": "novelty",
                    "evidence_status": "unavailable",
                    "missing_data_flag": "requires_observed_run",
                    "evidence_span_ids": [],
                    "normalized_observations": [],
                    "literature_mode_allowed": True,
                    "observed_mode_fields_needed": [],
                    "algorithmic_novelty_claim": base.make_yes_no_slot("unclear", []),
                    "conceptual_innovation_claim": base.make_yes_no_slot("unclear", []),
                    "design_originality_claim": base.make_yes_no_slot("unclear", []),
                    "field_impact_claim": base.make_yes_no_slot("unclear", []),
                    "unmet_need_claim": base.make_yes_no_slot("unclear", []),
                },
                "portability": {
                    "criterion_name": "portability",
                    "evidence_status": "partial" if successful else "unavailable",
                    "missing_data_flag": "not_missing" if records else "external_resource_missing",
                    "evidence_span_ids": [span_map[record["measurement_label"]] for record in records],
                    "normalized_observations": ["Observed portability is bounded to the validated Together H100 SXM cluster surface."],
                    "literature_mode_allowed": False,
                    "observed_mode_fields_needed": ["platform_support", "platform_coverage_score", "performance_consistency_score"],
                    "target_platform_set": sorted({record["topology_label"] for record in records}),
                    "platform_support": [
                        {
                            "platform_label": record["topology_label"],
                            "verification_tier": record["portability_check"].get("verification_tier"),
                            "support_quality": "native" if record["summary"] is not None else "unsupported",
                            "check_type": record["portability_check"].get("check_type"),
                            "result_status": record["portability_check"].get("result_status"),
                            "performance_value": record["summary"]["throughput_aggregate_tokens_per_s"]["mean"] if record["summary"] is not None else None,
                            "required_nondefault_changes": record["portability_check"].get("required_nondefault_changes", []),
                            "log_ref": base.relpath(record["config_dir"] / "portability_check.json"),
                        }
                        for record in records
                    ],
                    "platform_coverage_score": 1.0 if successful else 0.0,
                    "performance_consistency_score": None,
                    "portability_index": None,
                    "configuration_effort_notes": "Observed portability remains bounded to the validated Together cluster surface.",
                },
                "performance": {
                    "criterion_name": "performance",
                    "evidence_status": "observed" if baseline_runtime is not None and len(successful) >= 2 else "unavailable",
                    "missing_data_flag": "not_missing" if successful else "external_resource_missing",
                    "evidence_span_ids": [item["evidence_span_ids"][0] for item in successful] if successful else baseline_span_ids,
                    "normalized_observations": ["Observed runtime and throughput are preserved under topology-aware labels so equal-world-size one-node and two-node points remain distinct."],
                    "literature_mode_allowed": False,
                    "observed_mode_fields_needed": ["scale_measurements"],
                    "baseline_ref": baseline_label,
                    "reported_runtimes": [],
                    "reported_speedup_values": speedup_points,
                    "reported_efficiency_values": [{"scale_label": item["scale_label"], "value": item["value"]} for item in efficiency_points],
                    "quality_target_or_accuracy_guardrail": "Synthetic transformer training-step benchmark with fixed seed, optimizer family, precision, and sequence length.",
                },
                "scalability": {
                    "criterion_name": "scalability",
                    "evidence_status": "observed" if len(efficiency_points) >= 2 else "unavailable",
                    "missing_data_flag": "not_missing" if successful else "external_resource_missing",
                    "evidence_span_ids": [item["evidence_span_ids"][0] for item in successful] if successful else baseline_span_ids,
                    "normalized_observations": ["Topology-aware labels preserve one-node and two-node ladder points without collapsing duplicate scale names."],
                    "literature_mode_allowed": False,
                    "observed_mode_fields_needed": ["strong_scaling_efficiency_by_scale"],
                    "strong_scaling_efficiency_by_scale": efficiency_points,
                    "scale_levels_tested": [item["scale_label"] for item in measurements],
                    "efficiency_trend_slope": None,
                    "efficiency_trend_summary": "Topology-aware labels preserve equal-world-size one-node and two-node comparison points.",
                    "scale_coverage_score": len(measurements) / len(base.SCALE_CATALOG),
                    "scalability_index": None,
                },
                "complexity": {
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
                },
                "usefulness": {
                    "criterion_name": "usefulness",
                    "evidence_status": config["usefulness_status"],
                    "missing_data_flag": "not_missing" if records else "external_resource_missing",
                    "evidence_span_ids": last_span,
                    "normalized_observations": [config["usefulness_note"]],
                    "literature_mode_allowed": False,
                    "observed_mode_fields_needed": [],
                    "applicability_breadth": base.make_yes_no_slot(config["usefulness_slots"]["applicability_breadth"], last_span),
                    "generalizability": base.make_yes_no_slot(config["usefulness_slots"]["generalizability"], last_span),
                    "real_world_relevance": base.make_yes_no_slot(config["usefulness_slots"]["real_world_relevance"], last_span),
                    "ease_of_adoption": base.make_yes_no_slot(config["usefulness_slots"]["ease_of_adoption"], baseline_span_ids),
                    "community_impact": base.make_yes_no_slot(config["usefulness_slots"]["community_impact"], last_span),
                },
                "sustainability": {
                    "criterion_name": "sustainability",
                    "evidence_status": "partial" if (power_points or bandwidth_points) else "unavailable",
                    "missing_data_flag": "not_missing" if (power_points or bandwidth_points) else "external_resource_missing",
                    "evidence_span_ids": [item["evidence_span_ids"][0] for item in successful] if successful else baseline_span_ids,
                    "normalized_observations": ["Validated local bandwidth and power telemetry are preserved directly; inter-node numeric fabric counters remain bounded when permission-blocked."],
                    "literature_mode_allowed": False,
                    "observed_mode_fields_needed": ["system_power_watts", "avg_memory_bandwidth_gbps"],
                    "official_application_profile": None,
                    "compute_rue": None,
                    "memory_rue": None,
                    "ppse": ppse_points,
                    "mbepr": mbepr_points,
                    "power_measurements": power_points,
                    "memory_bandwidth_measurements": bandwidth_points,
                },
            },
            "evidence_spans": spans,
        },
        "annotation_adjudication": {"annotation_status": "not_started", "human_annotations": [], "adjudication": {}},
        "quarantined_comparison_metadata": {"visibility": "hidden_from_annotators_and_models", "access_policy": "comparison_only_non_gold", "source_table": None, "historical_scores": {}, "historical_rank": None, "missing_fields": []},
        "derived_views": {
            "evidence_card_ref": base.relpath(base.CARD_DIR / f"CARD-{anchor_id}.json"),
            "last_card_exported_at": base.utc_now(),
            "export_rules_version": "evidence_card_v1",
        },
        "provenance": {
            "created_by": "project_release",
            "created_at": base.utc_now(),
            "updated_at": base.utc_now(),
            "source_of_truth_order": ["invited paper", "adjudicated human annotations", "deterministic metric code", "model outputs", "historical survey draft"],
            "notes": [
                f"Observed mature-stack packet generated from {base.relpath(runtime_root / 'aggregate_runs')}.",
                "Packet remains separate from the frozen anchor literature and observed-mode records.",
                "Topology-aware labels preserve one-node and two-node equal-world-size points without ambiguous duplicate scale labels.",
            ],
        },
    }
    summary = {
        "anchor_id": anchor_id,
        "successful_scales": [item["scale_label"] for item in successful],
        "failed_scales": [item["scale_label"] for item in measurements if item["execution_time_seconds"] is None],
        "performance_status": packet["raw_extraction"]["criteria_evidence"]["performance"]["evidence_status"],
        "scalability_status": packet["raw_extraction"]["criteria_evidence"]["scalability"]["evidence_status"],
        "sustainability_status": packet["raw_extraction"]["criteria_evidence"]["sustainability"]["evidence_status"],
        "portability_status": packet["raw_extraction"]["criteria_evidence"]["portability"]["evidence_status"],
    }
    return packet, summary


def write_summary(summaries: list[dict[str, Any]], summary_path: Path) -> None:
    lines = [
        "# Mature-Stack Materialization Summary",
        "",
        f"**Date:** `{base.utc_now()}`",
        "**Prepared:** project release",
        "",
        "## Export Index",
        "| Anchor | Successful scales | Failed scales | Performance | Scalability | Sustainability | Portability |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for summary in summaries:
        lines.append(
            "| {anchor} | {success} | {failed} | {performance} | {scalability} | {sustainability} | {portability} |".format(
                anchor=summary["anchor_id"],
                success=", ".join(summary["successful_scales"]) if summary["successful_scales"] else "none",
                failed=", ".join(summary["failed_scales"]) if summary["failed_scales"] else "none",
                performance=summary["performance_status"],
                scalability=summary["scalability_status"],
                sustainability=summary["sustainability_status"],
                portability=summary["portability_status"],
            )
        )
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    runtime_root = Path(args.runtime_root).resolve()
    base.PACKET_DIR = runtime_root / "observed_packets"
    base.CARD_DIR = runtime_root / "observed_evidence_cards"
    base.DERIVED_DIR = runtime_root / "derived"
    base.SUMMARY_PATH = runtime_root / "NNOPP_OBSERVED_MATERIALIZATION_SUMMARY_v1.md"
    base.PACKET_DIR.mkdir(parents=True, exist_ok=True)
    base.CARD_DIR.mkdir(parents=True, exist_ok=True)
    base.DERIVED_DIR.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, Any]] = []
    for anchor_id in ANCHORS:
        try:
            packet, summary = build_packet(anchor_id, runtime_root)
        except FileNotFoundError:
            continue
        packet_path = base.PACKET_DIR / f"PACKET-{anchor_id}.json"
        card_path = base.CARD_DIR / f"CARD-{anchor_id}.json"
        derived_path = base.DERIVED_DIR / f"{anchor_id}_engine_result.json"
        base.write_json(packet_path, packet)
        base.write_json(card_path, base.build_card(packet))
        base.run_engine(packet_path, derived_path)
        summaries.append(summary)

    write_summary(summaries, base.SUMMARY_PATH)
    print(json.dumps({"anchors": summaries, "summary_path": base.SUMMARY_PATH.relative_to(ROOT).as_posix()}, indent=2))


if __name__ == "__main__":
    main()
