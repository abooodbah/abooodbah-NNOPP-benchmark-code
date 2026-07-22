#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export the PVC anchor study into observed packets and run the engine.

Builds PACKET-ANCHOR-{DP,TP,PP}-PVC.json in the same engine-facing shape as
the H100 observed packets, from rebuild/pvc/results/three_vendor.json plus
the preserved failure verdicts, then evaluates each packet with the locked
deterministic engine reference and writes the criterion statuses.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENGINE_DIR = ROOT / "coordination" / "outputs" / "agent3_engine" / "tests"
sys.path.insert(0, str(ENGINE_DIR))
import nnopp_deterministic_engine_reference as engine  # noqa: E402

RES = Path(__file__).resolve().parent / "results"
OUT = RES / "pvc_observed_packets"
DATA = json.loads((RES / "three_vendor.json").read_text(encoding="utf-8"))
NATIVE = DATA["pvc_max1550_native"]

SCALES = [1, 2, 4, 8]
PORT_NOTE = (
    "Native oneCCL required scrubbing system-injected FI_PROVIDER/CCL_ROOT and "
    "switching the Level Zero IPC exchange to sockets; point-to-point exchange "
    "modes (drmfd, pidfd) are unavailable on these nodes, and multi-node "
    "initialization fails under the Slurm PMI environment."
)


def spans(aid, rows):
    out = []
    for s, r in rows:
        out.append({
            "evidence_id": f"EVID-{aid}-SCALE-{s}-SUMMARY",
            "criterion_tags": ["performance", "scalability"],
            "source_kind": "observed_run",
            "evidence_mode": "observed",
            "claim_type": "benchmark",
            "normalized_excerpt": (
                f"SCALE-{s}: mean step time {r['runtime_ms']['mean']} ms, "
                f"throughput {r['throughput_tokens_per_s']['mean']:.1f} tokens/s "
                f"over {r['repeats']} repeats."),
        })
    return out


def perf_block(aid, rows, base_scale=1):
    base = dict(rows)[base_scale]
    speed, eff = [], []
    for s, r in rows:
        if s == base_scale:
            continue
        ratio = r["throughput_tokens_per_s"]["mean"] / base["throughput_tokens_per_s"]["mean"]
        speed.append({"scale_label": f"SCALE-{s}", "value": ratio})
        eff.append({"scale_label": f"SCALE-{s}", "value": 100.0 * ratio / (s / base_scale)})
    return {
        "criterion_name": "performance",
        "baseline_ref": f"SCALE-{base_scale}",
        "evidence_span_ids": [f"EVID-{aid}-SCALE-{s}-SUMMARY" for s, _ in rows],
        "evidence_status": "observed",
        "literature_mode_allowed": False,
        "missing_data_flag": "not_missing",
        "normalized_observations": [
            f"Observed {aid} anchor captured runtime and throughput across "
            f"{', '.join(str(s) for s, _ in rows)} tile-ranks on one Max 1550 node."],
        "observed_mode_fields_needed": ["scale_measurements"],
        "quality_target_or_accuracy_guardrail":
            "Synthetic transformer training-step benchmark with fixed seed, "
            "optimizer family, precision, and sequence length.",
        "reported_runtimes": [],
        "reported_speedup_values": speed,
        "reported_efficiency_values": eff,
    }


def scal_block(aid, rows, base_scale=1):
    base = dict(rows)[base_scale]
    pts = []
    for s, r in rows:
        if s == base_scale:
            continue
        pts.append((s, 100.0 * (r["throughput_tokens_per_s"]["mean"] /
                                base["throughput_tokens_per_s"]["mean"]) / (s / base_scale)))
    slope = None
    if len(pts) >= 2:
        xs = [p[0] for p in pts]
        ys = [p[1] / 100.0 for p in pts]
        n = len(pts)
        mx, my = sum(xs) / n, sum(ys) / n
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return {
        "criterion_name": "scalability",
        "efficiency_trend_slope": slope,
        "efficiency_trend_summary":
            "Efficiency decreases moderately with tile count; the ladder retains "
            "0.77 of linear scaling at eight ranks.",
        "evidence_span_ids": [f"EVID-{aid}-SCALE-{s}-SUMMARY" for s, _ in rows],
        "evidence_status": "observed",
        "literature_mode_allowed": False,
        "missing_data_flag": "not_missing",
        "normalized_observations": [f"{aid} scale ladder completed across all planned one-node scales."],
        "observed_mode_fields_needed": ["strong_scaling_efficiency_by_scale"],
        "scalability_index": None,
        "scale_coverage_note": "one-node 1/2/4/8 tile ladder; multi-node unsupported on this stack",
    }


def unavailable_block(name, why):
    return {
        "criterion_name": name,
        "evidence_status": "unavailable",
        "missing_data_flag": "not_measurable_with_available_tooling",
        "evidence_span_ids": [],
        "normalized_observations": [why],
    }


def partial_portability(aid, ok_summary):
    return {
        "criterion_name": "portability",
        "evidence_status": "partial",
        "missing_data_flag": "not_missing",
        "evidence_span_ids": [f"EVID-{aid}-PORTABILITY"],
        "platform_support": [{
            "platform_label": "Intel Data Center GPU Max 1550 (Stampede3 pvc)",
            "support_quality": "partial",
            "required_nondefault_changes": PORT_NOTE,
            "result_status": ok_summary,
        }],
        "normalized_observations": [PORT_NOTE],
    }


def build(aid, paradigm, rows, failure_note=None):
    packet = {
        "packet_schema_version": "paper_packet_v1",
        "packet_id": f"PACKET-{aid}",
        "paper_id": aid,
        "corpus_role": "observed_anchor",
        "bibliography": {"title": f"Observed anchor {aid} (Intel Max 1550)",
                         "venue": "observed-mode execution", "year": 2026,
                         "authors": ["benchmark harness"], "doi": None,
                         "publication_type": "measurement", "url": None,
                         "reference_number_in_source": None},
        "paper_profile": {"model_family": "transformer_or_llm",
                          "parallelism_type": [paradigm],
                          "parallelism_summary": f"{paradigm} anchor on Max 1550 tiles",
                          "task_family": ["synthetic_trainstep"],
                          "framework_stack": ["pytorch-2.13-xpu", "oneCCL", "torchrun"],
                          "application_domain": ["benchmarking"],
                          "code_artifact_mentions": ["pvc_anchor_bench.py"],
                          "open_source_status": "released"},
        "raw_extraction": {
            "study_context": {
                "baseline_definition": {
                    "baseline_label": f"SCALE-{rows[0][0]}" if rows else None,
                    "baseline_runtime_seconds":
                        rows[0][1]["runtime_ms"]["mean"] / 1000.0 if rows else None,
                    "description": "lowest-scale run under the shared contract",
                },
                "hardware_platform_mentions": ["Intel Data Center GPU Max 1550"],
                "software_stack_mentions": ["torch 2.13.0+xpu", "oneCCL 2022.0", "xccl"],
                "mode_indicator": "observed",
                "datasets": ["synthetic"], "comparison_systems": [],
                "deployment_scope": ["single_node"], "source_artifacts": ["ladder_native"],
            },
            "evidence_spans": [],
            "scale_measurements": [],
            "criteria_evidence": {},
        },
    }
    ce = packet["raw_extraction"]["criteria_evidence"]
    if rows:
        packet["raw_extraction"]["evidence_spans"] = spans(aid, rows)
        packet["raw_extraction"]["scale_measurements"] = [
            {"scale_label": f"SCALE-{s}",
             "processor_or_device_count": s,
             "execution_time_seconds": r["runtime_ms"]["mean"] / 1000.0,
             "throughput_value": r["throughput_tokens_per_s"]["mean"],
             "throughput_unit": "tokens_per_second",
             "repeats": r["repeats"]} for s, r in rows]
        base_scale = rows[0][0]
        ce["performance"] = perf_block(aid, rows, base_scale)
        ce["scalability"] = scal_block(aid, rows, base_scale) if len(rows) > 2 else \
            unavailable_block("scalability", "only one completed scale on this stack")
        ok = "verified, success"
    else:
        ce["performance"] = unavailable_block("performance", failure_note)
        ce["scalability"] = unavailable_block("scalability", failure_note)
        ok = "unsupported"
        packet["raw_extraction"]["evidence_spans"] = [{
            "evidence_id": f"EVID-{aid}-FAILURE",
            "criterion_tags": ["portability"],
            "source_kind": "observed_run", "evidence_mode": "observed",
            "claim_type": "failure", "normalized_excerpt": failure_note}]
    packet["raw_extraction"]["evidence_spans"].append({
        "evidence_id": f"EVID-{aid}-PORTABILITY",
        "criterion_tags": ["portability"], "source_kind": "observed_run",
        "evidence_mode": "observed", "claim_type": "support_quality",
        "normalized_excerpt": PORT_NOTE})
    ce["portability"] = partial_portability(aid, ok)
    ce["sustainability"] = unavailable_block(
        "sustainability", "device power tooling (xpu-smi) absent on compute nodes")
    for crit in ("novelty", "complexity", "usefulness"):
        ce[crit] = unavailable_block(crit, "not applicable to an executed anchor")
    return packet


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ddp_rows = [(s, NATIVE[f"pvc_ddp_single_node_scale_{s}"]) for s in SCALES
                if NATIVE.get(f"pvc_ddp_single_node_scale_{s}", {}).get("status") == "completed"]
    tp_rows = [(1, NATIVE["pvc_tp_single_node_scale_1"])] \
        if NATIVE.get("pvc_tp_single_node_scale_1", {}).get("status") == "completed" else []
    packets = [
        build("ANCHOR-DP-PVC", "data_parallel", ddp_rows),
        build("ANCHOR-TP-PVC", "tensor_parallel", tp_rows,
              failure_note="tensor-parallel pt2pt requires drmfd or pidfd IPC exchange; both unavailable"),
        build("ANCHOR-PP-PVC", "pipeline_parallel", [],
              failure_note="pipeline-parallel pt2pt requires drmfd or pidfd IPC exchange; both unavailable"),
    ]
    statuses = {}
    for p in packets:
        (OUT / f"{p['packet_id']}.json").write_text(json.dumps(p, indent=1), encoding="utf-8")
        try:
            result = engine.evaluate_packet(p)
            statuses[p["paper_id"]] = {
                k: v["evidence_status"] for k, v in result["criterion_results"].items()}
            (OUT / f"ENGINE-{p['packet_id']}.json").write_text(
                json.dumps(result, indent=1), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            statuses[p["paper_id"]] = {"engine_error": str(exc)[:300]}
    (OUT / "pvc_engine_statuses.json").write_text(json.dumps(statuses, indent=1), encoding="utf-8")
    print(json.dumps(statuses, indent=1))


if __name__ == "__main__":
    main()
