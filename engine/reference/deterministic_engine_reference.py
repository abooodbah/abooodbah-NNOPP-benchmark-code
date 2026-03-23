import json
import sys
from pathlib import Path


CRITERIA = (
    "novelty",
    "portability",
    "performance",
    "scalability",
    "complexity",
    "usefulness",
    "sustainability",
)

DEFAULT_SCALE_CATALOG = [1, 2, 4, 8, 16, 32]


def _to_float(value):
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _round(value, digits=4):
    if value is None:
        return None
    return round(float(value), digits)


def _normalize_percent(value):
    numeric = _to_float(value)
    if numeric is None:
        return None
    if 0 <= numeric <= 1.5:
        return numeric * 100.0
    return numeric


def _ratio(numerator, denominator):
    num = _to_float(numerator)
    den = _to_float(denominator)
    if num is None or den in (None, 0):
        return None
    return num / den


def _scale_label(entry):
    return entry.get("scale_label") or f"{entry.get('processor_or_device_count', 'unknown')}_devices"


def _reported_map(entries):
    values = {}
    for entry in entries or []:
        label = entry.get("scale_label")
        if label:
            values[label] = entry.get("value")
    return values


def _select_baseline(packet, baseline_label=None):
    scale_measurements = packet.get("raw_extraction", {}).get("scale_measurements", [])
    if baseline_label:
        for entry in scale_measurements:
            if _scale_label(entry) == baseline_label:
                return entry
    for entry in scale_measurements:
        if entry.get("processor_or_device_count") == 1:
            return entry
    return scale_measurements[0] if scale_measurements else {}


def _resolve_status(declared_status, present_count, required_count):
    if declared_status == "unavailable" or present_count == 0:
        return "unavailable"
    if declared_status == "partial" or present_count < required_count:
        return "partial"
    return "observed"


def _base_result(name, envelope):
    return {
        "criterion_name": name,
        "evidence_status": envelope.get("evidence_status", "unavailable"),
        "missing_data_flag": envelope.get("missing_data_flag", "not_reported_in_source"),
        "evidence_span_ids": envelope.get("evidence_span_ids", []),
        "score_candidate": None,
        "notes": [],
    }


def evaluate_yes_no_criterion(name, envelope, fields):
    result = _base_result(name, envelope)
    yes_count = 0
    answered_count = 0
    for field in fields:
        slot = envelope.get(field)
        if isinstance(slot, dict) and slot.get("value") in {"yes", "no", "unclear"}:
            answered_count += 1
            if slot.get("value") == "yes":
                yes_count += 1
    result["evidence_status"] = _resolve_status(
        envelope.get("evidence_status"),
        answered_count,
        len(fields),
    )
    if answered_count:
        result["score_candidate"] = {
            "yes_count": yes_count,
            "max_points": len(fields),
            "mapped_candidate": yes_count,
        }
    return result


def evaluate_portability(envelope):
    result = _base_result("portability", envelope)
    platform_support = envelope.get("platform_support", [])
    support_map = {"native": 1.0, "partial": 0.5, "unsupported": 0.0}

    coverage = _to_float(envelope.get("platform_coverage_score"))
    if coverage is None and platform_support:
        scores = [support_map.get(item.get("support_quality"), 0.0) for item in platform_support]
        coverage = sum(scores) / len(scores)

    consistency = _to_float(envelope.get("performance_consistency_score"))
    if consistency is None:
        supported = [
            _to_float(item.get("performance_value"))
            for item in platform_support
            if support_map.get(item.get("support_quality"), 0.0) > 0
            and _to_float(item.get("performance_value")) is not None
        ]
        if supported:
            consistency = _ratio(sum(supported) / len(supported), max(supported))

    portability_index = _to_float(envelope.get("portability_index"))
    if portability_index is None and coverage is not None and consistency is not None:
        portability_index = (coverage + consistency) / 2.0

    present = sum(value is not None for value in (coverage, consistency))
    result["evidence_status"] = _resolve_status(
        envelope.get("evidence_status"),
        present,
        2,
    )
    if present:
        result["score_candidate"] = {
            "platform_coverage_score": _round(coverage),
            "performance_consistency_score": _round(consistency),
            "mapped_candidate": _round(portability_index),
        }
    return result


def evaluate_performance(packet, envelope):
    result = _base_result("performance", envelope)
    scale_measurements = packet.get("raw_extraction", {}).get("scale_measurements", [])
    baseline_label = envelope.get("baseline_ref") or (
        packet.get("raw_extraction", {})
        .get("study_context", {})
        .get("baseline_definition", {})
        .get("baseline_label")
    )
    baseline = _select_baseline(packet, baseline_label)
    baseline_runtime = _to_float(
        packet.get("raw_extraction", {})
        .get("study_context", {})
        .get("baseline_definition", {})
        .get("baseline_runtime_seconds")
    )
    if baseline_runtime is None:
        baseline_runtime = _to_float(baseline.get("execution_time_seconds"))

    reported_speedup = _reported_map(envelope.get("reported_speedup_values"))
    reported_efficiency = _reported_map(envelope.get("reported_efficiency_values"))

    per_scale = []
    for entry in scale_measurements:
        processors = entry.get("processor_or_device_count")
        if processors in (None, 0, 1):
            continue
        label = _scale_label(entry)
        derived_speedup = _ratio(baseline_runtime, entry.get("execution_time_seconds"))

        chosen_speedup = _to_float(reported_speedup.get(label))
        if chosen_speedup is None:
            chosen_speedup = _to_float(entry.get("speedup_vs_baseline"))
        if chosen_speedup is None:
            chosen_speedup = derived_speedup

        reported_efficiency_percent = _normalize_percent(reported_efficiency.get(label))
        derived_efficiency_percent = None
        if chosen_speedup is not None:
            derived_efficiency_percent = (chosen_speedup / processors) * 100.0

        chosen_efficiency_percent = reported_efficiency_percent
        if chosen_efficiency_percent is None:
            chosen_efficiency_percent = _normalize_percent(entry.get("strong_scaling_efficiency"))
        if chosen_efficiency_percent is None:
            chosen_efficiency_percent = derived_efficiency_percent

        flags = []
        if (
            reported_efficiency_percent is not None
            and derived_efficiency_percent is not None
            and abs(reported_efficiency_percent - derived_efficiency_percent) > 0.5
        ):
            flags.append("reported_efficiency_mismatch_vs_speedup")

        per_scale.append(
            {
                "scale_label": label,
                "processor_or_device_count": processors,
                "reported_speedup": _round(_to_float(reported_speedup.get(label))),
                "derived_speedup": _round(derived_speedup),
                "chosen_speedup": _round(chosen_speedup),
                "reported_efficiency_percent": _round(reported_efficiency_percent),
                "derived_efficiency_percent": _round(derived_efficiency_percent),
                "chosen_efficiency_percent": _round(chosen_efficiency_percent),
                "flags": flags,
            }
        )

    present = sum(
        1
        for entry in per_scale
        if entry["chosen_speedup"] is not None and entry["chosen_efficiency_percent"] is not None
    )
    result["evidence_status"] = _resolve_status(
        envelope.get("evidence_status"),
        present,
        max(1, len(per_scale)),
    )
    if per_scale:
        result["score_candidate"] = {
            "baseline_label": _scale_label(baseline),
            "baseline_runtime_seconds": _round(baseline_runtime),
            "per_scale": per_scale,
        }
    return result


def _linear_regression_slope(xs, ys):
    if len(xs) < 2:
        return None
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    denominator = sum((x - x_mean) ** 2 for x in xs)
    if denominator == 0:
        return None
    return numerator / denominator


def evaluate_scalability(packet, envelope, performance_result):
    result = _base_result("scalability", envelope)
    scale_measurements = packet.get("raw_extraction", {}).get("scale_measurements", [])
    reported_efficiency = _reported_map(envelope.get("strong_scaling_efficiency_by_scale"))

    performance_by_label = {}
    if performance_result.get("score_candidate"):
        performance_by_label = {
            entry["scale_label"]: entry
            for entry in performance_result["score_candidate"]["per_scale"]
        }

    points = []
    for entry in scale_measurements:
        processors = entry.get("processor_or_device_count")
        if processors is None:
            continue
        label = _scale_label(entry)
        efficiency_percent = _normalize_percent(reported_efficiency.get(label))
        if efficiency_percent is None:
            efficiency_percent = _normalize_percent(entry.get("strong_scaling_efficiency"))
        if efficiency_percent is None and label in performance_by_label:
            efficiency_percent = performance_by_label[label]["chosen_efficiency_percent"]
        if processors == 1 and efficiency_percent is None:
            efficiency_percent = 100.0
        if efficiency_percent is None:
            continue
        points.append(
            {
                "scale_label": label,
                "processor_or_device_count": processors,
                "chosen_efficiency_percent": _round(efficiency_percent),
                "chosen_efficiency_ratio": _round(efficiency_percent / 100.0),
            }
        )

    tested_counts = sorted(
        {
            entry.get("processor_or_device_count")
            for entry in scale_measurements
            if entry.get("processor_or_device_count") is not None
        }
    )
    coverage = len(tested_counts) / len(DEFAULT_SCALE_CATALOG) if tested_counts else None
    slope = None
    if len(points) >= 2:
        xs = [entry["processor_or_device_count"] for entry in points]
        ys = [entry["chosen_efficiency_ratio"] for entry in points]
        slope = _linear_regression_slope(xs, ys)

    present = sum(value is not None for value in (coverage, slope))
    result["evidence_status"] = _resolve_status(
        envelope.get("evidence_status"),
        present,
        2,
    )
    if tested_counts:
        result["score_candidate"] = {
            "scale_levels_catalog": DEFAULT_SCALE_CATALOG,
            "tested_processor_counts": tested_counts,
            "scale_coverage_score": _round(coverage),
            "efficiency_trend_slope": _round(slope),
            "scalability_index_candidate": _to_float(envelope.get("scalability_index")),
            "per_scale": points,
        }
    return result


def evaluate_complexity(envelope):
    result = _base_result("complexity", envelope)
    algo = _to_float(envelope.get("algorithmic_complexity_points"))
    impl = _to_float(envelope.get("implementation_complexity_points"))
    oper = _to_float(envelope.get("operational_complexity_points"))
    present = sum(value is not None for value in (algo, impl, oper))
    result["evidence_status"] = _resolve_status(
        envelope.get("evidence_status"),
        present,
        3,
    )
    if present:
        result["score_candidate"] = {
            "algorithmic_complexity_points": algo,
            "implementation_complexity_points": impl,
            "operational_complexity_points": oper,
            "mapped_candidate": _round(sum(value for value in (algo, impl, oper) if value is not None)),
        }
    return result


def evaluate_sustainability(packet, envelope):
    result = _base_result("sustainability", envelope)
    scale_measurements = packet.get("raw_extraction", {}).get("scale_measurements", [])
    baseline = _select_baseline(packet)
    baseline_throughput = _to_float(baseline.get("throughput_value"))
    baseline_power = _to_float(baseline.get("system_power_watts"))
    baseline_bandwidth = _to_float(baseline.get("avg_memory_bandwidth_gbps"))
    reported_ppse = _reported_map(envelope.get("ppse"))
    reported_mbepr = _reported_map(envelope.get("mbepr"))

    per_scale = []
    for entry in scale_measurements:
        processors = entry.get("processor_or_device_count")
        if processors in (None, 0, 1):
            continue
        label = _scale_label(entry)
        throughput_ratio = _ratio(entry.get("throughput_value"), baseline_throughput)
        power_ratio = _ratio(entry.get("system_power_watts"), baseline_power)
        bandwidth_ratio = _ratio(entry.get("avg_memory_bandwidth_gbps"), baseline_bandwidth)

        derived_ppse = None
        if throughput_ratio is not None and power_ratio not in (None, 0):
            derived_ppse = throughput_ratio / power_ratio
        derived_mbepr = None
        if bandwidth_ratio is not None and power_ratio not in (None, 0):
            derived_mbepr = bandwidth_ratio / power_ratio

        chosen_ppse = _to_float(reported_ppse.get(label))
        if chosen_ppse is None:
            chosen_ppse = derived_ppse
        chosen_mbepr = _to_float(reported_mbepr.get(label))
        if chosen_mbepr is None:
            chosen_mbepr = derived_mbepr

        per_scale.append(
            {
                "scale_label": label,
                "processor_or_device_count": processors,
                "reported_ppse": _round(_to_float(reported_ppse.get(label))),
                "derived_ppse": _round(derived_ppse),
                "chosen_ppse": _round(chosen_ppse),
                "reported_mbepr": _round(_to_float(reported_mbepr.get(label))),
                "derived_mbepr": _round(derived_mbepr),
                "chosen_mbepr": _round(chosen_mbepr),
            }
        )

    present = sum(
        1
        for entry in per_scale
        if entry["chosen_ppse"] is not None and entry["chosen_mbepr"] is not None
    )
    result["evidence_status"] = _resolve_status(
        envelope.get("evidence_status"),
        present,
        max(1, len(per_scale)),
    )
    if per_scale or envelope.get("official_application_profile") is not None:
        result["score_candidate"] = {
            "official_application_profile": envelope.get("official_application_profile"),
            "compute_rue": envelope.get("compute_rue"),
            "memory_rue": envelope.get("memory_rue"),
            "per_scale": per_scale,
        }
    return result


def evaluate_packet(packet):
    criteria = packet.get("raw_extraction", {}).get("criteria_evidence", {})
    novelty = evaluate_yes_no_criterion(
        "novelty",
        criteria.get("novelty", {}),
        (
            "algorithmic_novelty_claim",
            "conceptual_innovation_claim",
            "design_originality_claim",
            "field_impact_claim",
            "unmet_need_claim",
        ),
    )
    portability = evaluate_portability(criteria.get("portability", {}))
    performance = evaluate_performance(packet, criteria.get("performance", {}))
    scalability = evaluate_scalability(packet, criteria.get("scalability", {}), performance)
    complexity = evaluate_complexity(criteria.get("complexity", {}))
    usefulness = evaluate_yes_no_criterion(
        "usefulness",
        criteria.get("usefulness", {}),
        (
            "applicability_breadth",
            "generalizability",
            "real_world_relevance",
            "ease_of_adoption",
            "community_impact",
        ),
    )
    sustainability = evaluate_sustainability(packet, criteria.get("sustainability", {}))
    return {
        "engine_version": "engine_reference_v1",
        "packet_schema_version": packet.get("packet_schema_version"),
        "paper_id": packet.get("paper_id"),
        "criterion_results": {
            "novelty": novelty,
            "portability": portability,
            "performance": performance,
            "scalability": scalability,
            "complexity": complexity,
            "usefulness": usefulness,
            "sustainability": sustainability
        }
    }


def main(argv):
    if len(argv) != 2:
        print("Usage: python deterministic_engine_reference.py <packet.json>")
        return 1
    packet_path = Path(argv[1])
    packet = json.loads(packet_path.read_text(encoding="utf-8"))
    print(json.dumps(evaluate_packet(packet), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
