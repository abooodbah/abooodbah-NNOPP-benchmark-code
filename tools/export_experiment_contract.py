from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

from runtime_paths import DEFAULT_LIVE_RUNTIME_ROOT, ROOT
from runtime_common import ensure_dir, read_json, utc_now, write_json
from telemetry import load_telemetry_profile
from experiment_validation_common import SCHEMA_VERSION

DEFAULT_PLAN = ROOT / "tools" / "assets" / "observed" / "plans" / "execution_matrix_v1.json"
DEFAULT_RUNTIME_ROOT = DEFAULT_LIVE_RUNTIME_ROOT
PARADIGM_TO_ANCHOR = {
    "ddp": "ANCHOR-DP-MATURE",
    "tp": "ANCHOR-TP-MATURE",
    "pp": "ANCHOR-PP-MATURE",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-root", default=str(DEFAULT_RUNTIME_ROOT))
    parser.add_argument("--plan-file", default=str(DEFAULT_PLAN))
    parser.add_argument("--plan")
    return parser.parse_args()


def scope_for_node_count(node_count: int) -> str:
    return "multi_node" if node_count > 1 else "single_node"


def scale_label(device_count: int) -> str:
    return f"SCALE-{device_count}"


def trial_id(trial_index: int) -> str:
    return f"trial{trial_index:02d}"


def repeat_id(trial_index: int) -> str:
    return f"repeat_{trial_index:02d}"


def repeat_ids_for_count(count: int) -> list[str]:
    return [repeat_id(index) for index in range(1, count + 1)]


def config_id_for(mode: str, node_count: int, device_count: int) -> str:
    return f"{mode}_{scope_for_node_count(node_count)}_scale_{device_count}"


def previous_power_of_two(device_count: int) -> int | None:
    if device_count <= 2:
        return None
    return device_count // 2


def relpath(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def load_plan(plan_file: Path, plan_name: str) -> dict[str, Any]:
    payload = json.loads(plan_file.read_text(encoding="utf-8"))
    if plan_name not in payload["plans"]:
        raise KeyError(f"Unknown plan: {plan_name}")
    return payload["plans"][plan_name]


def first_number(payload: Any, paths: list[tuple[str, ...]]) -> float | None:
    for keys in paths:
        current = payload
        for key in keys:
            if not isinstance(current, dict) or key not in current:
                current = None
                break
            current = current[key]
        if current is None:
            continue
        try:
            return float(current)
        except (TypeError, ValueError):
            continue
    return None


def sort_repeat_ids(values: list[str]) -> list[str]:
    return sorted(values, key=lambda value: int(value.split("_")[-1]))


def build_stage_layout(device_count: int, stage_count: int) -> list[dict[str, Any]]:
    if stage_count <= 0 or device_count <= 0:
        return []
    base = device_count // stage_count
    extra = device_count % stage_count
    next_rank = 0
    layout: list[dict[str, Any]] = []
    for stage_index in range(stage_count):
        width = base + (1 if stage_index < extra else 0)
        ranks = list(range(next_rank, next_rank + width))
        layout.append(
            {
                "stage_index": stage_index,
                "planned_global_ranks": ranks,
            }
        )
        next_rank += width
    return layout


def telemetry_profile_payload(config: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    return load_telemetry_profile(config.get("telemetry_profile", defaults.get("telemetry_profile")))


def explicit_value(payload: dict[str, Any], key: str, default: Any) -> Any:
    return payload[key] if key in payload else default


def bandwidth_required(profile: dict[str, Any]) -> bool:
    return bool(profile.get("surfaces", {}).get("local_bandwidth", {}).get("required_by_default", False))


def fabric_inventory_required(profile: dict[str, Any]) -> bool:
    return bool(profile.get("surfaces", {}).get("fabric_inventory", {}).get("required_by_default", False))


def communication_required(profile: dict[str, Any]) -> bool:
    return bool(profile.get("surfaces", {}).get("communication_isolation", {}).get("required_by_default", True))


def profiler_required(config: dict[str, Any], defaults: dict[str, Any], profile: dict[str, Any]) -> bool:
    if not communication_required(profile):
        return False
    return bool(config.get("enable_torch_profiler", True) and config.get("write_profiler_trace", True))


def telemetry_profile_id(profile: dict[str, Any]) -> str | None:
    value = profile.get("profile_id")
    return str(value) if value else None


def base_spec(run_id: str) -> dict[str, Any]:
    profile = load_telemetry_profile(None)
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "defaults": {
            "expected_repeat_ids": ["repeat_01"],
            "require_bandwidth_metrics": bandwidth_required(profile),
            "require_communication_metrics": communication_required(profile),
            "require_profiler_trace": communication_required(profile),
            "require_compute_communication_isolation": communication_required(profile),
            "require_fabric_inventory": fabric_inventory_required(profile),
        },
        "requirements": {
            "cluster_supports_multi_node": False,
            "require_cross_node_extension": False,
            "require_distributed_runtime_provenance": True,
            "require_nccl_version_for_distributed_runs": True,
            "telemetry_profile_id": telemetry_profile_id(profile),
            "telemetry_surfaces": profile.get("surfaces", {}),
            "tp_coverage": {
                "status": "included",
                "justification": "",
            },
        },
        "planned_configs": [],
        "contract_export": {
            "generated_at": utc_now(),
            "exporter": "tools/export_experiment_contract.py",
        },
    }


def inferred_baseline_reference(config: dict[str, Any], device_count: int) -> str | None:
    mode = str(config["mode"])
    node_count = int(config["node_count"])
    if device_count == 1:
        return None
    if mode == "ddp":
        if node_count == 1:
            return config_id_for("ddp", 1, 1)
        if device_count in {4, 8}:
            return config_id_for("ddp", 1, device_count)
        previous = previous_power_of_two(device_count)
        return config_id_for("ddp", node_count, previous) if previous is not None else None
    if mode == "tp":
        if node_count == 1:
            return config_id_for("tp", 1, 1)
        if device_count in {4, 8}:
            return config_id_for("tp", 1, device_count)
        previous = previous_power_of_two(device_count)
        return config_id_for("tp", node_count, previous) if previous is not None else None
    if mode == "pp":
        if node_count == 1:
            if device_count == 2:
                return config_id_for("ddp", 1, 2)
            previous = previous_power_of_two(device_count)
            return config_id_for("pp", 1, previous) if previous is not None else None
        if device_count in {4, 8}:
            return config_id_for("pp", 1, device_count)
        previous = previous_power_of_two(device_count)
        return config_id_for("pp", node_count, previous) if previous is not None else None
    return None


def provenance_note_for(config: dict[str, Any], device_count: int) -> str:
    mode = str(config["mode"])
    node_count = int(config["node_count"])
    baseline = inferred_baseline_reference(config, device_count)
    if node_count == 1 and mode in {"ddp", "tp"}:
        baseline_text = baseline or "none"
        return (
            f"Single-node strong-scaling ladder for {config['parallelism_type']} via "
            f"{config['runtime_backend']}; baseline reference is {baseline_text}."
        )
    if node_count == 1 and mode == "pp":
        if device_count == 2:
            return (
                "Single-node PP entry point with no 1-GPU PP baseline; uses the equal-world-size "
                f"DDP control {baseline} to avoid an inherited placeholder baseline."
            )
        return (
            f"Single-node PP scaling point with stage and microbatch counts matched to world size; "
            f"baseline reference is the prior PP rung {baseline}."
        )
    if node_count > 1 and device_count in {4, 8}:
        return (
            f"Cross-node equal-world-size comparison point for {config['parallelism_type']} via "
            f"{config['runtime_backend']}; contrasts against single-node baseline {baseline}."
        )
    return (
        f"Cross-node scaling-extension point for {config['parallelism_type']} via "
        f"{config['runtime_backend']}; baseline reference is the prior cross-node rung {baseline}."
    )


def planned_config_entry(
    plan_name: str,
    config: dict[str, Any],
    device_count: int,
    defaults: dict[str, Any],
) -> dict[str, Any]:
    repeat_ids = repeat_ids_for_count(int(config["trial_count"]))
    profile = telemetry_profile_payload(config, defaults)
    baseline_reference = explicit_value(
        config,
        "baseline_reference_config_id",
        inferred_baseline_reference(config, int(device_count)),
    )
    baseline_reference_policy = explicit_value(
        config,
        "baseline_reference_policy",
        None,
    )
    require_bandwidth_metrics = bool(
        explicit_value(config, "require_bandwidth_metrics", bandwidth_required(profile))
    )
    require_communication_metrics = bool(
        explicit_value(config, "require_communication_metrics", communication_required(profile))
    )
    require_profiler_trace = bool(
        explicit_value(config, "require_profiler_trace", profiler_required(config, defaults, profile))
    )
    require_compute_communication_isolation = bool(
        explicit_value(
            config,
            "require_compute_communication_isolation",
            communication_required(profile),
        )
    )
    require_fabric_inventory = bool(
        explicit_value(config, "require_fabric_inventory", fabric_inventory_required(profile))
    )
    bandwidth_scope = explicit_value(
        config,
        "bandwidth_scope",
        profile.get("surfaces", {}).get("local_bandwidth", {}).get(
            "scope",
            "local_memory_and_intra_node_peer_bandwidth",
        ),
    )
    notes_suffix = (
        f"; baseline_policy={baseline_reference_policy}."
        if baseline_reference_policy
        else "."
    )
    notes = (
        f"Generated from observed plan {plan_name}; anchor={config['anchor_id']}; "
        f"runtime_backend={config['runtime_backend']}; topology={config['topology_label']}; "
        f"baseline_reference={baseline_reference or 'none'}; "
        f"telemetry_profile={telemetry_profile_id(profile) or 'none'}{notes_suffix}"
    )
    return {
        "config_id": config_id_for(config["mode"], int(config["node_count"]), device_count),
        "paradigm": config["mode"],
        "parallelism_type": config["parallelism_type"],
        "runtime_backend": config["runtime_backend"],
        "implementation_id": config["implementation_id"],
        "scope": scope_for_node_count(int(config["node_count"])),
        "device_count": int(device_count),
        "node_count": int(config["node_count"]),
        "expected_repeat_ids": repeat_ids,
        "allow_failure": bool(config["mode"] == "pp"),
        "micro_batch_size": int(config.get("micro_batch_size", 8)),
        "precision_mode": str(config.get("precision", defaults.get("precision", "bf16"))),
        "warmup_steps": int(config.get("warmup_steps", defaults.get("warmup_steps", 3))),
        "measured_steps": int(config.get("measured_steps", defaults.get("measured_steps", 10))),
        "activation_checkpointing": str(config.get("activation_checkpointing", "disabled")),
        "baseline_reference_config_id": baseline_reference,
        "baseline_reference_policy": baseline_reference_policy,
        "provenance_note": provenance_note_for(config, int(device_count)),
        "telemetry_profile_id": telemetry_profile_id(profile),
        "require_bandwidth_metrics": require_bandwidth_metrics,
        "require_communication_metrics": require_communication_metrics,
        "require_profiler_trace": require_profiler_trace,
        "require_compute_communication_isolation": require_compute_communication_isolation,
        "require_fabric_inventory": require_fabric_inventory,
        "bandwidth_scope": bandwidth_scope,
        "fabric_counter_policy": (
            "bounded_if_permission_blocked"
            if int(config["node_count"]) > 1
            else "not_applicable"
        ),
        "require_pp_schedule": bool(config["mode"] == "pp"),
        "pipeline_stages": int(config["pipeline_stages"]) if config["mode"] == "pp" and config.get("pipeline_stages") is not None else None,
        "pipeline_microbatches": int(config["pipeline_microbatches"]) if config["mode"] == "pp" and config.get("pipeline_microbatches") is not None else None,
        "tensor_parallel_degree": (
            int(config.get("tensor_parallel_degree", device_count))
            if config["mode"] == "tp"
            else None
        ),
        "notes": notes,
    }


def merge_config_entries(existing: dict[str, Any], new_entry: dict[str, Any]) -> dict[str, Any]:
    merged = dict(existing)
    key_fields = (
        "config_id",
        "paradigm",
        "parallelism_type",
        "runtime_backend",
        "implementation_id",
        "scope",
        "device_count",
        "node_count",
    )
    for field in key_fields:
        if existing[field] != new_entry[field]:
            raise ValueError(f"Conflicting planned config field {field} for {existing['config_id']}")
    merged["expected_repeat_ids"] = sort_repeat_ids(
        list(set(existing.get("expected_repeat_ids", [])) | set(new_entry.get("expected_repeat_ids", [])))
    )
    for field in (
        "allow_failure",
        "require_bandwidth_metrics",
        "require_communication_metrics",
        "require_profiler_trace",
        "require_compute_communication_isolation",
        "require_fabric_inventory",
        "require_pp_schedule",
    ):
        if field in new_entry:
            merged[field] = bool(new_entry.get(field, False))
        else:
            merged[field] = bool(existing.get(field, False))
    scalar_fields = (
        "micro_batch_size",
        "precision_mode",
        "warmup_steps",
        "measured_steps",
        "activation_checkpointing",
        "pipeline_stages",
        "pipeline_microbatches",
        "tensor_parallel_degree",
        "baseline_reference_config_id",
        "baseline_reference_policy",
        "provenance_note",
        "telemetry_profile_id",
        "bandwidth_scope",
        "fabric_counter_policy",
    )
    for field in scalar_fields:
        existing_value = existing.get(field)
        new_value = new_entry.get(field)
        if new_value not in (None, "", []):
            merged[field] = new_value
        else:
            merged[field] = existing_value
    note_fragments: list[str] = []
    for value in (existing.get("notes"), new_entry.get("notes")):
        if not value:
            continue
        for fragment in str(value).split(" | "):
            fragment = fragment.strip()
            if fragment:
                note_fragments.append(fragment)
    merged["notes"] = " | ".join(dict.fromkeys(note_fragments))
    return merged


def merge_spec_payload(existing: dict[str, Any], fragment: dict[str, Any]) -> dict[str, Any]:
    planned_by_id = {
        item["config_id"]: dict(item)
        for item in existing.get("planned_configs", [])
    }
    for entry in fragment.get("planned_configs", []):
        config_id = entry["config_id"]
        if config_id in planned_by_id:
            planned_by_id[config_id] = merge_config_entries(planned_by_id[config_id], entry)
        else:
            planned_by_id[config_id] = dict(entry)

    planned_configs = sorted(
        planned_by_id.values(),
        key=lambda item: (item["scope"], item["paradigm"], int(item["device_count"])),
    )
    default_repeats = ["repeat_01"]
    for item in planned_configs:
        if len(item["expected_repeat_ids"]) > len(default_repeats):
            default_repeats = list(item["expected_repeat_ids"])
    fragment_defaults = fragment.get("defaults", {})
    fragment_requirements = fragment.get("requirements", {})
    existing_requirements = existing.get("requirements", {})
    default_require_bandwidth = any(
        bool(item.get("require_bandwidth_metrics", False))
        for item in planned_configs
    )
    default_require_communication = any(
        bool(item.get("require_communication_metrics", False))
        for item in planned_configs
    )
    default_require_profiler = any(
        bool(item.get("require_profiler_trace", False))
        for item in planned_configs
    )
    default_require_isolation = any(
        bool(item.get("require_compute_communication_isolation", False))
        for item in planned_configs
    )
    default_require_fabric = any(
        bool(item.get("require_fabric_inventory", False))
        for item in planned_configs
    )

    merged = dict(existing)
    merged["planned_configs"] = planned_configs
    merged["defaults"] = {
        "expected_repeat_ids": default_repeats,
        "require_bandwidth_metrics": default_require_bandwidth,
        "require_communication_metrics": default_require_communication,
        "require_profiler_trace": default_require_profiler,
        "require_compute_communication_isolation": default_require_isolation,
        "require_fabric_inventory": default_require_fabric,
    }
    has_tp = any(item["paradigm"] == "tp" for item in planned_configs)
    merged["requirements"] = {
        "cluster_supports_multi_node": bool(
            existing_requirements.get("cluster_supports_multi_node", False)
            or fragment_requirements.get("cluster_supports_multi_node", False)
            or any(item["node_count"] > 1 for item in planned_configs)
        ),
        "require_cross_node_extension": bool(
            existing_requirements.get("require_cross_node_extension", False)
            or fragment_requirements.get("require_cross_node_extension", False)
            or any(item["scope"] == "multi_node" for item in planned_configs)
        ),
        "require_distributed_runtime_provenance": True,
        "require_nccl_version_for_distributed_runs": True,
        "telemetry_profile_id": (
            fragment_requirements.get("telemetry_profile_id")
            or existing_requirements.get("telemetry_profile_id")
        ),
        "telemetry_surfaces": (
            fragment_requirements.get("telemetry_surfaces")
            or existing_requirements.get("telemetry_surfaces", {})
        ),
        "tp_coverage": {
            "status": "included" if has_tp else "excluded",
            "justification": (
                ""
                if has_tp
                else "No TP configs are present in the exported observed runtime matrix. Any promoted batch must document the exclusion explicitly before launch."
            ),
        },
    }
    merged["contract_export"] = {
        "generated_at": utc_now(),
        "exporter": "tools/export_experiment_contract.py",
    }
    return merged


def build_fragment(runtime_root: Path, plan_name: str, plan: dict[str, Any]) -> dict[str, Any]:
    planned_configs: list[dict[str, Any]] = []
    for config in plan["configurations"]:
        for device_count in config["scales"]:
            planned_configs.append(
                planned_config_entry(
                    plan_name,
                    config,
                    int(device_count),
                    plan["defaults"],
                )
            )
    has_tp = any(item["paradigm"] == "tp" for item in planned_configs)
    profile = load_telemetry_profile(plan["defaults"].get("telemetry_profile"))
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": runtime_root.name,
        "defaults": {
            "expected_repeat_ids": ["repeat_01"],
            "require_bandwidth_metrics": bandwidth_required(profile),
            "require_communication_metrics": communication_required(profile),
            "require_profiler_trace": communication_required(profile),
            "require_compute_communication_isolation": communication_required(profile),
            "require_fabric_inventory": fabric_inventory_required(profile),
        },
        "requirements": {
            "cluster_supports_multi_node": any(
                int(config["node_count"]) > 1 for config in plan["configurations"]
            ),
            "require_cross_node_extension": any(
                int(config["node_count"]) > 1 for config in plan["configurations"]
            ),
            "require_distributed_runtime_provenance": True,
            "require_nccl_version_for_distributed_runs": True,
            "telemetry_profile_id": telemetry_profile_id(profile),
            "telemetry_surfaces": profile.get("surfaces", {}),
            "tp_coverage": {
                "status": "included" if has_tp else "excluded",
                "justification": (
                    ""
                    if has_tp
                    else f"Plan {plan_name} contains no TP configs; public-facing promotion requires an explicit exclusion note."
                ),
            },
        },
        "planned_configs": planned_configs,
    }


def load_or_init_spec(spec_path: Path, runtime_root: Path) -> dict[str, Any]:
    if spec_path.exists():
        payload = read_json(spec_path)
        if payload.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"Unsupported planned_matrix schema version: {payload.get('schema_version')!r}")
        return payload
    return base_spec(runtime_root.name)


def copy_file(src: Path, dst: Path) -> None:
    ensure_dir(dst.parent)
    shutil.copy2(filesystem_path(src), filesystem_path(dst))


def filesystem_path(path: Path) -> str:
    resolved = str(path.resolve())
    if os.name == "nt" and not resolved.startswith("\\\\?\\"):
        return "\\\\?\\" + resolved
    return resolved


def write_compat_run_manifest(raw_dir: Path, compat_dir: Path, raw_manifest: dict[str, Any]) -> None:
    payload = dict(raw_manifest)
    payload.setdefault("compatibility_export", {})
    payload["compatibility_export"].update(
        {
            "exported_at": utc_now(),
            "source_run_dir": relpath(raw_dir),
            "validator_surface_dir": relpath(compat_dir),
        }
    )
    artifact_refs = dict(payload.get("artifact_refs", {}))
    artifact_refs.update(
        {
            "bandwidth_metrics": "bandwidth_metrics.json",
            "communication_metrics": "communication_metrics.json",
            "profiler_trace_index": "profiler_trace_index.json",
            "telemetry_capability": "telemetry_capability.json",
            "fabric_inventory": "fabric_inventory.json",
            "dcgm_metrics": "dcgm_metrics.json",
            "pp_schedule": "pp_schedule.json" if payload.get("parallelism_type") == "pipeline_parallel" else None,
        }
    )
    payload["artifact_refs"] = artifact_refs
    write_json(compat_dir / "run_manifest.json", payload)


def write_planned_run_manifest(
    compat_dir: Path,
    config: dict[str, Any],
    raw_dir: Path,
    launcher_manifest: dict[str, Any],
) -> None:
    payload = {
        "run_id": f"PLANNED-{config['config_id']}-{compat_dir.name}",
        "status": "planned",
        "parallelism_type": config["parallelism_type"],
        "config_id": config["config_id"],
        "repeat_id": compat_dir.name,
        "device_count": config["device_count"],
        "node_count": config["node_count"],
        "artifact_refs": {
            "launcher_manifest": "launcher_manifest.json",
        },
        "compatibility_export": {
            "exported_at": utc_now(),
            "source_run_dir": relpath(raw_dir),
            "planned_only": True,
        },
        "launcher_preview": {
            "command_display": launcher_manifest.get("command_display"),
            "stdout_ref": launcher_manifest.get("stdout_ref"),
            "stderr_ref": launcher_manifest.get("stderr_ref"),
        },
    }
    write_json(compat_dir / "run_manifest.json", payload)


def write_bandwidth_metrics(raw_dir: Path, compat_dir: Path) -> None:
    target = compat_dir / "bandwidth_metrics.json"
    if (raw_dir / "bandwidth_metrics.json").exists():
        copy_file(raw_dir / "bandwidth_metrics.json", target)
        return
    source_path = raw_dir / "bandwidth_capture.json"
    if not source_path.exists():
        return
    payload = read_json(source_path)
    mean_gbps = first_number(
        payload,
        [
            ("mean_gbps",),
            ("aggregate", "mean_gbps"),
            ("avg_memory_bandwidth_gbps",),
            ("bandwidth_aggregate_gbps", "mean"),
        ],
    )
    write_json(
        target,
        {
            "generated_at": utc_now(),
            "status": payload.get("status"),
            "reason": payload.get("reason"),
            "mean_gbps": mean_gbps,
            "aggregate": {"mean_gbps": mean_gbps},
            "bandwidth_aggregate_gbps": {"mean": mean_gbps},
            "tool_refs": payload.get("tool_refs"),
            "source_ref": relpath(source_path),
        },
    )


def write_communication_metrics(raw_dir: Path, compat_dir: Path) -> None:
    target = compat_dir / "communication_metrics.json"
    if (raw_dir / "communication_metrics.json").exists():
        copy_file(raw_dir / "communication_metrics.json", target)
        return
    source_path = raw_dir / "communication_profile.json"
    if not source_path.exists():
        return
    payload = read_json(source_path)
    compute_ms = first_number(payload, [("compute_cuda_ms",), ("compute_time_ms_mean",), ("aggregate", "compute_time_ms_mean")])
    communication_ms = first_number(
        payload,
        [
            ("communication_cuda_ms",),
            ("communication_time_ms_mean",),
            ("aggregate", "communication_time_ms_mean"),
        ],
    )
    overlap_fraction = first_number(
        payload,
        [
            ("overlap_fraction_mean",),
            ("aggregate", "overlap_fraction_mean"),
        ],
    )
    write_json(
        target,
        {
            "generated_at": utc_now(),
            "status": payload.get("status"),
            "compute_time_ms_mean": compute_ms,
            "communication_time_ms_mean": communication_ms,
            "overlap_fraction_mean": overlap_fraction,
            "aggregate": {
                "compute_time_ms_mean": compute_ms,
                "communication_time_ms_mean": communication_ms,
                "overlap_fraction_mean": overlap_fraction,
            },
            "communication_share": payload.get("communication_share"),
            "source_ref": relpath(source_path),
        },
    )


def write_profiler_trace_index(raw_dir: Path, compat_dir: Path) -> None:
    target = compat_dir / "profiler_trace_index.json"
    if (raw_dir / "profiler_trace_index.json").exists():
        copy_file(raw_dir / "profiler_trace_index.json", target)
        return
    trace_path = raw_dir / "profiler_trace.json"
    if not trace_path.exists():
        return
    write_json(
        target,
        {
            "generated_at": utc_now(),
            "status": "present",
            "trace_files": [
                {
                    "path": relpath(trace_path),
                    "format": "chrome_trace",
                }
            ],
            "source_ref": relpath(trace_path),
        },
    )


def write_pp_schedule(
    raw_dir: Path,
    compat_dir: Path,
    config: dict[str, Any],
    launcher_manifest: dict[str, Any] | None,
) -> None:
    if config["paradigm"] != "pp":
        return
    target = compat_dir / "pp_schedule.json"
    if (raw_dir / "pp_schedule.json").exists():
        copy_file(raw_dir / "pp_schedule.json", target)
        return

    raw_manifest = read_json(raw_dir / "run_manifest.json") if (raw_dir / "run_manifest.json").exists() else {}
    launcher_contract = (launcher_manifest or {}).get("contract_metadata", {})
    stage_count = (
        raw_manifest.get("mature_stack", {}).get("pipeline_stages")
        or launcher_contract.get("pipeline_stages")
        or 0
    )
    microbatch_count = (
        raw_manifest.get("mature_stack", {}).get("pipeline_microbatches")
        or launcher_contract.get("pipeline_microbatches")
        or 0
    )
    device_count = int(raw_manifest.get("device_count") or config["device_count"])
    runtime_backend = (
        raw_manifest.get("mature_stack", {}).get("runtime_backend")
        or launcher_contract.get("runtime_backend")
    )
    launcher_kind = (
        raw_manifest.get("framework_stack", {}).get("launcher_name")
        or launcher_contract.get("launcher_kind")
    )
    write_json(
        target,
        {
            "generated_at": utc_now(),
            "status": raw_manifest.get("status", "planned"),
            "paradigm": "pp",
            "runtime_backend": runtime_backend,
            "launcher_kind": launcher_kind,
            "stage_count": stage_count,
            "microbatch_count": microbatch_count,
            "device_count": device_count,
            "node_count": int(raw_manifest.get("node_count") or config["node_count"]),
            "scale_label": raw_manifest.get("scale_label", scale_label(int(config["device_count"]))),
            "planned_stage_layout": build_stage_layout(device_count, int(stage_count)),
            "source_refs": {
                "raw_run_dir": relpath(raw_dir),
                "launcher_manifest": relpath(raw_dir / "launcher_manifest.json") if (raw_dir / "launcher_manifest.json").exists() else None,
                "run_manifest": relpath(raw_dir / "run_manifest.json") if (raw_dir / "run_manifest.json").exists() else None,
            },
        },
    )


def sync_repeat_surface(runtime_root: Path, config: dict[str, Any], repeat_name: str) -> None:
    trial_index = int(repeat_name.split("_")[-1])
    raw_dir = (
        runtime_root
        / "raw_runs"
        / config["config_id"]
        / trial_id(trial_index)
    )
    compat_dir = runtime_root / "runs" / config["config_id"] / "repeats" / repeat_name
    ensure_dir(compat_dir)

    launcher_manifest = None
    if (raw_dir / "launcher_manifest.json").exists():
        launcher_manifest = read_json(raw_dir / "launcher_manifest.json")
        copy_file(raw_dir / "launcher_manifest.json", compat_dir / "launcher_manifest.json")
    if (raw_dir / "resolved_deepspeed_config.json").exists():
        copy_file(raw_dir / "resolved_deepspeed_config.json", compat_dir / "resolved_deepspeed_config.json")

    raw_manifest_path = raw_dir / "run_manifest.json"
    if raw_manifest_path.exists():
        write_compat_run_manifest(raw_dir, compat_dir, read_json(raw_manifest_path))
    elif launcher_manifest is not None:
        write_planned_run_manifest(compat_dir, config, raw_dir, launcher_manifest)

    for filename in (
        "environment_fingerprint.json",
        "build_check.json",
        "portability_check.json",
        "summary_metrics.json",
        "step_metrics.csv",
        "device_metrics.csv",
        "failure_report.json",
        "software_provenance.json",
        "fabric_inventory.json",
        "telemetry_capability.json",
        "dcgm_metrics.json",
    ):
        source = raw_dir / filename
        if source.exists():
            copy_file(source, compat_dir / filename)

    write_bandwidth_metrics(raw_dir, compat_dir)
    write_communication_metrics(raw_dir, compat_dir)
    write_profiler_trace_index(raw_dir, compat_dir)
    write_pp_schedule(raw_dir, compat_dir, config, launcher_manifest)


def refresh_contract_surface(runtime_root: Path, spec_payload: dict[str, Any]) -> None:
    write_json(runtime_root / "planned_matrix.json", spec_payload)
    for config in spec_payload["planned_configs"]:
        repeats_root = runtime_root / "runs" / config["config_id"] / "repeats"
        ensure_dir(repeats_root)
        for repeat_name in config["expected_repeat_ids"]:
            sync_repeat_surface(runtime_root, config, repeat_name)


def export_contract_surface(runtime_root: Path, plan_name: str | None, plan_file: Path) -> dict[str, Any]:
    spec_path = runtime_root / "planned_matrix.json"
    spec_payload = load_or_init_spec(spec_path, runtime_root)
    if plan_name:
        fragment = build_fragment(runtime_root, plan_name, load_plan(plan_file, plan_name))
        spec_payload = merge_spec_payload(spec_payload, fragment)
    refresh_contract_surface(runtime_root, spec_payload)
    return spec_payload


def main() -> int:
    args = parse_args()
    runtime_root = Path(args.runtime_root)
    if not runtime_root.is_absolute():
        runtime_root = ROOT / runtime_root
    plan_file = Path(args.plan_file)
    if not plan_file.is_absolute():
        plan_file = ROOT / plan_file
    export_contract_surface(runtime_root, args.plan, plan_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
