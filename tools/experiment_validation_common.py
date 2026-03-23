"""Shared helpers for experiment validation observed experiment artifact validation."""

from __future__ import annotations

import csv
import json
import math
import os
import statistics
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "experiment_artifact_contract_v2"
VALIDATION_REPORT_VERSION = "experiment_validation_report_v2"
SUMMARY_REPORT_VERSION = "experiment_postrun_summary_v2"

RUN_MANIFEST_FILE = "run_manifest.json"
LAUNCHER_MANIFEST_FILE = "launcher_manifest.json"
ENVIRONMENT_FINGERPRINT_FILE = "environment_fingerprint.json"
SOFTWARE_PROVENANCE_FILE = "software_provenance.json"
BUILD_CHECK_FILE = "build_check.json"
PORTABILITY_CHECK_FILE = "portability_check.json"
SUMMARY_METRICS_FILE = "summary_metrics.json"
STEP_METRICS_FILE = "step_metrics.csv"
DEVICE_METRICS_FILE = "device_metrics.csv"
FAILURE_REPORT_FILE = "failure_report.json"
BANDWIDTH_FILE = "bandwidth_metrics.json"
COMMUNICATION_FILE = "communication_metrics.json"
PROFILER_INDEX_FILE = "profiler_trace_index.json"
PP_SCHEDULE_FILE = "pp_schedule.json"
RESOLVED_DEEPSPEED_CONFIG_FILE = "resolved_deepspeed_config.json"
FABRIC_INVENTORY_FILE = "fabric_inventory.json"
TELEMETRY_CAPABILITY_FILE = "telemetry_capability.json"
DCGM_METRICS_FILE = "dcgm_metrics.json"

CORE_SUCCESS_FILES = (
    RUN_MANIFEST_FILE,
    LAUNCHER_MANIFEST_FILE,
    ENVIRONMENT_FINGERPRINT_FILE,
    SOFTWARE_PROVENANCE_FILE,
    BUILD_CHECK_FILE,
    PORTABILITY_CHECK_FILE,
    SUMMARY_METRICS_FILE,
    STEP_METRICS_FILE,
    DEVICE_METRICS_FILE,
    TELEMETRY_CAPABILITY_FILE,
)

CORE_FAILURE_FILES = (
    RUN_MANIFEST_FILE,
    LAUNCHER_MANIFEST_FILE,
    ENVIRONMENT_FINGERPRINT_FILE,
    SOFTWARE_PROVENANCE_FILE,
    BUILD_CHECK_FILE,
    PORTABILITY_CHECK_FILE,
    FAILURE_REPORT_FILE,
    TELEMETRY_CAPABILITY_FILE,
)

PARADIGM_TO_PARALLELISM_TYPE = {
    "ddp": "data_parallel",
    "tp": "tensor_parallel",
    "pp": "pipeline_parallel",
}


def utc_now() -> str:
    return datetime.now(tz=timezone.utc).replace(microsecond=0).isoformat()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def ensure_workspace_relative(path_str: str, workspace_root: Path) -> Path:
    path = Path(os.path.abspath(workspace_root / Path(path_str)))
    try:
        path.relative_to(workspace_root)
    except ValueError as exc:
        raise ValueError(f"Path escapes workspace: {path_str}") from exc
    return path


def relpath(path: Path, workspace_root: Path) -> str:
    normalized = Path(os.path.abspath(path))
    text = str(normalized)
    if text.startswith("\\\\?\\"):
        normalized = Path(text[4:])
    return normalized.relative_to(workspace_root).as_posix()


def optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def first_numeric(payload: Any, candidates: list[tuple[str, ...]]) -> float | None:
    for candidate in candidates:
        current = payload
        for key in candidate:
            if not isinstance(current, dict) or key not in current:
                current = None
                break
            current = current[key]
        value = optional_float(current)
        if value is not None:
            return value
    return None


def mean_std_ci95(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
            "ci95_half_width": None,
        }
    mean_value = statistics.mean(values)
    if len(values) == 1:
        std_value = 0.0
        ci95 = 0.0
    else:
        std_value = statistics.stdev(values)
        ci95 = 1.96 * std_value / math.sqrt(len(values))
    return {
        "count": len(values),
        "mean": mean_value,
        "std": std_value,
        "min": min(values),
        "max": max(values),
        "ci95_half_width": ci95,
    }


@dataclass(frozen=True)
class ConfigSpec:
    config_id: str
    paradigm: str
    parallelism_type: str | None
    runtime_backend: str | None
    implementation_id: str | None
    scope: str
    device_count: int
    node_count: int
    expected_repeat_ids: tuple[str, ...]
    allow_failure: bool
    micro_batch_size: int | None
    precision_mode: str | None
    warmup_steps: int | None
    measured_steps: int | None
    activation_checkpointing: str | None
    baseline_reference_config_id: str | None
    baseline_reference_policy: str | None
    provenance_note: str | None
    telemetry_profile_id: str | None
    require_bandwidth_metrics: bool
    require_communication_metrics: bool
    require_profiler_trace: bool
    require_compute_communication_isolation: bool
    require_fabric_inventory: bool
    require_pp_schedule: bool
    bandwidth_scope: str | None = None
    fabric_counter_policy: str | None = None
    pipeline_stages: int | None = None
    pipeline_microbatches: int | None = None
    tensor_parallel_degree: int | None = None
    notes: str = ""

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, Any],
        default_repeat_ids: tuple[str, ...],
        default_require_bandwidth: bool,
        default_require_communication: bool,
        default_require_profiler: bool,
        default_require_isolation: bool,
    ) -> "ConfigSpec":
        repeat_ids = tuple(payload.get("expected_repeat_ids") or default_repeat_ids)
        if not repeat_ids:
            raise ValueError(f"Config {payload.get('config_id')} has no expected repeat ids")
        return cls(
            config_id=payload["config_id"],
            paradigm=payload["paradigm"],
            parallelism_type=optional_str(payload.get("parallelism_type")),
            runtime_backend=optional_str(payload.get("runtime_backend")),
            implementation_id=optional_str(payload.get("implementation_id")),
            scope=payload["scope"],
            device_count=int(payload["device_count"]),
            node_count=int(payload["node_count"]),
            expected_repeat_ids=repeat_ids,
            allow_failure=bool(payload.get("allow_failure", False)),
            micro_batch_size=optional_int(payload.get("micro_batch_size")),
            precision_mode=optional_str(payload.get("precision_mode")),
            warmup_steps=optional_int(payload.get("warmup_steps")),
            measured_steps=optional_int(payload.get("measured_steps")),
            activation_checkpointing=optional_str(payload.get("activation_checkpointing")),
            baseline_reference_config_id=optional_str(payload.get("baseline_reference_config_id")),
            baseline_reference_policy=optional_str(payload.get("baseline_reference_policy")),
            provenance_note=optional_str(payload.get("provenance_note")),
            telemetry_profile_id=optional_str(payload.get("telemetry_profile_id")),
            require_bandwidth_metrics=bool(
                payload.get("require_bandwidth_metrics", default_require_bandwidth)
            ),
            require_communication_metrics=bool(
                payload.get("require_communication_metrics", default_require_communication)
            ),
            require_profiler_trace=bool(
                payload.get("require_profiler_trace", default_require_profiler)
            ),
            require_compute_communication_isolation=bool(
                payload.get(
                    "require_compute_communication_isolation",
                    default_require_isolation,
                )
            ),
            require_fabric_inventory=bool(payload.get("require_fabric_inventory", True)),
            require_pp_schedule=bool(
                payload.get("require_pp_schedule", payload.get("paradigm") == "pp")
            ),
            bandwidth_scope=optional_str(payload.get("bandwidth_scope")),
            fabric_counter_policy=optional_str(payload.get("fabric_counter_policy")),
            pipeline_stages=optional_int(payload.get("pipeline_stages")),
            pipeline_microbatches=optional_int(payload.get("pipeline_microbatches")),
            tensor_parallel_degree=optional_int(payload.get("tensor_parallel_degree")),
            notes=str(payload.get("notes", "")),
        )


@dataclass(frozen=True)
class WaveSpec:
    run_id: str
    default_repeat_ids: tuple[str, ...]
    require_cross_node_extension: bool
    cluster_supports_multi_node: bool
    require_distributed_runtime_provenance: bool
    require_nccl_version_for_distributed_runs: bool
    tp_coverage_status: str
    tp_exclusion_justification: str | None
    planned_configs: tuple[ConfigSpec, ...]

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "WaveSpec":
        if payload.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported spec schema version: {payload.get('schema_version')!r}"
            )
        defaults = payload.get("defaults", {})
        requirements = payload.get("requirements", {})
        tp_coverage = requirements.get("tp_coverage", {})
        default_repeat_ids = tuple(
            defaults.get("expected_repeat_ids", ["repeat_01", "repeat_02", "repeat_03"])
        )
        if not default_repeat_ids:
            raise ValueError("Spec defaults must declare expected_repeat_ids")
        require_bandwidth = bool(defaults.get("require_bandwidth_metrics", True))
        require_communication = bool(defaults.get("require_communication_metrics", True))
        require_profiler = bool(defaults.get("require_profiler_trace", True))
        require_isolation = bool(
            defaults.get("require_compute_communication_isolation", True)
        )
        configs = tuple(
            ConfigSpec.from_dict(
                item,
                default_repeat_ids=default_repeat_ids,
                default_require_bandwidth=require_bandwidth,
                default_require_communication=require_communication,
                default_require_profiler=require_profiler,
                default_require_isolation=require_isolation,
            )
            for item in payload.get("planned_configs", [])
        )
        if not configs:
            raise ValueError("Spec must contain at least one planned config")
        return cls(
            run_id=str(payload["run_id"]),
            default_repeat_ids=default_repeat_ids,
            require_cross_node_extension=bool(
                requirements.get("require_cross_node_extension", False)
            ),
            cluster_supports_multi_node=bool(
                requirements.get("cluster_supports_multi_node", False)
            ),
            require_distributed_runtime_provenance=bool(
                requirements.get("require_distributed_runtime_provenance", True)
            ),
            require_nccl_version_for_distributed_runs=bool(
                requirements.get("require_nccl_version_for_distributed_runs", True)
            ),
            tp_coverage_status=str(tp_coverage.get("status", "included")),
            tp_exclusion_justification=optional_str(tp_coverage.get("justification")),
            planned_configs=configs,
        )


def default_spec_template() -> dict[str, Any]:
    repeat_ids = ["repeat_01", "repeat_02", "repeat_03"]
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": "observed_batch_v1",
        "template_note": (
            "Edit the planned_configs list to match the actual observed runtime/observed runtime matrix. "
            "This v2 contract is intentionally release-strict: every promoted config must "
            "declare baseline provenance, PP/TP interpretation metadata, and runtime-provenance "
            "expectations before the live run starts."
        ),
        "defaults": {
            "expected_repeat_ids": repeat_ids,
            "require_bandwidth_metrics": True,
            "require_communication_metrics": True,
            "require_profiler_trace": True,
            "require_compute_communication_isolation": True,
            "require_fabric_inventory": True,
        },
        "requirements": {
            "cluster_supports_multi_node": True,
            "require_cross_node_extension": True,
            "require_distributed_runtime_provenance": True,
            "require_nccl_version_for_distributed_runs": True,
            "tp_coverage": {
                "status": "included",
                "justification": "",
            },
        },
        "planned_configs": [
            {
                "config_id": "ddp_single_node_scale_1",
                "paradigm": "ddp",
                "parallelism_type": "data_parallel",
                "runtime_backend": "deepspeed",
                "implementation_id": "observed_deepspeed_ddp_v1",
                "scope": "single_node",
                "device_count": 1,
                "node_count": 1,
                "expected_repeat_ids": repeat_ids,
                "allow_failure": False,
                "micro_batch_size": 8,
                "precision_mode": "bf16",
                "warmup_steps": 3,
                "measured_steps": 10,
                "activation_checkpointing": "disabled",
                "baseline_reference_config_id": None,
                "provenance_note": "Frozen mature-stack single-node DDP reference.",
                "telemetry_profile_id": "replace_with_live_profile",
                "notes": "Public-facing DDP baseline point.",
            },
            {
                "config_id": "tp_single_node_scale_2",
                "paradigm": "tp",
                "parallelism_type": "tensor_parallel",
                "runtime_backend": "torch_tp",
                "implementation_id": "observed_torch_tp_v1",
                "scope": "single_node",
                "device_count": 2,
                "node_count": 1,
                "expected_repeat_ids": repeat_ids,
                "allow_failure": False,
                "micro_batch_size": 8,
                "precision_mode": "bf16",
                "warmup_steps": 3,
                "measured_steps": 10,
                "activation_checkpointing": "disabled",
                "baseline_reference_config_id": "tp_single_node_scale_1",
                "tensor_parallel_degree": 2,
                "provenance_note": "Promoted TP point with same-workload scale-1 TP control.",
                "telemetry_profile_id": "replace_with_live_profile",
                "notes": "Representative TP point; do not leave tensor-parallel provenance implicit.",
            },
            {
                "config_id": "pp_single_node_scale_2",
                "paradigm": "pp",
                "parallelism_type": "pipeline_parallel",
                "runtime_backend": "deepspeed",
                "implementation_id": "observed_deepspeed_pp_v1",
                "scope": "single_node",
                "device_count": 2,
                "node_count": 1,
                "expected_repeat_ids": repeat_ids,
                "allow_failure": True,
                "micro_batch_size": 8,
                "precision_mode": "bf16",
                "warmup_steps": 3,
                "measured_steps": 10,
                "activation_checkpointing": "disabled",
                "baseline_reference_config_id": None,
                "pipeline_stages": 2,
                "pipeline_microbatches": 4,
                "require_pp_schedule": True,
                "provenance_note": (
                    "Must be replaced with an explicit release-defensible baseline reference before launch."
                ),
                "telemetry_profile_id": "replace_with_live_profile",
                "notes": "PP can fail at runtime, but schedule and provenance artifacts are still mandatory.",
            },
        ],
    }


def load_batch_spec(path: Path) -> WaveSpec:
    return WaveSpec.from_dict(load_json(path))


def find_config_dir(run_root: Path, config_id: str) -> Path | None:
    for candidate in (
        run_root / "runs" / config_id,
        run_root / "configs" / config_id,
        run_root / config_id,
    ):
        if candidate.exists():
            return candidate
    return None


def list_repeat_dirs(config_dir: Path) -> dict[str, Path]:
    repeat_parent = config_dir / "repeats"
    if repeat_parent.is_dir():
        return {
            child.name: child
            for child in sorted(repeat_parent.iterdir())
            if child.is_dir()
        }

    direct_repeat_dirs = {
        child.name: child
        for child in sorted(config_dir.iterdir())
        if child.is_dir() and child.name.startswith("repeat_")
    }
    if direct_repeat_dirs:
        return direct_repeat_dirs

    direct_files = {path.name for path in config_dir.iterdir() if path.is_file()}
    direct_sentinels = {
        RUN_MANIFEST_FILE,
        SUMMARY_METRICS_FILE,
        FAILURE_REPORT_FILE,
    }
    if direct_files & direct_sentinels:
        return {"repeat_01": config_dir}
    return {}


def detect_repeat_state(repeat_dir: Path) -> str:
    has_summary = (repeat_dir / SUMMARY_METRICS_FILE).exists()
    has_failure = (repeat_dir / FAILURE_REPORT_FILE).exists()
    has_manifest = (repeat_dir / RUN_MANIFEST_FILE).exists()
    has_build = (repeat_dir / BUILD_CHECK_FILE).exists()
    if has_summary and not has_failure:
        return "success"
    if has_failure and not has_summary:
        return "failure"
    if has_summary and has_failure:
        return "conflicted"
    if has_manifest:
        try:
            manifest = load_json(repeat_dir / RUN_MANIFEST_FILE)
        except Exception:
            manifest = {}
        if str(manifest.get("status", "")).lower() == "planned":
            return "planned"
    if has_manifest or has_build:
        return "partial"
    return "missing"


def expected_files_for_state(config: ConfigSpec, state: str) -> tuple[str, ...]:
    if state == "planned":
        files = [RUN_MANIFEST_FILE, LAUNCHER_MANIFEST_FILE]
        if config.require_pp_schedule:
            files.append(PP_SCHEDULE_FILE)
        if config.runtime_backend == "deepspeed":
            files.append(RESOLVED_DEEPSPEED_CONFIG_FILE)
        return tuple(files)
    files = list(CORE_SUCCESS_FILES if state == "success" else CORE_FAILURE_FILES)
    if config.require_fabric_inventory:
        files.append(FABRIC_INVENTORY_FILE)
    if config.require_bandwidth_metrics and state == "success":
        files.append(BANDWIDTH_FILE)
    if config.require_communication_metrics and state == "success":
        files.append(COMMUNICATION_FILE)
    if config.require_profiler_trace and state == "success":
        files.append(PROFILER_INDEX_FILE)
    if config.require_pp_schedule:
        files.append(PP_SCHEDULE_FILE)
    if config.runtime_backend == "deepspeed":
        files.append(RESOLVED_DEEPSPEED_CONFIG_FILE)
    return tuple(files)


def metric_from_summary(summary: dict[str, Any], key: str) -> float | None:
    mapping = {
        "runtime_ms": [("runtime_aggregate_ms", "mean")],
        "throughput_tokens_per_s": [("throughput_aggregate_tokens_per_s", "mean")],
        "power_watts": [("power_aggregate_watts", "mean")],
        "peak_memory_bytes": [("memory_aggregate", "peak_gpu_memory_bytes")],
        "bandwidth_gbps": [
            ("bandwidth_aggregate_gbps", "mean"),
            ("memory_bandwidth_gbps", "mean"),
            ("memory_bandwidth_aggregate_gbps", "mean"),
        ],
    }
    return first_numeric(summary, mapping[key])


def metric_from_sidecar(path: Path, key: str) -> float | None:
    if not path.exists():
        return None
    payload = load_json(path)
    mapping = {
        "bandwidth_gbps": [
            ("mean_gbps",),
            ("aggregate", "mean_gbps"),
            ("bandwidth_aggregate_gbps", "mean"),
        ],
        "compute_time_ms": [
            ("compute_time_ms_mean",),
            ("aggregate", "compute_time_ms_mean"),
            ("compute", "mean_ms"),
        ],
        "communication_time_ms": [
            ("communication_time_ms_mean",),
            ("aggregate", "communication_time_ms_mean"),
            ("communication", "mean_ms"),
        ],
        "overlap_fraction": [
            ("overlap_fraction_mean",),
            ("overlap_pct_mean",),
            ("aggregate", "overlap_fraction_mean"),
        ],
    }
    return first_numeric(payload, mapping[key])
