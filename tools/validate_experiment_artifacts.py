"""Validate observed observed-batch artifacts against the release-hardened planned matrix."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from experiment_validation_common import (
    BANDWIDTH_FILE,
    BUILD_CHECK_FILE,
    COMMUNICATION_FILE,
    FABRIC_INVENTORY_FILE,
    ENVIRONMENT_FINGERPRINT_FILE,
    FAILURE_REPORT_FILE,
    LAUNCHER_MANIFEST_FILE,
    PARADIGM_TO_PARALLELISM_TYPE,
    PP_SCHEDULE_FILE,
    PROFILER_INDEX_FILE,
    RESOLVED_DEEPSPEED_CONFIG_FILE,
    RUN_MANIFEST_FILE,
    SOFTWARE_PROVENANCE_FILE,
    SUMMARY_METRICS_FILE,
    TELEMETRY_CAPABILITY_FILE,
    VALIDATION_REPORT_VERSION,
    ConfigSpec,
    WaveSpec,
    default_spec_template,
    detect_repeat_state,
    ensure_workspace_relative,
    expected_files_for_state,
    find_config_dir,
    list_repeat_dirs,
    load_json,
    load_batch_spec,
    metric_from_sidecar,
    metric_from_summary,
    relpath,
    utc_now,
    write_csv,
    write_json,
)


PLACEHOLDER_FRAGMENTS = ("tbd", "replace", "todo", "fill_me", "must be replaced")
SUCCESS_STATUSES = {"success", "completed", "ok"}
FAILURE_STATUSES = {"run_failed", "failed", "error"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-root", default=".")
    parser.add_argument("--run-root", help="Future experiment-output directory to validate.")
    parser.add_argument("--spec", help="Artifact contract JSON. Defaults to <run-root>/planned_matrix.json.")
    parser.add_argument(
        "--output-dir",
        help="Directory for validation outputs. Defaults to <run-root>/postrun_validation.",
    )
    parser.add_argument(
        "--write-spec-template",
        help="Write a ready-to-edit spec template JSON to this path and exit.",
    )
    return parser.parse_args()


def discover_spec_path(workspace_root: Path, run_root: Path, explicit_spec: str | None) -> Path:
    if explicit_spec:
        return ensure_workspace_relative(explicit_spec, workspace_root)
    for candidate in (
        run_root / "planned_matrix.json",
        run_root / "validation_spec.json",
        run_root / "manifest" / "planned_matrix.json",
    ):
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(
        "No artifact spec found. Provide --spec or create <run-root>/planned_matrix.json."
    )


def build_issue(
    *,
    severity: str,
    code: str,
    message: str,
    config_id: str,
    repeat_id: str | None = None,
    path: str | None = None,
) -> dict[str, Any]:
    return {
        "severity": severity,
        "code": code,
        "config_id": config_id,
        "repeat_id": repeat_id,
        "path": path,
        "message": message,
    }


def placeholder_text(value: str | None) -> bool:
    if not value:
        return False
    lowered = value.lower()
    return any(fragment in lowered for fragment in PLACEHOLDER_FRAGMENTS)


def distributed_config(config: ConfigSpec) -> bool:
    return config.device_count > 1 or config.node_count > 1


def add_mismatch_issue(
    issues: list[dict[str, Any]],
    *,
    actual: Any,
    expected: Any,
    code: str,
    message_prefix: str,
    config: ConfigSpec,
    repeat_id: str,
    path: str,
) -> None:
    if expected is not None and actual != expected:
        issues.append(
            build_issue(
                severity="error",
                code=code,
                message=f"{message_prefix}: expected {expected!r}, found {actual!r}.",
                config_id=config.config_id,
                repeat_id=repeat_id,
                path=path,
            )
        )


def validate_batch_level_contract(spec: WaveSpec) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    tp_configs = [config for config in spec.planned_configs if config.paradigm == "tp"]
    if spec.tp_coverage_status not in {"included", "excluded"}:
        issues.append(
            build_issue(
                severity="error",
                code="invalid_tp_coverage_status",
                message="requirements.tp_coverage.status must be 'included' or 'excluded'.",
                config_id="__batch__",
            )
        )
    elif spec.tp_coverage_status == "included" and not tp_configs:
        issues.append(
            build_issue(
                severity="error",
                code="missing_tp_matrix_coverage",
                message="TP is marked included, but no tp_* configs are present in planned_matrix.json.",
                config_id="__batch__",
            )
        )
    elif spec.tp_coverage_status == "excluded":
        if tp_configs:
            issues.append(
                build_issue(
                    severity="error",
                    code="tp_exclusion_conflicts_with_matrix",
                    message="TP is marked excluded, but tp_* configs are still present in planned_matrix.json.",
                    config_id="__batch__",
                )
            )
        if not spec.tp_exclusion_justification:
            issues.append(
                build_issue(
                    severity="error",
                    code="missing_tp_exclusion_justification",
                    message="TP is excluded, but no explicit exclusion justification is archived.",
                    config_id="__batch__",
                )
            )
    return issues


def validate_config_spec(config: ConfigSpec, config_ids: set[str]) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    external_baseline_ok = (
        config.baseline_reference_policy == "allow_external_for_smoke_gate"
    )
    expected_parallelism = PARADIGM_TO_PARALLELISM_TYPE.get(config.paradigm)
    if config.parallelism_type != expected_parallelism:
        issues.append(
            build_issue(
                severity="error",
                code="invalid_parallelism_type",
                message=f"planned config must declare parallelism_type={expected_parallelism!r}.",
                config_id=config.config_id,
            )
        )
    for field_name, value in (
        ("runtime_backend", config.runtime_backend),
        ("implementation_id", config.implementation_id),
        ("micro_batch_size", config.micro_batch_size),
        ("precision_mode", config.precision_mode),
        ("warmup_steps", config.warmup_steps),
        ("measured_steps", config.measured_steps),
        ("activation_checkpointing", config.activation_checkpointing),
        ("provenance_note", config.provenance_note),
        ("telemetry_profile_id", config.telemetry_profile_id),
    ):
        if value in (None, ""):
            issues.append(
                build_issue(
                    severity="error",
                    code=f"missing_config_{field_name}",
                    message=f"planned config is missing required field {field_name!r}.",
                    config_id=config.config_id,
                )
            )
    if placeholder_text(config.provenance_note) or placeholder_text(config.notes):
        issues.append(
            build_issue(
                severity="error",
                code="placeholder_config_provenance",
                message="Config provenance still contains placeholder language.",
                config_id=config.config_id,
            )
        )
    if config.device_count > 1 and not config.baseline_reference_config_id:
        issues.append(
            build_issue(
                severity="error",
                code="missing_baseline_reference",
                message="Scaled configs must declare baseline_reference_config_id.",
                config_id=config.config_id,
            )
        )
    if config.baseline_reference_config_id:
        if config.baseline_reference_config_id == config.config_id:
            issues.append(
                build_issue(
                    severity="error",
                    code="self_referential_baseline_reference",
                    message="baseline_reference_config_id cannot point to the same config.",
                    config_id=config.config_id,
                )
            )
        elif config.baseline_reference_config_id not in config_ids:
            if external_baseline_ok:
                issues.append(
                    build_issue(
                        severity="warning",
                        code="external_baseline_reference_allowed",
                        message=(
                            "baseline_reference_config_id points outside the bounded smoke matrix, "
                            "which is permitted by baseline_reference_policy."
                        ),
                        config_id=config.config_id,
                    )
                )
            else:
                issues.append(
                    build_issue(
                        severity="error",
                        code="unknown_baseline_reference",
                        message="baseline_reference_config_id is not present in the planned matrix.",
                        config_id=config.config_id,
                    )
                )
    if config.paradigm == "pp":
        if not config.pipeline_stages:
            issues.append(
                build_issue(
                    severity="error",
                    code="missing_pipeline_stage_metadata",
                    message="PP configs must declare pipeline_stages.",
                    config_id=config.config_id,
                )
            )
        if not config.pipeline_microbatches:
            issues.append(
                build_issue(
                    severity="error",
                    code="missing_pipeline_microbatch_metadata",
                    message="PP configs must declare pipeline_microbatches.",
                    config_id=config.config_id,
                )
            )
    if config.paradigm == "tp" and not config.tensor_parallel_degree:
        issues.append(
            build_issue(
                severity="error",
                code="missing_tensor_parallel_degree",
                message="TP configs must declare tensor_parallel_degree.",
                config_id=config.config_id,
            )
        )
    if config.require_fabric_inventory and not config.bandwidth_scope:
        issues.append(
            build_issue(
                severity="error",
                code="missing_bandwidth_scope_metadata",
                message="Configs with strict bandwidth telemetry must declare bandwidth_scope.",
                config_id=config.config_id,
            )
        )
    if config.node_count > 1 and config.fabric_counter_policy not in {"bounded_if_permission_blocked", "not_applicable"}:
        issues.append(
            build_issue(
                severity="error",
                code="missing_fabric_counter_policy",
                message="Multi-node configs must declare fabric_counter_policy.",
                config_id=config.config_id,
            )
        )
    return issues


def validate_manifest_alignment(
    *,
    config: ConfigSpec,
    repeat_id: str,
    repeat_dir: Path,
    workspace_root: Path,
    manifest: dict[str, Any],
    launcher_manifest: dict[str, Any],
    build_check: dict[str, Any],
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    manifest_path = relpath(repeat_dir / RUN_MANIFEST_FILE, workspace_root)
    launcher_path = relpath(repeat_dir / LAUNCHER_MANIFEST_FILE, workspace_root)
    build_path = relpath(repeat_dir / BUILD_CHECK_FILE, workspace_root)
    mature_stack = manifest.get("mature_stack", {})
    quality_guardrail = manifest.get("quality_guardrail", {})
    framework_stack = manifest.get("framework_stack", {})
    launcher_contract = launcher_manifest.get("contract_metadata", {})

    for code, actual, expected, prefix in (
        ("manifest_config_id_mismatch", manifest.get("config_id"), config.config_id, "run_manifest config_id mismatch"),
        ("manifest_repeat_id_mismatch", manifest.get("repeat_id"), repeat_id, "run_manifest repeat_id mismatch"),
        ("manifest_parallelism_type_mismatch", manifest.get("parallelism_type"), config.parallelism_type, "run_manifest parallelism_type mismatch"),
        ("manifest_implementation_id_mismatch", manifest.get("implementation_id"), config.implementation_id, "run_manifest implementation_id mismatch"),
        ("manifest_device_count_mismatch", manifest.get("device_count"), config.device_count, "run_manifest device_count mismatch"),
        ("manifest_node_count_mismatch", manifest.get("node_count"), config.node_count, "run_manifest node_count mismatch"),
        ("manifest_runtime_backend_mismatch", mature_stack.get("runtime_backend"), config.runtime_backend, "run_manifest mature_stack.runtime_backend mismatch"),
        ("manifest_precision_mode_mismatch", quality_guardrail.get("precision_mode"), config.precision_mode, "run_manifest quality_guardrail.precision_mode mismatch"),
        ("manifest_warmup_steps_mismatch", quality_guardrail.get("warmup_steps"), config.warmup_steps, "run_manifest quality_guardrail.warmup_steps mismatch"),
        ("manifest_measured_steps_mismatch", quality_guardrail.get("measured_steps"), config.measured_steps, "run_manifest quality_guardrail.measured_steps mismatch"),
        ("manifest_activation_checkpointing_mismatch", quality_guardrail.get("checkpointing_mode"), config.activation_checkpointing, "run_manifest quality_guardrail.checkpointing_mode mismatch"),
        ("manifest_launcher_mode_mismatch", framework_stack.get("launcher_mode"), config.runtime_backend, "run_manifest framework_stack.launcher_mode mismatch"),
    ):
        add_mismatch_issue(
            issues,
            actual=actual,
            expected=expected,
            code=code,
            message_prefix=prefix,
            config=config,
            repeat_id=repeat_id,
            path=manifest_path,
        )

    for code, actual, expected, prefix in (
        ("launcher_config_id_mismatch", launcher_contract.get("config_id"), config.config_id, "launcher_manifest contract_metadata.config_id mismatch"),
        ("launcher_repeat_id_mismatch", launcher_contract.get("repeat_id"), repeat_id, "launcher_manifest contract_metadata.repeat_id mismatch"),
        ("launcher_parallelism_type_mismatch", launcher_contract.get("parallelism_type"), config.parallelism_type, "launcher_manifest contract_metadata.parallelism_type mismatch"),
        ("launcher_runtime_backend_mismatch", launcher_contract.get("runtime_backend"), config.runtime_backend, "launcher_manifest contract_metadata.runtime_backend mismatch"),
        ("launcher_implementation_id_mismatch", launcher_contract.get("implementation_id"), config.implementation_id, "launcher_manifest contract_metadata.implementation_id mismatch"),
        ("launcher_micro_batch_mismatch", launcher_contract.get("micro_batch_size"), config.micro_batch_size, "launcher_manifest contract_metadata.micro_batch_size mismatch"),
        ("launcher_precision_mode_mismatch", launcher_contract.get("precision_mode"), config.precision_mode, "launcher_manifest contract_metadata.precision_mode mismatch"),
        ("launcher_warmup_steps_mismatch", launcher_contract.get("warmup_steps"), config.warmup_steps, "launcher_manifest contract_metadata.warmup_steps mismatch"),
        ("launcher_measured_steps_mismatch", launcher_contract.get("measured_steps"), config.measured_steps, "launcher_manifest contract_metadata.measured_steps mismatch"),
        ("launcher_activation_checkpointing_mismatch", launcher_contract.get("activation_checkpointing"), config.activation_checkpointing, "launcher_manifest contract_metadata.activation_checkpointing mismatch"),
    ):
        add_mismatch_issue(
            issues,
            actual=actual,
            expected=expected,
            code=code,
            message_prefix=prefix,
            config=config,
            repeat_id=repeat_id,
            path=launcher_path,
        )

    runtime_versions = build_check.get("extra", {}).get("runtime_versions", {})
    if config.runtime_backend == "deepspeed":
        resolved_path = repeat_dir / RESOLVED_DEEPSPEED_CONFIG_FILE
        if not resolved_path.exists():
            issues.append(
                build_issue(
                    severity="error",
                    code="missing_resolved_deepspeed_config",
                    message="DeepSpeed configs must archive resolved_deepspeed_config.json.",
                    config_id=config.config_id,
                    repeat_id=repeat_id,
                    path=relpath(repeat_dir, workspace_root),
                )
            )
        else:
            resolved = load_json(resolved_path)
            add_mismatch_issue(
                issues,
                actual=resolved.get("train_micro_batch_size_per_gpu"),
                expected=config.micro_batch_size,
                code="resolved_deepspeed_micro_batch_mismatch",
                message_prefix="resolved_deepspeed_config train_micro_batch_size_per_gpu mismatch",
                config=config,
                repeat_id=repeat_id,
                path=relpath(resolved_path, workspace_root),
            )
            if config.precision_mode == "bf16" and not resolved.get("bf16", {}).get("enabled"):
                issues.append(
                    build_issue(
                        severity="error",
                        code="resolved_deepspeed_precision_mismatch",
                        message="Resolved DeepSpeed config does not preserve bf16 enablement.",
                        config_id=config.config_id,
                        repeat_id=repeat_id,
                        path=relpath(resolved_path, workspace_root),
                    )
                )
        if runtime_versions.get("available") is False or not runtime_versions.get("version"):
            issues.append(
                build_issue(
                    severity="error",
                    code="missing_deepspeed_version_provenance",
                    message="build_check.json must archive a concrete DeepSpeed version.",
                    config_id=config.config_id,
                    repeat_id=repeat_id,
                    path=build_path,
                )
            )
    return issues


def validate_distributed_runtime_provenance(
    *,
    spec: WaveSpec,
    config: ConfigSpec,
    repeat_id: str,
    repeat_dir: Path,
    workspace_root: Path,
    environment_fingerprint: dict[str, Any],
    software_provenance: dict[str, Any],
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    if not spec.require_distributed_runtime_provenance:
        return issues
    env_path = relpath(repeat_dir / ENVIRONMENT_FINGERPRINT_FILE, workspace_root)
    sw_path = relpath(repeat_dir / SOFTWARE_PROVENANCE_FILE, workspace_root)
    for field_name in ("hostname", "world_size", "node_count", "runtime_backend", "runtime_tools_ref"):
        if environment_fingerprint.get(field_name) in (None, ""):
            issues.append(
                build_issue(
                    severity="error",
                    code=f"missing_environment_{field_name}",
                    message=f"environment_fingerprint.json is missing {field_name!r}.",
                    config_id=config.config_id,
                    repeat_id=repeat_id,
                    path=env_path,
                )
            )
    distributed_runtime = software_provenance.get("distributed_runtime", {})
    env_snapshot = software_provenance.get("environment", {})
    if not isinstance(distributed_runtime, dict):
        issues.append(
            build_issue(
                severity="error",
                code="missing_distributed_runtime_block",
                message="software_provenance.json must archive a distributed_runtime block.",
                config_id=config.config_id,
                repeat_id=repeat_id,
                path=sw_path,
            )
        )
        return issues
    if distributed_config(config):
        for field_name in ("master_addr", "master_port", "world_size", "rank", "local_rank"):
            if distributed_runtime.get(field_name) in (None, ""):
                issues.append(
                    build_issue(
                        severity="error",
                        code=f"missing_distributed_runtime_{field_name}",
                        message=f"software_provenance.json distributed_runtime.{field_name} is required for distributed configs.",
                        config_id=config.config_id,
                        repeat_id=repeat_id,
                        path=sw_path,
                    )
                )
        if config.node_count > 1:
            for field_name in ("slurm_job_id", "slurm_job_nodelist"):
                if distributed_runtime.get(field_name) in (None, ""):
                    issues.append(
                        build_issue(
                            severity="error",
                            code=f"missing_multinode_{field_name}",
                            message=f"software_provenance.json distributed_runtime.{field_name} is required for multi-node runs.",
                            config_id=config.config_id,
                            repeat_id=repeat_id,
                            path=sw_path,
                        )
                    )
        if not any(key in env_snapshot for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT")):
            issues.append(
                build_issue(
                    severity="error",
                    code="missing_distributed_env_snapshot",
                    message="software_provenance.json is missing the core WORLD/RANK/MASTER environment variables.",
                    config_id=config.config_id,
                    repeat_id=repeat_id,
                    path=sw_path,
                )
            )
        if spec.require_nccl_version_for_distributed_runs:
            nccl_info = distributed_runtime.get("nccl", {})
            if not isinstance(nccl_info, dict) or nccl_info.get("status") != "captured" or not nccl_info.get("version"):
                issues.append(
                    build_issue(
                        severity="error",
                        code="missing_nccl_version",
                        message="Distributed configs must archive a concrete NCCL version.",
                        config_id=config.config_id,
                        repeat_id=repeat_id,
                        path=sw_path,
                    )
                )
    return issues


def validate_compute_communication_isolation(
    *,
    config: ConfigSpec,
    repeat_id: str,
    repeat_dir: Path,
    workspace_root: Path,
    communication_metrics: dict[str, Any],
) -> tuple[list[dict[str, Any]], float | None, float | None]:
    issues: list[dict[str, Any]] = []
    path = relpath(repeat_dir / COMMUNICATION_FILE, workspace_root)
    compute_time = metric_from_sidecar(repeat_dir / COMMUNICATION_FILE, "compute_time_ms")
    communication_time = metric_from_sidecar(repeat_dir / COMMUNICATION_FILE, "communication_time_ms")
    if config.require_compute_communication_isolation:
        if communication_metrics.get("status") != "captured":
            issues.append(
                build_issue(
                    severity="error",
                    code="communication_isolation_not_captured",
                    message="communication_metrics.json does not prove a captured compute-vs-communication isolation pass.",
                    config_id=config.config_id,
                    repeat_id=repeat_id,
                    path=path,
                )
            )
        if compute_time is None or communication_time is None:
            issues.append(
                build_issue(
                    severity="error",
                    code="missing_compute_communication_isolation",
                    message="communication_metrics.json must contain numeric compute_time_ms_mean and communication_time_ms_mean values.",
                    config_id=config.config_id,
                    repeat_id=repeat_id,
                    path=path,
                )
            )
    return issues, compute_time, communication_time


def validate_telemetry_contract(
    *,
    config: ConfigSpec,
    repeat_id: str,
    repeat_dir: Path,
    workspace_root: Path,
    telemetry_capability: dict[str, Any],
    fabric_inventory: dict[str, Any],
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    capability_path = relpath(repeat_dir / TELEMETRY_CAPABILITY_FILE, workspace_root)
    fabric_path = relpath(repeat_dir / FABRIC_INVENTORY_FILE, workspace_root)
    surfaces = telemetry_capability.get("surfaces", {})
    local_bandwidth = surfaces.get("local_bandwidth", {})
    fabric_surface = surfaces.get("fabric_inventory", {})
    inter_node_surface = surfaces.get("inter_node_fabric_counters", {})

    if telemetry_capability.get("profile_id") != config.telemetry_profile_id:
        issues.append(
            build_issue(
                severity="error",
                code="telemetry_profile_id_mismatch",
                message=(
                    f"telemetry_capability.json profile_id must match planned config telemetry_profile_id "
                    f"{config.telemetry_profile_id!r}."
                ),
                config_id=config.config_id,
                repeat_id=repeat_id,
                path=capability_path,
            )
        )
    if config.require_bandwidth_metrics and local_bandwidth.get("status") not in {"captured", "partial"}:
        issues.append(
            build_issue(
                severity="error",
                code="telemetry_local_bandwidth_not_captured",
                message="telemetry_capability.json does not record captured local bandwidth for a strict-bandwidth config.",
                config_id=config.config_id,
                repeat_id=repeat_id,
                path=capability_path,
            )
        )
    if config.require_fabric_inventory:
        if fabric_inventory.get("status") not in {"captured", "partial"}:
            issues.append(
                build_issue(
                    severity="error",
                    code="fabric_inventory_not_captured",
                    message="fabric_inventory.json must record captured or partial fabric metadata.",
                    config_id=config.config_id,
                    repeat_id=repeat_id,
                    path=fabric_path,
                )
            )
        if fabric_surface.get("status") not in {"captured", "partial"}:
            issues.append(
                build_issue(
                    severity="error",
                    code="telemetry_fabric_surface_missing",
                    message="telemetry_capability.json must record the fabric_inventory surface.",
                    config_id=config.config_id,
                    repeat_id=repeat_id,
                    path=capability_path,
                )
            )
    if config.node_count > 1 and config.fabric_counter_policy == "bounded_if_permission_blocked":
        if inter_node_surface.get("status") not in {"captured", "permission_blocked"}:
            issues.append(
                build_issue(
                    severity="error",
                    code="invalid_inter_node_fabric_counter_status",
                    message="Multi-node configs must archive either captured or permission_blocked inter-node fabric counter status.",
                    config_id=config.config_id,
                    repeat_id=repeat_id,
                    path=capability_path,
                )
            )
        if inter_node_surface.get("status") == "permission_blocked" and not inter_node_surface.get("reason"):
            issues.append(
                build_issue(
                    severity="error",
                    code="missing_inter_node_fabric_counter_reason",
                    message="permission_blocked inter-node fabric counters must carry an explicit reason.",
                    config_id=config.config_id,
                    repeat_id=repeat_id,
                    path=capability_path,
                )
            )
    return issues


def validate_pp_or_tp_metadata(
    *,
    config: ConfigSpec,
    repeat_id: str,
    repeat_dir: Path,
    workspace_root: Path,
    manifest: dict[str, Any],
    launcher_manifest: dict[str, Any],
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    launcher_contract = launcher_manifest.get("contract_metadata", {})
    mature_stack = manifest.get("mature_stack", {})
    if config.paradigm == "pp":
        schedule = load_json(repeat_dir / PP_SCHEDULE_FILE)
        path = relpath(repeat_dir / PP_SCHEDULE_FILE, workspace_root)
        for code, actual, expected, prefix in (
            ("pp_pipeline_stages_mismatch", mature_stack.get("pipeline_stages"), config.pipeline_stages, "run_manifest mature_stack.pipeline_stages mismatch"),
            ("pp_pipeline_microbatches_mismatch", mature_stack.get("pipeline_microbatches"), config.pipeline_microbatches, "run_manifest mature_stack.pipeline_microbatches mismatch"),
            ("pp_launcher_pipeline_stages_mismatch", launcher_contract.get("pipeline_stages"), config.pipeline_stages, "launcher_manifest contract_metadata.pipeline_stages mismatch"),
            ("pp_launcher_pipeline_microbatches_mismatch", launcher_contract.get("pipeline_microbatches"), config.pipeline_microbatches, "launcher_manifest contract_metadata.pipeline_microbatches mismatch"),
            ("pp_schedule_stage_count_mismatch", schedule.get("stage_count"), config.pipeline_stages, "pp_schedule stage_count mismatch"),
            ("pp_schedule_microbatch_count_mismatch", schedule.get("microbatch_count"), config.pipeline_microbatches, "pp_schedule microbatch_count mismatch"),
        ):
            add_mismatch_issue(
                issues,
                actual=actual,
                expected=expected,
                code=code,
                message_prefix=prefix,
                config=config,
                repeat_id=repeat_id,
                path=path,
            )
        layout = schedule.get("planned_stage_layout")
        if not isinstance(layout, list) or len(layout) != config.pipeline_stages:
            issues.append(
                build_issue(
                    severity="error",
                    code="invalid_pp_stage_layout",
                    message="pp_schedule.json must archive a planned_stage_layout entry for every pipeline stage.",
                    config_id=config.config_id,
                    repeat_id=repeat_id,
                    path=path,
                )
            )
    if config.paradigm == "tp":
        path = relpath(repeat_dir / RUN_MANIFEST_FILE, workspace_root)
        for code, actual, expected, prefix in (
            ("tp_degree_mismatch", mature_stack.get("tensor_parallel_degree"), config.tensor_parallel_degree, "run_manifest mature_stack.tensor_parallel_degree mismatch"),
            ("tp_launcher_degree_mismatch", launcher_contract.get("tensor_parallel_degree"), config.tensor_parallel_degree, "launcher_manifest contract_metadata.tensor_parallel_degree mismatch"),
        ):
            add_mismatch_issue(
                issues,
                actual=actual,
                expected=expected,
                code=code,
                message_prefix=prefix,
                config=config,
                repeat_id=repeat_id,
                path=path,
            )
    return issues


def validate_success_repeat(
    *,
    spec: WaveSpec,
    config: ConfigSpec,
    repeat_id: str,
    repeat_dir: Path,
    workspace_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    summary = load_json(repeat_dir / SUMMARY_METRICS_FILE)
    manifest = load_json(repeat_dir / RUN_MANIFEST_FILE)
    launcher_manifest = load_json(repeat_dir / LAUNCHER_MANIFEST_FILE)
    build_check = load_json(repeat_dir / BUILD_CHECK_FILE)
    environment_fingerprint = load_json(repeat_dir / ENVIRONMENT_FINGERPRINT_FILE)
    software_provenance = load_json(repeat_dir / SOFTWARE_PROVENANCE_FILE)
    communication_metrics = load_json(repeat_dir / COMMUNICATION_FILE)
    telemetry_capability = load_json(repeat_dir / TELEMETRY_CAPABILITY_FILE)
    fabric_inventory = load_json(repeat_dir / FABRIC_INVENTORY_FILE)
    telemetry_flags = summary.get("telemetry_completeness_flags", {})
    bandwidth_value = metric_from_summary(summary, "bandwidth_gbps")
    if bandwidth_value is None:
        bandwidth_value = metric_from_sidecar(repeat_dir / BANDWIDTH_FILE, "bandwidth_gbps")
    if config.require_bandwidth_metrics and bandwidth_value is None:
        issues.append(
            build_issue(
                severity="error",
                code="missing_bandwidth_metric",
                message="No numeric bandwidth value was found for a strict-bandwidth config.",
                config_id=config.config_id,
                repeat_id=repeat_id,
                path=relpath(repeat_dir / BANDWIDTH_FILE, workspace_root),
            )
        )
    if config.require_bandwidth_metrics and telemetry_flags.get("bandwidth_metric_present") is False:
        issues.append(
            build_issue(
                severity="error",
                code="bandwidth_flag_false",
                message="summary_metrics.json says bandwidth_metric_present=false for a strict-bandwidth config.",
                config_id=config.config_id,
                repeat_id=repeat_id,
                path=relpath(repeat_dir / SUMMARY_METRICS_FILE, workspace_root),
            )
        )
    issues.extend(
        validate_manifest_alignment(
            config=config,
            repeat_id=repeat_id,
            repeat_dir=repeat_dir,
            workspace_root=workspace_root,
            manifest=manifest,
            launcher_manifest=launcher_manifest,
            build_check=build_check,
        )
    )
    issues.extend(
        validate_distributed_runtime_provenance(
            spec=spec,
            config=config,
            repeat_id=repeat_id,
            repeat_dir=repeat_dir,
            workspace_root=workspace_root,
            environment_fingerprint=environment_fingerprint,
            software_provenance=software_provenance,
        )
    )
    issues.extend(
        validate_telemetry_contract(
            config=config,
            repeat_id=repeat_id,
            repeat_dir=repeat_dir,
            workspace_root=workspace_root,
            telemetry_capability=telemetry_capability,
            fabric_inventory=fabric_inventory,
        )
    )
    isolation_issues, compute_time, communication_time = validate_compute_communication_isolation(
        config=config,
        repeat_id=repeat_id,
        repeat_dir=repeat_dir,
        workspace_root=workspace_root,
        communication_metrics=communication_metrics,
    )
    issues.extend(isolation_issues)
    if config.require_profiler_trace and not (repeat_dir / PROFILER_INDEX_FILE).exists():
        issues.append(
            build_issue(
                severity="error",
                code="missing_profiler_trace_index",
                message="Profiler trace index is required but absent.",
                config_id=config.config_id,
                repeat_id=repeat_id,
                path=relpath(repeat_dir, workspace_root),
            )
        )
    if config.require_profiler_trace and config.require_compute_communication_isolation and (compute_time is None or communication_time is None):
        issues.append(
            build_issue(
                severity="error",
                code="generic_profiler_without_isolation",
                message="A profiler trace alone is insufficient; compute-vs-communication isolation is missing.",
                config_id=config.config_id,
                repeat_id=repeat_id,
                path=relpath(repeat_dir / PROFILER_INDEX_FILE, workspace_root),
            )
        )
    issues.extend(
        validate_pp_or_tp_metadata(
            config=config,
            repeat_id=repeat_id,
            repeat_dir=repeat_dir,
            workspace_root=workspace_root,
            manifest=manifest,
            launcher_manifest=launcher_manifest,
        )
    )
    baseline_run_id = manifest.get("baseline_run_id")
    if config.device_count == 1 and baseline_run_id:
        issues.append(
            build_issue(
                severity="warning",
                code="unexpected_baseline_run_id",
                message="Scale-1 configs should not archive baseline_run_id.",
                config_id=config.config_id,
                repeat_id=repeat_id,
                path=relpath(repeat_dir / RUN_MANIFEST_FILE, workspace_root),
            )
        )
    if config.device_count > 1 and not baseline_run_id:
        issues.append(
            build_issue(
                severity="error",
                code="missing_runtime_baseline_reference",
                message="Scaled configs must archive baseline_run_id in run_manifest.json.",
                config_id=config.config_id,
                repeat_id=repeat_id,
                path=relpath(repeat_dir / RUN_MANIFEST_FILE, workspace_root),
            )
        )
    if str(manifest.get("status", "")).lower() not in SUCCESS_STATUSES:
        issues.append(
            build_issue(
                severity="error",
                code="manifest_status_mismatch",
                message=f"Successful repeat has run_manifest.json status {manifest.get('status')!r}.",
                config_id=config.config_id,
                repeat_id=repeat_id,
                path=relpath(repeat_dir / RUN_MANIFEST_FILE, workspace_root),
            )
        )
    return issues, {
        "run_manifest_status": manifest.get("status"),
        "bandwidth_metric_present": telemetry_flags.get("bandwidth_metric_present"),
        "bandwidth_value": bandwidth_value,
        "compute_time_ms": compute_time,
        "communication_time_ms": communication_time,
    }


def validate_failure_repeat(
    *,
    spec: WaveSpec,
    config: ConfigSpec,
    repeat_id: str,
    repeat_dir: Path,
    workspace_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    failure = load_json(repeat_dir / FAILURE_REPORT_FILE)
    manifest = load_json(repeat_dir / RUN_MANIFEST_FILE)
    launcher_manifest = load_json(repeat_dir / LAUNCHER_MANIFEST_FILE)
    build_check = load_json(repeat_dir / BUILD_CHECK_FILE)
    environment_fingerprint = load_json(repeat_dir / ENVIRONMENT_FINGERPRINT_FILE)
    software_provenance = load_json(repeat_dir / SOFTWARE_PROVENANCE_FILE)
    telemetry_capability = load_json(repeat_dir / TELEMETRY_CAPABILITY_FILE)
    fabric_inventory = load_json(repeat_dir / FABRIC_INVENTORY_FILE) if (repeat_dir / FABRIC_INVENTORY_FILE).exists() else {}
    failure_path = relpath(repeat_dir / FAILURE_REPORT_FILE, workspace_root)
    if not config.allow_failure:
        issues.append(
            build_issue(
                severity="error",
                code="unexpected_failure",
                message="This config was not allowed to fail, but only failure artifacts were found.",
                config_id=config.config_id,
                repeat_id=repeat_id,
                path=relpath(repeat_dir, workspace_root),
            )
        )
    issues.extend(
        validate_manifest_alignment(
            config=config,
            repeat_id=repeat_id,
            repeat_dir=repeat_dir,
            workspace_root=workspace_root,
            manifest=manifest,
            launcher_manifest=launcher_manifest,
            build_check=build_check,
        )
    )
    issues.extend(
        validate_distributed_runtime_provenance(
            spec=spec,
            config=config,
            repeat_id=repeat_id,
            repeat_dir=repeat_dir,
            workspace_root=workspace_root,
            environment_fingerprint=environment_fingerprint,
            software_provenance=software_provenance,
        )
    )
    if config.require_fabric_inventory and fabric_inventory:
        issues.extend(
            validate_telemetry_contract(
                config=config,
                repeat_id=repeat_id,
                repeat_dir=repeat_dir,
                workspace_root=workspace_root,
                telemetry_capability=telemetry_capability,
                fabric_inventory=fabric_inventory,
            )
        )
    if config.require_pp_schedule and not (repeat_dir / PP_SCHEDULE_FILE).exists():
        issues.append(
            build_issue(
                severity="error",
                code="missing_pp_schedule_on_failure",
                message="PP failure artifacts must still archive pp_schedule.json.",
                config_id=config.config_id,
                repeat_id=repeat_id,
                path=relpath(repeat_dir, workspace_root),
            )
        )
    if str(manifest.get("status", "")).lower() not in FAILURE_STATUSES:
        issues.append(
            build_issue(
                severity="warning",
                code="failure_manifest_status_unexpected",
                message=f"Failure repeat has run_manifest.json status {manifest.get('status')!r}.",
                config_id=config.config_id,
                repeat_id=repeat_id,
                path=relpath(repeat_dir / RUN_MANIFEST_FILE, workspace_root),
            )
        )
    for field_name in ("phase", "error_class", "error_message", "runtime_backend", "launcher_kind", "context"):
        if failure.get(field_name) in (None, ""):
            issues.append(
                build_issue(
                    severity="error",
                    code=f"missing_failure_{field_name}",
                    message=f"failure_report.json is missing {field_name!r}.",
                    config_id=config.config_id,
                    repeat_id=repeat_id,
                    path=failure_path,
                )
            )
    context = failure.get("context", {})
    if config.paradigm == "pp":
        add_mismatch_issue(
            issues,
            actual=context.get("pipeline_stages"),
            expected=config.pipeline_stages,
            code="failure_pipeline_stage_mismatch",
            message_prefix="failure_report context.pipeline_stages mismatch",
            config=config,
            repeat_id=repeat_id,
            path=failure_path,
        )
        add_mismatch_issue(
            issues,
            actual=context.get("pipeline_microbatches"),
            expected=config.pipeline_microbatches,
            code="failure_pipeline_microbatch_mismatch",
            message_prefix="failure_report context.pipeline_microbatches mismatch",
            config=config,
            repeat_id=repeat_id,
            path=failure_path,
        )
    if config.paradigm == "tp":
        add_mismatch_issue(
            issues,
            actual=context.get("tensor_parallel_degree"),
            expected=config.tensor_parallel_degree,
            code="failure_tensor_parallel_degree_mismatch",
            message_prefix="failure_report context.tensor_parallel_degree mismatch",
            config=config,
            repeat_id=repeat_id,
            path=failure_path,
        )
    return issues, {
        "run_manifest_status": manifest.get("status"),
        "failure_phase": failure.get("phase"),
        "failure_class": failure.get("error_class"),
        "failure_message": failure.get("error_message"),
    }


def validate_repeat(
    *,
    spec: WaveSpec,
    config: ConfigSpec,
    repeat_id: str,
    repeat_dir: Path,
    workspace_root: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any] | None]:
    state = detect_repeat_state(repeat_dir)
    expected_state = state if state in {"success", "failure", "planned"} else "success"
    expected_files = expected_files_for_state(config, expected_state)
    issues: list[dict[str, Any]] = []
    missing_files = [name for name in expected_files if not (repeat_dir / name).exists()]
    for name in missing_files:
        issues.append(
            build_issue(
                severity="error",
                code="missing_required_file",
                message=f"Missing required file {name!r} for detected state {state!r}.",
                config_id=config.config_id,
                repeat_id=repeat_id,
                path=relpath(repeat_dir, workspace_root),
            )
        )
    extra: dict[str, Any] | None = None
    if state == "success" and not missing_files:
        state_issues, extra = validate_success_repeat(
            spec=spec,
            config=config,
            repeat_id=repeat_id,
            repeat_dir=repeat_dir,
            workspace_root=workspace_root,
        )
        issues.extend(state_issues)
    elif state == "failure" and not missing_files:
        state_issues, extra = validate_failure_repeat(
            spec=spec,
            config=config,
            repeat_id=repeat_id,
            repeat_dir=repeat_dir,
            workspace_root=workspace_root,
        )
        issues.extend(state_issues)
    elif state in {"partial", "conflicted"}:
        issues.append(
            build_issue(
                severity="error",
                code="partial_or_conflicted_repeat",
                message=f"Repeat directory resolved to invalid state {state!r}.",
                config_id=config.config_id,
                repeat_id=repeat_id,
                path=relpath(repeat_dir, workspace_root),
            )
        )
    row = {
        "config_id": config.config_id,
        "repeat_id": repeat_id,
        "state": state,
        "missing_required_files": len(missing_files),
        "path": relpath(repeat_dir, workspace_root),
    }
    return row, issues, extra


def summarize_config(config: ConfigSpec, repeat_rows: list[dict[str, Any]], issue_rows: list[dict[str, Any]]) -> dict[str, Any]:
    expected_count = len(config.expected_repeat_ids)
    successful = sum(1 for row in repeat_rows if row["state"] == "success")
    failures = sum(1 for row in repeat_rows if row["state"] == "failure")
    partials = sum(1 for row in repeat_rows if row["state"] in {"partial", "conflicted"})
    missing = expected_count - len(repeat_rows)
    error_count = sum(1 for row in issue_rows if row["severity"] == "error")
    return {
        "config_id": config.config_id,
        "paradigm": config.paradigm,
        "parallelism_type": config.parallelism_type,
        "runtime_backend": config.runtime_backend,
        "scope": config.scope,
        "device_count": config.device_count,
        "node_count": config.node_count,
        "baseline_reference_config_id": config.baseline_reference_config_id,
        "expected_repeats": expected_count,
        "realized_repeats": len(repeat_rows),
        "successful_repeats": successful,
        "failure_repeats": failures,
        "partial_repeats": partials,
        "missing_repeats": missing,
        "allow_failure": config.allow_failure,
        "error_count": error_count,
        "is_complete": error_count == 0 and len(repeat_rows) == expected_count,
    }


def render_markdown_summary(spec: WaveSpec, config_rows: list[dict[str, Any]], issues: list[dict[str, Any]], failure_rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Artifact Validation Summary",
        "",
        f"Generated at: `{utc_now()}`",
        f"Run id: `{spec.run_id}`",
        "",
        "## Overview",
        f"- Planned configs: `{len(spec.planned_configs)}`",
        f"- TP coverage policy: `{spec.tp_coverage_status}`",
        f"- Configs complete: `{sum(1 for row in config_rows if row['is_complete'])}`",
        f"- Error issues: `{sum(1 for row in issues if row['severity'] == 'error')}`",
        f"- Warning issues: `{sum(1 for row in issues if row['severity'] == 'warning')}`",
        f"- Failure records indexed: `{len(failure_rows)}`",
        "",
        "## Config Status",
        "| Config | Paradigm | Runtime | Success | Failure | Partial | Missing | Complete |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in config_rows:
        lines.append(
            f"| `{row['config_id']}` | `{row['paradigm']}` | `{row['runtime_backend']}` | "
            f"{row['successful_repeats']} | {row['failure_repeats']} | {row['partial_repeats']} | "
            f"{row['missing_repeats']} | `{row['is_complete']}` |"
        )
    lines.extend(["", "## Highest-Priority Issues"])
    top_issues = issues[:15]
    if not top_issues:
        lines.append("- No validation issues were detected.")
    else:
        for issue in top_issues:
            repeat_label = f" / `{issue['repeat_id']}`" if issue.get("repeat_id") else ""
            lines.append(f"- `{issue['severity']}` `{issue['config_id']}`{repeat_label}: {issue['message']}")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    workspace_root = Path(args.workspace_root).resolve()
    if args.write_spec_template:
        template_path = ensure_workspace_relative(args.write_spec_template, workspace_root)
        write_json(template_path, default_spec_template())
        return
    if not args.run_root:
        raise SystemExit("--run-root is required unless --write-spec-template is used.")
    run_root = ensure_workspace_relative(args.run_root, workspace_root)
    spec_path = discover_spec_path(workspace_root, run_root, args.spec)
    spec = load_batch_spec(spec_path)
    output_dir = ensure_workspace_relative(args.output_dir, workspace_root) if args.output_dir else run_root / "postrun_validation"
    output_dir.mkdir(parents=True, exist_ok=True)

    config_rows: list[dict[str, Any]] = []
    issue_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    any_multi_node_success = False

    issue_rows.extend(validate_batch_level_contract(spec))
    config_ids = {config.config_id for config in spec.planned_configs}
    for config in spec.planned_configs:
        config_issues = validate_config_spec(config, config_ids)
        repeat_rows: list[dict[str, Any]] = []
        config_dir = find_config_dir(run_root, config.config_id)
        if config_dir is None:
            config_issues.append(
                build_issue(
                    severity="error",
                    code="missing_config_directory",
                    message="No directory was found for the planned configuration.",
                    config_id=config.config_id,
                )
            )
        else:
            realized_repeats = list_repeat_dirs(config_dir)
            for repeat_id in config.expected_repeat_ids:
                repeat_dir = realized_repeats.get(repeat_id)
                if repeat_dir is None:
                    config_issues.append(
                        build_issue(
                            severity="error",
                            code="missing_repeat_directory",
                            message="Expected repeat directory is missing.",
                            config_id=config.config_id,
                            repeat_id=repeat_id,
                            path=relpath(config_dir, workspace_root),
                        )
                    )
                    continue
                repeat_row, repeat_issues, extra = validate_repeat(
                    spec=spec,
                    config=config,
                    repeat_id=repeat_id,
                    repeat_dir=repeat_dir,
                    workspace_root=workspace_root,
                )
                repeat_rows.append(repeat_row)
                config_issues.extend(repeat_issues)
                if repeat_row["state"] == "success" and config.scope == "multi_node":
                    any_multi_node_success = True
                if repeat_row["state"] == "failure":
                    extra = extra or {}
                    failure_rows.append(
                        {
                            "config_id": config.config_id,
                            "repeat_id": repeat_id,
                            "paradigm": config.paradigm,
                            "runtime_backend": config.runtime_backend,
                            "scope": config.scope,
                            "path": repeat_row["path"],
                            "run_manifest_status": extra.get("run_manifest_status"),
                            "failure_phase": extra.get("failure_phase"),
                            "failure_class": extra.get("failure_class"),
                            "failure_message": extra.get("failure_message"),
                        }
                    )
            unexpected_repeats = sorted(set(realized_repeats) - set(config.expected_repeat_ids))
            for repeat_id in unexpected_repeats:
                config_issues.append(
                    build_issue(
                        severity="warning",
                        code="unexpected_repeat_directory",
                        message="Unexpected repeat directory is present and was not part of the planned matrix.",
                        config_id=config.config_id,
                        repeat_id=repeat_id,
                        path=relpath(realized_repeats[repeat_id], workspace_root),
                    )
                )
        config_rows.append(summarize_config(config, repeat_rows, config_issues))
        issue_rows.extend(config_issues)

    if spec.require_cross_node_extension and spec.cluster_supports_multi_node and not any_multi_node_success:
        issue_rows.append(
            build_issue(
                severity="error",
                code="missing_cross_node_success",
                message="The spec requires a cross-node extension, but no multi-node config completed successfully.",
                config_id="__batch__",
            )
        )

    report = {
        "schema_version": VALIDATION_REPORT_VERSION,
        "generated_at": utc_now(),
        "run_root": relpath(run_root, workspace_root),
        "spec_path": relpath(spec_path, workspace_root),
        "overview": {
            "planned_configs": len(spec.planned_configs),
            "tp_coverage_status": spec.tp_coverage_status,
            "complete_configs": sum(1 for row in config_rows if row["is_complete"]),
            "error_count": sum(1 for row in issue_rows if row["severity"] == "error"),
            "warning_count": sum(1 for row in issue_rows if row["severity"] == "warning"),
            "failure_index_count": len(failure_rows),
        },
        "config_rows": config_rows,
        "issues": issue_rows,
        "failure_index": failure_rows,
    }
    write_json(output_dir / "validation_report.json", report)
    write_csv(
        output_dir / "configuration_completeness.csv",
        [
            "config_id",
            "paradigm",
            "parallelism_type",
            "runtime_backend",
            "scope",
            "device_count",
            "node_count",
            "baseline_reference_config_id",
            "expected_repeats",
            "realized_repeats",
            "successful_repeats",
            "failure_repeats",
            "partial_repeats",
            "missing_repeats",
            "allow_failure",
            "error_count",
            "is_complete",
        ],
        config_rows,
    )
    write_csv(
        output_dir / "failure_index.csv",
        [
            "config_id",
            "repeat_id",
            "paradigm",
            "runtime_backend",
            "scope",
            "path",
            "run_manifest_status",
            "failure_phase",
            "failure_class",
            "failure_message",
        ],
        failure_rows,
    )
    (output_dir / "validation_summary.md").write_text(
        render_markdown_summary(spec, config_rows, issue_rows, failure_rows),
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
