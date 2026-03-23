from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from runtime_paths import DEFAULT_LIVE_RUNTIME_ROOT, ROOT
from export_experiment_contract import config_id_for, export_contract_surface, repeat_id as experiment_repeat_id
from runtime_common import ensure_dir, write_json

DEFAULT_PLAN = ROOT / "tools" / "assets" / "observed" / "plans" / "execution_matrix_v1.json"
DEFAULT_RUNTIME_ROOT = DEFAULT_LIVE_RUNTIME_ROOT
RUNNER = ROOT / "tools" / "run_mature_stack_anchor_bench.py"
AGGREGATOR = ROOT / "tools" / "aggregate_observed_results.py"


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--plan-file", default=str(DEFAULT_PLAN))
    parser.add_argument("--runtime-root", default=str(DEFAULT_RUNTIME_ROOT))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--aggregate-after", action="store_true")
    parser.add_argument("--execution-context", choices=["local", "slurm"], default="local")
    parser.add_argument("--master-port", type=int, default=29500)
    parser.add_argument("--config-id", action="append", default=[])
    parser.add_argument("--trial-index", type=int, action="append", default=[])
    return parser.parse_args()


def load_plan(plan_file: Path, plan_name: str) -> dict[str, Any]:
    payload = json.loads(plan_file.read_text(encoding="utf-8"))
    if plan_name not in payload["plans"]:
        raise KeyError(f"Unknown plan: {plan_name}")
    return payload["plans"][plan_name]


def trial_id(trial_index: int) -> str:
    return f"trial{trial_index:02d}"


def scale_label(scale_value: int) -> str:
    return f"SCALE-{scale_value}"


def active_slurm_steps(job_id: str) -> list[dict[str, str]]:
    result = subprocess.run(
        [
            "sacct",
            "-j",
            job_id,
            "--format=JobID,State",
            "--parsable2",
            "--noheader",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return []
    active_states = {"RUNNING", "COMPLETING", "PENDING", "CONFIGURING", "SUSPENDED", "STOPPED"}
    active: list[dict[str, str]] = []
    for raw_line in result.stdout.splitlines():
        if "|" not in raw_line:
            continue
        step_id, state = raw_line.split("|", 1)
        step_id = step_id.strip()
        state = state.strip().upper()
        if not step_id.startswith(f"{job_id}."):
            continue
        if step_id in {f"{job_id}.batch", f"{job_id}.extern"}:
            continue
        normalized_state = state.split()[0]
        if normalized_state in active_states:
            active.append({"step_id": step_id, "state": state})
    return active


def wait_for_slurm_step_release(timeout_seconds: float = 20.0, poll_seconds: float = 1.0) -> dict[str, Any] | None:
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        return None
    deadline = time.monotonic() + timeout_seconds
    last_active: list[dict[str, str]] = []
    while time.monotonic() < deadline:
        active = active_slurm_steps(job_id)
        if not active:
            return {
                "checked_at": utc_now(),
                "job_id": job_id,
                "status": "released",
                "active_steps": [],
            }
        last_active = active
        time.sleep(poll_seconds)
    return {
        "checked_at": utc_now(),
        "job_id": job_id,
        "status": "still_active_after_timeout",
        "active_steps": last_active,
        "non_fatal": True,
    }


def pipeline_stage_count(config: dict[str, Any], plan: dict[str, Any], scale_value: int) -> int:
    return int(
        config.get(
            "pipeline_stages",
            min(scale_value, int(config["node_count"]) * int(plan["defaults"]["gpus_per_node"])),
        )
    )


def pp_available_pipeline_layer_spec_count(config: dict[str, Any]) -> int:
    return int(config.get("num_layers", 6)) + 2


def pp_shape_details(config: dict[str, Any], plan: dict[str, Any], scale_value: int) -> dict[str, int]:
    pipeline_stages = pipeline_stage_count(config, plan, scale_value)
    available_layer_specs = pp_available_pipeline_layer_spec_count(config)
    if pipeline_stages > available_layer_specs:
        raise ValueError(
            "Invalid PP shape: requested pipeline stages exceed the available pipeline layer-spec count: "
            f"scale={scale_value}, pipeline_stages={pipeline_stages}, "
            f"available_layer_specs={available_layer_specs}, num_layers={config.get('num_layers', 6)}."
        )
    declared_tp_degree = int(config.get("tensor_parallel_degree", 1) or 1)
    divisor = pipeline_stages * declared_tp_degree
    if divisor < 1:
        raise ValueError(f"Invalid PP divisor for config {config['anchor_id']}: {divisor}")
    if scale_value % divisor != 0:
        raise ValueError(
            "PP scale must divide evenly across pipeline/tensor partitions: "
            f"scale={scale_value}, pipeline_stages={pipeline_stages}, tensor_parallel_degree={declared_tp_degree}."
        )
    effective_dp_degree = scale_value // divisor
    if effective_dp_degree < 1:
        raise ValueError(
            "PP effective data-parallel degree must be at least one: "
            f"scale={scale_value}, pipeline_stages={pipeline_stages}, tensor_parallel_degree={declared_tp_degree}."
        )
    return {
        "pipeline_stages": pipeline_stages,
        "available_pipeline_layer_spec_count": available_layer_specs,
        "tensor_parallel_degree": declared_tp_degree,
        "effective_data_parallel_degree": effective_dp_degree,
    }


def tensor_parallel_degree_value(config: dict[str, Any], scale_value: int) -> int:
    return int(config.get("tensor_parallel_degree", scale_value if config["mode"] == "tp" else 0))


def pp_effective_data_parallel_degree(config: dict[str, Any], plan: dict[str, Any], scale_value: int) -> int:
    return pp_shape_details(config, plan, scale_value)["effective_data_parallel_degree"]


def batch_contract(config: dict[str, Any], plan: dict[str, Any], scale_value: int) -> dict[str, int]:
    micro_batch_size = int(config.get("micro_batch_size", 8))
    if config["mode"] == "pp":
        effective_dp_degree = pp_effective_data_parallel_degree(config, plan, scale_value)
    else:
        effective_dp_degree = scale_value
    gradient_accumulation_steps = 1
    train_batch_size = micro_batch_size * gradient_accumulation_steps * effective_dp_degree
    return {
        "micro_batch_size": micro_batch_size,
        "effective_data_parallel_degree": effective_dp_degree,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "train_batch_size": train_batch_size,
        "global_batch_size": train_batch_size,
    }


def master_port_for_unit(
    config: dict[str, Any],
    scale_value: int,
    trial_index_value: int,
    default_master_port: int,
) -> int:
    if int(config["node_count"]) <= 1:
        return default_master_port
    config_id = config_id_for(config["mode"], int(config["node_count"]), scale_value)
    digest = hashlib.sha1(f"{config_id}:{trial_index_value}".encode("utf-8")).hexdigest()
    return 30000 + (int(digest[:8], 16) % 20000)


def resolve_deepspeed_config(
    template_path: Path,
    output_path: Path,
    config: dict[str, Any],
    plan: dict[str, Any],
    scale_value: int,
    precision: str,
) -> Path:
    payload = json.loads(template_path.read_text(encoding="utf-8"))
    contract = batch_contract(config, plan, scale_value)
    payload["train_micro_batch_size_per_gpu"] = contract["micro_batch_size"]
    payload["gradient_accumulation_steps"] = contract["gradient_accumulation_steps"]
    payload["train_batch_size"] = contract["train_batch_size"]
    payload["bf16"] = {"enabled": precision == "bf16"}
    payload["fp16"] = {"enabled": precision == "fp16"}
    expected_batch = (
        payload["train_micro_batch_size_per_gpu"]
        * payload["gradient_accumulation_steps"]
        * contract["effective_data_parallel_degree"]
    )
    if payload["train_batch_size"] != expected_batch:
        raise ValueError(
            "DeepSpeed batch contract invariant violated: "
            f"{payload['train_batch_size']} != "
            f"{payload['train_micro_batch_size_per_gpu']} * "
            f"{payload['gradient_accumulation_steps']} * "
            f"{contract['effective_data_parallel_degree']}"
        )
    write_json(output_path, payload)
    return output_path


def build_python_args(
    config: dict[str, Any],
    plan: dict[str, Any],
    scale_value: int,
    trial_index_value: int,
    run_dir: Path,
    deepspeed_config_path: Path | None,
    stdout_ref: str,
    stderr_ref: str,
    launcher_kind: str,
) -> list[str]:
    contract = batch_contract(config, plan, scale_value)
    args = [
        str(RUNNER),
        "--mode",
        config["mode"],
        "--runtime-backend",
        config["runtime_backend"],
        "--anchor-id",
        config["anchor_id"],
        "--parallelism-type",
        config["parallelism_type"],
        "--output-dir",
        str(run_dir),
        "--scale-label",
        scale_label(scale_value),
        "--implementation-id",
        config["implementation_id"],
        "--workload-id",
        config.get("workload_id", "transformer_trainstep_v2"),
        "--model-size-label",
        config.get("model_size_label", "tiny_transformer_mature_stack_v1"),
        "--global-batch-size",
        str(contract["global_batch_size"]),
        "--micro-batch-size",
        str(contract["micro_batch_size"]),
        "--seq-len",
        str(config.get("seq_len", 1024)),
        "--vocab-size",
        str(config.get("vocab_size", 8192)),
        "--hidden-size",
        str(config.get("hidden_size", 512)),
        "--num-heads",
        str(config.get("num_heads", 8)),
        "--num-layers",
        str(config.get("num_layers", 6)),
        "--mlp-ratio",
        str(config.get("mlp_ratio", 4)),
        "--warmup-steps",
        str(config.get("warmup_steps", plan["defaults"].get("warmup_steps", 3))),
        "--measured-steps",
        str(config.get("measured_steps", plan["defaults"].get("measured_steps", 10))),
        "--activation-checkpointing",
        config.get("activation_checkpointing", "disabled"),
        "--learning-rate",
        str(config.get("learning_rate", 1e-3)),
        "--seed",
        str(config.get("seed", 17)),
        "--precision",
        config.get("precision", plan["defaults"].get("precision", "bf16")),
        "--sampler-poll-ms",
        str(plan["defaults"].get("sampler_poll_ms", 250)),
        "--trial-id",
        trial_id(trial_index_value),
        "--trial-index",
        str(trial_index_value),
        "--repeat-count",
        str(config["trial_count"]),
        "--launcher-kind",
        launcher_kind,
        "--node-count",
        str(config["node_count"]),
        "--topology-label",
        config["topology_label"],
        "--pipeline-stages",
        str(pipeline_stage_count(config, plan, scale_value)),
        "--pipeline-microbatches",
        str(config.get("pipeline_microbatches", max(4, min(scale_value, 8)))),
        "--tensor-parallel-degree",
        str(tensor_parallel_degree_value(config, scale_value)),
        "--stdout-log-ref",
        stdout_ref,
        "--stderr-log-ref",
        stderr_ref,
    ]
    if config.get("enable_torch_profiler", True):
        args.append("--enable-torch-profiler")
    if config.get("write_profiler_trace", True):
        args.append("--write-profiler-trace")
    args.extend(
        [
            "--telemetry-profile",
            config.get("telemetry_profile", plan["defaults"].get("telemetry_profile")),
            "--dcgm-poll-ms",
            str(config.get("dcgm_poll_ms", plan["defaults"].get("dcgm_poll_ms", 250))),
        ]
    )
    if deepspeed_config_path is not None:
        args.extend(["--deepspeed-config", str(deepspeed_config_path)])
    return args


def build_command(
    config: dict[str, Any],
    plan: dict[str, Any],
    scale_value: int,
    trial_index_value: int,
    run_dir: Path,
) -> tuple[list[str], dict[str, Any]]:
    ensure_dir(run_dir / "logs")
    world_size = scale_value
    master_port = master_port_for_unit(
        config=config,
        scale_value=scale_value,
        trial_index_value=trial_index_value,
        default_master_port=int(plan.get("master_port", 29500)),
    )
    gpu_capacity_per_node = int(plan["defaults"]["gpus_per_node"])
    node_count = int(config["node_count"])
    if node_count < 1:
        raise ValueError(f"Invalid node_count for config {config['anchor_id']}: {node_count}")
    if world_size < node_count:
        raise ValueError(
            f"Scale {scale_value} cannot span {node_count} nodes with fewer than one rank per node."
        )
    if node_count > 1:
        if world_size % node_count != 0:
            raise ValueError(
                f"Scale {scale_value} must divide evenly across {node_count} nodes for config {config['anchor_id']}."
            )
        nproc_per_node = world_size // node_count
    else:
        nproc_per_node = world_size
    if nproc_per_node > gpu_capacity_per_node:
        raise ValueError(
            f"Scale {scale_value} requires {nproc_per_node} ranks per node, exceeding capacity {gpu_capacity_per_node}."
        )
    direct_launch = plan["execution_context"] == "local" or (plan["execution_context"] == "slurm" and node_count == 1)
    launcher_kind = (
        "slurm_batch+torchrun"
        if plan["execution_context"] == "slurm" and direct_launch
        else "srun+torchrun"
        if plan["execution_context"] == "slurm"
        else "torchrun"
    )
    stdout_path = run_dir / "logs" / ("launcher.stdout.log" if direct_launch else "worker_%N_rank%t.stdout.log")
    stderr_path = run_dir / "logs" / ("launcher.stderr.log" if direct_launch else "worker_%N_rank%t.stderr.log")
    stdout_ref = str(stdout_path.relative_to(ROOT)).replace("\\", "/")
    stderr_ref = str(stderr_path.relative_to(ROOT)).replace("\\", "/")
    batch = batch_contract(config, plan, scale_value)
    pp_shape = pp_shape_details(config, plan, scale_value) if config["mode"] == "pp" else None
    deepspeed_config_path = None
    if config["runtime_backend"] == "deepspeed":
        template_path = ROOT / config["deepspeed_template"]
        deepspeed_config_path = run_dir / "resolved_deepspeed_config.json"
        resolve_deepspeed_config(
            template_path=template_path,
            output_path=deepspeed_config_path,
            config=config,
            plan=plan,
            scale_value=scale_value,
            precision=config.get("precision", plan["defaults"].get("precision", "bf16")),
        )
    python_args = build_python_args(
        config=config,
        plan=plan,
        scale_value=scale_value,
        trial_index_value=trial_index_value,
        run_dir=run_dir,
        deepspeed_config_path=deepspeed_config_path,
        stdout_ref=stdout_ref,
        stderr_ref=stderr_ref,
        launcher_kind=launcher_kind,
    )

    if direct_launch:
        cmd = [
            "torchrun",
            "--standalone",
            "--nproc_per_node",
            str(scale_value),
        ] + python_args
        metadata = {
            "command": cmd,
            "command_display": shlex.join(cmd),
            "deepspeed_config": str(deepspeed_config_path) if deepspeed_config_path else None,
            "stdout_ref": stdout_ref,
            "stderr_ref": stderr_ref,
            "stdout_path": str(stdout_path),
            "stderr_path": str(stderr_path),
            "contract_metadata": {
                "config_id": config_id_for(config["mode"], int(config["node_count"]), scale_value),
                "repeat_id": experiment_repeat_id(trial_index_value),
                "mode": config["mode"],
                "parallelism_type": config["parallelism_type"],
                "runtime_backend": config["runtime_backend"],
                "implementation_id": config["implementation_id"],
                "anchor_id": config["anchor_id"],
                "scale_value": scale_value,
                "scale_label": scale_label(scale_value),
                "trial_id": trial_id(trial_index_value),
                "trial_index": trial_index_value,
                "node_count": int(config["node_count"]),
                "topology_label": config["topology_label"],
                "micro_batch_size": config.get("micro_batch_size", 8),
                "precision_mode": config.get("precision", plan["defaults"].get("precision", "bf16")),
                "warmup_steps": config.get("warmup_steps", plan["defaults"].get("warmup_steps", 3)),
                "measured_steps": config.get("measured_steps", plan["defaults"].get("measured_steps", 10)),
                "activation_checkpointing": config.get("activation_checkpointing", "disabled"),
                "telemetry_profile": config.get("telemetry_profile", plan["defaults"].get("telemetry_profile")),
                "dcgm_poll_ms": config.get("dcgm_poll_ms", plan["defaults"].get("dcgm_poll_ms", 250)),
                "pipeline_stages": config.get("pipeline_stages"),
                "pipeline_microbatches": config.get("pipeline_microbatches"),
                "tensor_parallel_degree": config.get("tensor_parallel_degree", scale_value if config["mode"] == "tp" else None),
                "effective_data_parallel_degree": batch["effective_data_parallel_degree"],
                "available_pipeline_layer_spec_count": (
                    pp_shape["available_pipeline_layer_spec_count"] if pp_shape is not None else None
                ),
                "launcher_kind": launcher_kind,
                "master_port": master_port,
            },
        }
        return cmd, metadata

    inner = (
        f"export MASTER_ADDR=$(scontrol show hostnames \"$SLURM_JOB_NODELIST\" | head -n1); "
        f"export MASTER_PORT={master_port}; "
        f"torchrun --nnodes={config['node_count']} --nproc_per_node={nproc_per_node} "
        f"--node_rank=$SLURM_NODEID --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT "
        f"{shlex.join(python_args)}"
    )
    cmd = [
        "srun",
        "--nodes",
        str(config["node_count"]),
        "--ntasks",
        str(config["node_count"]),
        "--ntasks-per-node",
        "1",
        "--gpus-per-node",
        str(nproc_per_node),
        "--cpus-per-task",
        str(plan["defaults"].get("cpus_per_task", 24)),
        "--output",
        str(run_dir / "logs" / "worker_%N_rank%t.stdout.log"),
        "--error",
        str(run_dir / "logs" / "worker_%N_rank%t.stderr.log"),
        "bash",
        "-lc",
        inner,
    ]
    metadata = {
        "command": cmd,
        "command_display": shlex.join(cmd),
        "deepspeed_config": str(deepspeed_config_path) if deepspeed_config_path else None,
        "stdout_ref": stdout_ref,
        "stderr_ref": stderr_ref,
        "contract_metadata": {
            "config_id": config_id_for(config["mode"], int(config["node_count"]), scale_value),
            "repeat_id": experiment_repeat_id(trial_index_value),
            "mode": config["mode"],
            "parallelism_type": config["parallelism_type"],
            "runtime_backend": config["runtime_backend"],
            "implementation_id": config["implementation_id"],
            "anchor_id": config["anchor_id"],
            "scale_value": scale_value,
            "scale_label": scale_label(scale_value),
            "trial_id": trial_id(trial_index_value),
            "trial_index": trial_index_value,
            "node_count": int(config["node_count"]),
            "topology_label": config["topology_label"],
            "micro_batch_size": config.get("micro_batch_size", 8),
            "precision_mode": config.get("precision", plan["defaults"].get("precision", "bf16")),
            "warmup_steps": config.get("warmup_steps", plan["defaults"].get("warmup_steps", 3)),
            "measured_steps": config.get("measured_steps", plan["defaults"].get("measured_steps", 10)),
            "activation_checkpointing": config.get("activation_checkpointing", "disabled"),
            "telemetry_profile": config.get("telemetry_profile", plan["defaults"].get("telemetry_profile")),
            "dcgm_poll_ms": config.get("dcgm_poll_ms", plan["defaults"].get("dcgm_poll_ms", 250)),
            "pipeline_stages": config.get("pipeline_stages"),
            "pipeline_microbatches": config.get("pipeline_microbatches"),
            "tensor_parallel_degree": config.get("tensor_parallel_degree", scale_value if config["mode"] == "tp" else None),
            "effective_data_parallel_degree": batch["effective_data_parallel_degree"],
            "available_pipeline_layer_spec_count": (
                pp_shape["available_pipeline_layer_spec_count"] if pp_shape is not None else None
            ),
            "launcher_kind": launcher_kind,
            "master_port": master_port,
        },
    }
    return cmd, metadata


def execute_or_record(command: list[str], metadata: dict[str, Any], manifest_path: Path, execute: bool) -> None:
    metadata["recorded_at"] = utc_now()
    metadata["execute"] = execute
    if execute:
        stdout_handle = None
        stderr_handle = None
        try:
            if metadata.get("stdout_path"):
                stdout_path = Path(metadata["stdout_path"])
                ensure_dir(stdout_path.parent)
                stdout_handle = stdout_path.open("w", encoding="utf-8")
            if metadata.get("stderr_path"):
                stderr_path = Path(metadata["stderr_path"])
                ensure_dir(stderr_path.parent)
                stderr_handle = stderr_path.open("w", encoding="utf-8")
            proc = subprocess.run(
                command,
                cwd=str(ROOT),
                stdout=stdout_handle,
                stderr=stderr_handle,
            )
            metadata["completed_at"] = utc_now()
            metadata["returncode"] = proc.returncode
            if command and command[0] == "srun":
                # Under the controller-side unit-job model, each Slurm job owns one bounded srun.
                # Lingering step bookkeeping is evidence to record, not a reason to fail the job.
                metadata["post_step_release"] = wait_for_slurm_step_release()
            write_json(manifest_path, metadata)
            if proc.returncode != 0:
                raise RuntimeError(f"Launch failed with return code {proc.returncode}: {metadata['command_display']}")
        finally:
            if stdout_handle is not None:
                stdout_handle.close()
            if stderr_handle is not None:
                stderr_handle.close()
    else:
        metadata["returncode"] = None
        write_json(manifest_path, metadata)


def main() -> int:
    args = parse_args()
    runtime_root = Path(args.runtime_root)
    if not runtime_root.is_absolute():
        runtime_root = ROOT / runtime_root
    ensure_dir(runtime_root)
    plan_file = Path(args.plan_file)
    if not plan_file.is_absolute():
        plan_file = ROOT / plan_file
    plan = load_plan(plan_file, args.plan)
    plan["execution_context"] = args.execution_context
    plan["master_port"] = args.master_port
    raw_root = runtime_root / "raw_runs"
    ensure_dir(raw_root)
    export_contract_surface(runtime_root, args.plan, plan_file)
    selected_config_ids = set(args.config_id)
    selected_trial_indices = set(args.trial_index)

    launch_records: list[dict[str, Any]] = []
    for config in plan["configurations"]:
        for scale_value in config["scales"]:
            config_id = config_id_for(config["mode"], int(config["node_count"]), scale_value)
            if selected_config_ids and config_id not in selected_config_ids:
                continue
            config_dir = raw_root / config_id
            for trial_index_value in range(1, config["trial_count"] + 1):
                if selected_trial_indices and trial_index_value not in selected_trial_indices:
                    continue
                run_dir = config_dir / trial_id(trial_index_value)
                ensure_dir(run_dir)
                command, metadata = build_command(config, plan, scale_value, trial_index_value, run_dir)
                execute_or_record(command, metadata, run_dir / "launcher_manifest.json", args.execute)
                launch_records.append(
                    {
                        "anchor_id": config["anchor_id"],
                        "config_id": config_id,
                        "scale_label": scale_label(scale_value),
                        "trial_id": trial_id(trial_index_value),
                        "repeat_id": experiment_repeat_id(trial_index_value),
                        "run_dir": str(run_dir.relative_to(ROOT)).replace("\\", "/"),
                        "command_display": metadata["command_display"],
                    }
                )

    export_contract_surface(runtime_root, args.plan, plan_file)
    write_json(
        runtime_root / "launch_plan_manifest.json",
        {
            "generated_at": utc_now(),
            "plan": args.plan,
            "plan_file": str(plan_file.relative_to(ROOT)).replace("\\", "/"),
            "execution_context": args.execution_context,
            "execute": args.execute,
            "selected_config_ids": sorted(selected_config_ids),
            "selected_trial_indices": sorted(selected_trial_indices),
            "planned_matrix_ref": str((runtime_root / "planned_matrix.json").relative_to(ROOT)).replace("\\", "/"),
            "validator_runs_root": str((runtime_root / "runs").relative_to(ROOT)).replace("\\", "/"),
            "launch_records": launch_records,
        },
    )

    if args.aggregate_after:
        aggregate_cmd = [
            sys.executable,
            str(AGGREGATOR),
            "--runtime-root",
            str(runtime_root),
            "--materialize-after",
        ]
        subprocess.run(aggregate_cmd, cwd=str(ROOT), check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
