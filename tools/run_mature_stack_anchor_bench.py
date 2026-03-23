from __future__ import annotations

import argparse
import json
import os
import socket
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

from runtime_common import (
    FailureReport,
    NvidiaSampler,
    capture_software_provenance,
    capture_text_command,
    ci95,
    command_exists,
    detect_runtime_tools,
    ensure_dir,
    percentile,
    summarize_device_metrics,
    utc_now,
    write_json,
)
from telemetry import (
    DEFAULT_TELEMETRY_PROFILE,
    aggregate_run_telemetry,
    finish_node_telemetry,
    load_telemetry_profile,
    start_node_telemetry,
)
from experiment_validation_common import SCHEMA_VERSION


class TransformerBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size, hidden_size * mlp_ratio)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_size * mlp_ratio, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm1(x)
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        x = residual + attn_out
        residual = x
        x = self.norm2(x)
        x = self.fc2(self.act(self.fc1(x)))
        return residual + x


class TinyTransformerLM(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, num_layers: int, num_heads: int, mlp_ratio: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.blocks = nn.ModuleList(
            [TransformerBlock(hidden_size, num_heads=num_heads, mlp_ratio=mlp_ratio) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return self.head(x)


class EmbeddingPipeLayer(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed(input_ids)


class LMHeadPipeLayer(nn.Module):
    def __init__(self, hidden_size: int, vocab_size: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.norm(hidden_states)
        return self.head(hidden_states)


class SyntheticPipelineIterator:
    def __init__(self, args: argparse.Namespace, device: torch.device, local_batch_size: int) -> None:
        self.args = args
        self.device = device
        self.local_batch_size = local_batch_size

    def __iter__(self) -> "SyntheticPipelineIterator":
        return self

    def __next__(self) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = torch.randint(
            0,
            self.args.vocab_size,
            (self.local_batch_size, self.args.seq_len),
            device=self.device,
        )
        labels = torch.randint(
            0,
            self.args.vocab_size,
            (self.local_batch_size, self.args.seq_len),
            device=self.device,
        )
        return inputs, labels


@dataclass
class RunOutputs:
    step_times_ms: list[float]
    throughputs: list[float]
    losses: list[float]
    collective_ms: float
    max_memory_bytes: float
    profiler_summary: dict[str, Any]
    profiler_trace_ref: str | None
    bandwidth_summary: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["ddp", "tp", "pp"], required=True)
    parser.add_argument("--runtime-backend", choices=["deepspeed", "torch_tp"], required=True)
    parser.add_argument("--anchor-id", required=True)
    parser.add_argument("--parallelism-type", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--scale-label", required=True)
    parser.add_argument("--implementation-id", required=True)
    parser.add_argument("--workload-id", default="transformer_trainstep_v2")
    parser.add_argument("--model-size-label", default="tiny_transformer_mature_stack_v1")
    parser.add_argument("--global-batch-size", type=int, default=64)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--mlp-ratio", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--measured-steps", type=int, default=10)
    parser.add_argument("--activation-checkpointing", default="disabled")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--sampler-poll-ms", type=int, default=250)
    parser.add_argument("--trial-id", required=True)
    parser.add_argument("--trial-index", type=int, required=True)
    parser.add_argument("--repeat-count", type=int, required=True)
    parser.add_argument("--launcher-kind", default="torchrun")
    parser.add_argument("--node-count", type=int, default=1)
    parser.add_argument("--topology-label", default="single_node_h100_sxm")
    parser.add_argument("--deepspeed-config", default="")
    parser.add_argument("--pipeline-stages", type=int, default=2)
    parser.add_argument("--pipeline-microbatches", type=int, default=4)
    parser.add_argument("--tensor-parallel-degree", type=int, default=0)
    parser.add_argument("--enable-torch-profiler", action="store_true")
    parser.add_argument("--write-profiler-trace", action="store_true")
    parser.add_argument("--telemetry-profile", default=str(DEFAULT_TELEMETRY_PROFILE))
    parser.add_argument("--dcgm-poll-ms", type=int, default=250)
    parser.add_argument("--stdout-log-ref", default="")
    parser.add_argument("--stderr-log-ref", default="")
    return parser.parse_args()


def world_size_from_env() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def local_rank_from_env() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def rank_from_env() -> int:
    return int(os.environ.get("RANK", "0"))


def init_torch_dist() -> tuple[int, int, int]:
    if world_size_from_env() == 1 and not dist.is_initialized():
        return 0, 1, local_rank_from_env()
    if not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
    return dist.get_rank(), dist.get_world_size(), int(os.environ.get("LOCAL_RANK", dist.get_rank()))


def gather_max_scalar(value: float, device: torch.device) -> float:
    tensor = torch.tensor([value], device=device, dtype=torch.float64)
    if dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return float(tensor.item())


def gather_max_memory(device: torch.device) -> float:
    value = torch.tensor([float(torch.cuda.max_memory_allocated(device))], device=device, dtype=torch.float64)
    if dist.is_initialized():
        dist.all_reduce(value, op=dist.ReduceOp.MAX)
    return float(value.item())


def measure_collective_ms(device: torch.device, repeats: int = 20, num_elements: int = 1_000_000) -> float:
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return 0.0
    tensor = torch.ones(num_elements, device=device, dtype=torch.float32)
    torch.cuda.synchronize(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    end.record()
    torch.cuda.synchronize(device)
    return float(start.elapsed_time(end) / repeats)


def synthetic_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    inputs = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    labels = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    return inputs, labels


def build_model(args: argparse.Namespace) -> nn.Module:
    return TinyTransformerLM(
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
    )


def configure_tp_model(model: nn.Module, degree: int) -> nn.Module:
    mesh = init_device_mesh("cuda", (degree,))
    plan: dict[str, Any] = {}
    for index, _block in enumerate(model.blocks):
        plan[f"blocks.{index}.fc1"] = ColwiseParallel()
        plan[f"blocks.{index}.fc2"] = RowwiseParallel()
    return parallelize_module(model, device_mesh=mesh, parallelize_plan=plan)


def profiler_context(enabled: bool) -> Any:
    if not enabled:
        return None
    activities = [torch.profiler.ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    return torch.profiler.profile(
        activities=activities,
        record_shapes=False,
        profile_memory=True,
        with_stack=False,
    )


def summarize_profiler(profiler: Any) -> dict[str, Any]:
    if profiler is None:
        return {
            "status": "disabled",
            "communication_cuda_ms": None,
            "compute_cuda_ms": None,
            "communication_share": None,
            "top_ops": [],
        }
    comm_patterns = ("nccl", "all_reduce", "allreduce", "reduce_scatter", "all_gather", "broadcast")
    compute_patterns = ("gemm", "mm", "matmul", "bmm", "layer_norm", "softmax", "gelu", "addmm", "attention")
    comm_cuda_us = 0.0
    compute_cuda_us = 0.0
    total_cuda_us = 0.0
    top_ops: list[dict[str, Any]] = []
    try:
        events = profiler.key_averages()
    except AssertionError as exc:
        return {
            "status": "not_started",
            "communication_cuda_ms": None,
            "compute_cuda_ms": None,
            "total_cuda_ms": None,
            "communication_share": None,
            "top_ops": [],
            "reason": str(exc),
        }
    for event in events:
        key = getattr(event, "key", "")
        cuda_us = float(getattr(event, "self_cuda_time_total", 0.0) or getattr(event, "cuda_time_total", 0.0) or 0.0)
        cpu_us = float(getattr(event, "self_cpu_time_total", 0.0) or getattr(event, "cpu_time_total", 0.0) or 0.0)
        total_cuda_us += cuda_us
        lowered = key.lower()
        if any(pattern in lowered for pattern in comm_patterns):
            comm_cuda_us += cuda_us
        elif any(pattern in lowered for pattern in compute_patterns):
            compute_cuda_us += cuda_us
        top_ops.append(
            {
                "key": key,
                "cuda_time_ms": cuda_us / 1000.0,
                "cpu_time_ms": cpu_us / 1000.0,
            }
        )
    communication_share = None
    if total_cuda_us > 0:
        communication_share = comm_cuda_us / total_cuda_us
    return {
        "status": "captured",
        "communication_cuda_ms": comm_cuda_us / 1000.0,
        "compute_cuda_ms": compute_cuda_us / 1000.0,
        "total_cuda_ms": total_cuda_us / 1000.0,
        "communication_share": communication_share,
        "top_ops": sorted(top_ops, key=lambda item: item["cuda_time_ms"], reverse=True)[:20],
    }


def make_bandwidth_summary(
    tools: dict[str, Any],
    profiler_summary: dict[str, Any],
    profile_id: str | None,
    node_count: int,
) -> dict[str, Any]:
    tool_map = tools["tools"]
    status = "unavailable"
    collector_availability = "absent"
    reason = "No validated bandwidth collector has been confirmed in the current environment."
    if tool_map.get("dcgmi"):
        collector_availability = "hook_ready"
        reason = "dcgmi is present; live-session wrapper can collect bandwidth-related traces once validated."
    elif tool_map.get("nv_nsight_cu_cli") or tool_map.get("nsys"):
        collector_availability = "hook_ready"
        reason = "Profiler tooling is present; live-session wrapper can capture bandwidth-related traces once validated."
    if profiler_summary.get("status") == "captured":
        reason = f"{reason} Torch profiler communication traces were captured in-run."
    return {
        "generated_at": utc_now(),
        "profile_id": profile_id,
        "status": status,
        "collector_availability": collector_availability,
        "reason": reason,
        "avg_memory_bandwidth_gbps": None,
        "bandwidth_aggregate_gbps": {"mean": None, "min": None, "max": None, "sample_count": 0},
        "node_count_expected": node_count,
        "node_count_captured": 0,
        "world_size": world_size_from_env(),
        "local_bandwidth_scope": "unavailable",
        "inter_node_fabric_counter_status": "not_applicable" if node_count == 1 else "unavailable",
        "inter_node_fabric_counter_reason": "No fabric inventory sidecar was produced.",
        "dcgm_counter_status": "missing",
        "evidence_tier": "communication_only" if profiler_summary.get("status") == "captured" else "bounded_unavailable",
        "per_node_results": [],
        "tool_refs": tool_map,
    }


def make_fallback_fabric_inventory(node_count: int, reason: str) -> dict[str, Any]:
    return {
        "generated_at": utc_now(),
        "status": "missing",
        "node_count_expected": node_count,
        "node_count_captured": 0,
        "reason": reason,
        "nodes": [],
    }


def make_fallback_telemetry_capability(
    profile_id: str | None,
    profiler_summary: dict[str, Any],
    tools: dict[str, Any],
    node_count: int,
    reason: str,
) -> dict[str, Any]:
    return {
        "generated_at": utc_now(),
        "profile_id": profile_id,
        "node_count_expected": node_count,
        "node_count_captured": 0,
        "reason": reason,
        "surfaces": {
            "local_bandwidth": {
                "status": "missing",
                "requirement_mode": "strict_numeric",
                "collector": "nvbandwidth",
                "reason": reason,
            },
            "fabric_inventory": {
                "status": "missing",
                "requirement_mode": "required_metadata",
                "collectors": ["nvidia-smi topo -m", "ibv_devinfo -l", "ibstat"],
                "reason": reason,
            },
            "inter_node_fabric_counters": {
                "status": "not_applicable" if node_count == 1 else "missing",
                "requirement_mode": "bounded_if_permission_blocked" if node_count > 1 else "not_applicable",
                "collector": "perfquery",
                "reason": reason,
            },
            "dcgm_counters": {
                "status": "missing",
                "requirement_mode": "advisory_optional",
                "collectors": ["dcgmi", "nv-hostengine"],
                "reason": reason,
            },
            "communication_isolation": {
                "status": profiler_summary.get("status"),
                "requirement_mode": "strict_numeric",
                "collector": "torch_profiler",
                "reason": "Torch profiler produced a summary." if profiler_summary.get("status") == "captured" else reason,
            },
        },
        "tool_refs": tools["tools"],
        "node_refs": {},
    }


def environment_fingerprint(args: argparse.Namespace, world_size: int, telemetry_profile_id: str | None) -> dict[str, Any]:
    nvidia_path = Path(args.output_dir) / "nvidia_smi_inventory.json"
    driver_path = Path(args.output_dir) / "driver_query.json"
    tools_path = Path(args.output_dir) / "runtime_tools.json"
    if command_exists("nvidia-smi"):
        capture_text_command(nvidia_path, ["nvidia-smi", "-L"])
        capture_text_command(driver_path, ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    tools = detect_runtime_tools()
    write_json(tools_path, tools)
    return {
        "captured_at": utc_now(),
        "hostname": socket.gethostname(),
        "world_size": world_size,
        "node_count": args.node_count,
        "topology_label": args.topology_label,
        "mode": args.mode,
        "runtime_backend": args.runtime_backend,
        "telemetry_profile_id": telemetry_profile_id,
        "scale_label": args.scale_label,
        "anchor_id": args.anchor_id,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_job_nodelist": os.environ.get("SLURM_JOB_NODELIST"),
        "master_addr": os.environ.get("MASTER_ADDR"),
        "master_port": os.environ.get("MASTER_PORT"),
        "runtime_tools_ref": "runtime_tools.json",
        "nvidia_smi_inventory_ref": "nvidia_smi_inventory.json" if command_exists("nvidia-smi") else None,
        "driver_query_ref": "driver_query.json" if command_exists("nvidia-smi") else None,
    }


def build_check_payload(args: argparse.Namespace, passed: bool, message: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = {
        "checked_at": utc_now(),
        "anchor_id": args.anchor_id,
        "mode": args.mode,
        "scale_label": args.scale_label,
        "trial_id": args.trial_id,
        "status": "success" if passed else "failed",
        "runtime_backend": args.runtime_backend,
        "message": message,
        "deepspeed_config": args.deepspeed_config or None,
    }
    if extra:
        payload["extra"] = extra
    return payload


def portability_check_payload(
    args: argparse.Namespace,
    tier: str,
    support_quality: str,
    result_status: str,
    message: str,
    runtime_notes: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "checked_at": utc_now(),
        "lane_id": f"LANE-{args.topology_label.upper()}",
        "platform_label": args.topology_label,
        "verification_tier": tier,
        "support_quality": support_quality,
        "check_type": "run" if tier == "run_verified" else "build",
        "result_status": result_status,
        "required_nondefault_changes": runtime_notes or [],
        "log_ref": {"stdout": args.stdout_log_ref or None, "stderr": args.stderr_log_ref or None},
        "evidence_id": f"{args.anchor_id}-{args.scale_label}-{args.trial_id}-portability",
        "notes": [message],
    }


def experiment_scope(node_count: int) -> str:
    return "multi_node" if node_count > 1 else "single_node"


def experiment_config_id(mode: str, node_count: int, device_count: int) -> str:
    return f"{mode}_{experiment_scope(node_count)}_scale_{device_count}"


def experiment_repeat_id(trial_index: int) -> str:
    return f"repeat_{trial_index:02d}"


def run_id_for(anchor_id: str, mode: str, node_count: int, device_count: int, trial_id: str) -> str:
    return f"RUN-{anchor_id}-{experiment_config_id(mode, node_count, device_count)}-{trial_id}"


def baseline_run_id(args: argparse.Namespace, world_size: int) -> str | None:
    if world_size == 1:
        return None
    if args.mode == "ddp":
        if args.node_count == 1:
            return run_id_for("ANCHOR-DP-MATURE", "ddp", 1, 1, "trial01")
        if world_size in {4, 8}:
            return run_id_for("ANCHOR-DP-MATURE", "ddp", 1, world_size, "trial01")
        return run_id_for("ANCHOR-DP-MATURE", "ddp", args.node_count, world_size // 2, "trial01")
    if args.mode == "tp":
        if args.node_count == 1:
            return run_id_for("ANCHOR-TP-MATURE", "tp", 1, 1, "trial01")
        if world_size in {4, 8}:
            return run_id_for("ANCHOR-TP-MATURE", "tp", 1, world_size, "trial01")
        return run_id_for("ANCHOR-TP-MATURE", "tp", args.node_count, world_size // 2, "trial01")
    if args.mode == "pp":
        if args.node_count == 1:
            if world_size == 2:
                return run_id_for("ANCHOR-DP-MATURE", "ddp", 1, 2, "trial01")
            return run_id_for("ANCHOR-PP-MATURE", "pp", 1, world_size // 2, "trial01")
        if world_size in {4, 8}:
            return run_id_for("ANCHOR-PP-MATURE", "pp", 1, world_size, "trial01")
        return run_id_for("ANCHOR-PP-MATURE", "pp", args.node_count, world_size // 2, "trial01")
    return None


def planned_stage_layout(device_count: int, stage_count: int) -> list[dict[str, Any]]:
    if stage_count <= 0 or device_count <= 0:
        return []
    base = device_count // stage_count
    extra = device_count % stage_count
    next_rank = 0
    layout: list[dict[str, Any]] = []
    for stage_index in range(stage_count):
        width = base + (1 if stage_index < extra else 0)
        layout.append(
            {
                "stage_index": stage_index,
                "planned_global_ranks": list(range(next_rank, next_rank + width)),
            }
        )
        next_rank += width
    return layout


def pp_available_pipeline_layer_spec_count(num_layers: int) -> int:
    return num_layers + 2


def pp_runtime_shape_details(args: argparse.Namespace, world_size: int) -> dict[str, int]:
    pipeline_stages = int(args.pipeline_stages)
    if pipeline_stages < 1:
        raise ValueError(f"Invalid PP shape: pipeline_stages must be positive, got {pipeline_stages}.")
    available_layer_specs = pp_available_pipeline_layer_spec_count(int(args.num_layers))
    if pipeline_stages > available_layer_specs:
        raise ValueError(
            "Invalid PP shape: requested pipeline stages exceed the available pipeline layer-spec count: "
            f"pipeline_stages={pipeline_stages}, available_layer_specs={available_layer_specs}, num_layers={args.num_layers}."
        )
    declared_tp_degree = int(args.tensor_parallel_degree or 1)
    divisor = pipeline_stages * declared_tp_degree
    if divisor < 1:
        raise ValueError(f"Invalid PP divisor: {divisor}")
    if world_size % divisor != 0:
        raise ValueError(
            "Invalid PP shape: world size must divide evenly across pipeline/tensor partitions: "
            f"world_size={world_size}, pipeline_stages={pipeline_stages}, tensor_parallel_degree={declared_tp_degree}."
        )
    effective_dp_degree = world_size // divisor
    if effective_dp_degree < 1:
        raise ValueError(
            "Invalid PP shape: effective data-parallel degree must be at least one: "
            f"world_size={world_size}, pipeline_stages={pipeline_stages}, tensor_parallel_degree={declared_tp_degree}."
        )
    return {
        "pipeline_stages": pipeline_stages,
        "available_pipeline_layer_spec_count": available_layer_specs,
        "tensor_parallel_degree": declared_tp_degree,
        "effective_data_parallel_degree": effective_dp_degree,
    }


def pp_schedule_payload(args: argparse.Namespace, world_size: int, status: str) -> dict[str, Any]:
    shape = pp_runtime_shape_details(args, world_size)
    return {
        "generated_at": utc_now(),
        "status": status,
        "paradigm": "pp",
        "runtime_backend": args.runtime_backend,
        "launcher_kind": args.launcher_kind,
        "stage_count": args.pipeline_stages,
        "microbatch_count": args.pipeline_microbatches,
        "device_count": world_size,
        "node_count": args.node_count,
        "scale_label": args.scale_label,
        "effective_data_parallel_degree": shape["effective_data_parallel_degree"],
        "available_pipeline_layer_spec_count": shape["available_pipeline_layer_spec_count"],
        "planned_stage_layout": planned_stage_layout(world_size, args.pipeline_stages),
        "source_refs": {
            "stdout": args.stdout_log_ref or None,
            "stderr": args.stderr_log_ref or None,
            "deepspeed_config": Path(args.deepspeed_config).name if args.deepspeed_config else None,
        },
    }


def bandwidth_metrics_payload(summary: dict[str, Any]) -> dict[str, Any]:
    mean_gbps = summary.get("avg_memory_bandwidth_gbps")
    return {
        "generated_at": utc_now(),
        "profile_id": summary.get("profile_id"),
        "status": summary.get("status"),
        "reason": summary.get("reason"),
        "mean_gbps": mean_gbps,
        "aggregate": {"mean_gbps": mean_gbps},
        "bandwidth_aggregate_gbps": {"mean": mean_gbps},
        "bandwidth_evidence_tier": summary.get("evidence_tier"),
        "local_bandwidth_scope": summary.get("local_bandwidth_scope"),
        "node_count_expected": summary.get("node_count_expected"),
        "node_count_captured": summary.get("node_count_captured"),
        "inter_node_fabric_counter_status": summary.get("inter_node_fabric_counter_status"),
        "tool_refs": summary.get("tool_refs"),
    }


def communication_metrics_payload(summary: dict[str, Any], collective_ms: float) -> dict[str, Any]:
    compute_ms = summary.get("compute_cuda_ms")
    communication_ms = summary.get("communication_cuda_ms")
    return {
        "generated_at": utc_now(),
        "status": summary.get("status"),
        "compute_time_ms_mean": compute_ms,
        "communication_time_ms_mean": communication_ms,
        "overlap_fraction_mean": summary.get("overlap_fraction_mean"),
        "aggregate": {
            "compute_time_ms_mean": compute_ms,
            "communication_time_ms_mean": communication_ms,
            "overlap_fraction_mean": summary.get("overlap_fraction_mean"),
        },
        "collective_proxy_ms": collective_ms,
        "communication_share": summary.get("communication_share"),
    }


def profiler_trace_index_payload(profiler_trace_ref: str) -> dict[str, Any]:
    return {
        "generated_at": utc_now(),
        "status": "present",
        "trace_files": [
            {
                "path": profiler_trace_ref,
                "format": "chrome_trace",
            }
        ],
    }


def run_manifest_payload(
    args: argparse.Namespace,
    world_size: int,
    status: str,
    failure_report_name: str | None,
    profiler_trace_ref: str | None,
    bandwidth_summary: dict[str, Any],
    telemetry_capability: dict[str, Any],
) -> dict[str, Any]:
    pp_shape = pp_runtime_shape_details(args, world_size) if args.mode == "pp" else None
    return {
        "run_id": run_id_for(
            args.anchor_id,
            args.mode,
            args.node_count,
            world_size,
            args.trial_id,
        ),
        "run_family_id": f"FAMILY-{args.anchor_id}-OBSERVED-V1",
        "anchor_id": args.anchor_id,
        "packet_id": f"anchor_case_{args.anchor_id.lower().replace('-', '_')}",
        "mode_indicator": "observed",
        "parallelism_type": args.parallelism_type,
        "scale_label": args.scale_label,
        "trial_id": args.trial_id,
        "trial_index": args.trial_index,
        "repeat_id": experiment_repeat_id(args.trial_index),
        "repeat_count": args.repeat_count,
        "device_count": world_size,
        "node_count": args.node_count,
        "config_id": experiment_config_id(args.mode, args.node_count, world_size),
        "topology_label": args.topology_label,
        "baseline_run_id": baseline_run_id(args, world_size),
        "workload_id": args.workload_id,
        "implementation_id": args.implementation_id,
        "framework_stack": {
            "framework_name": "pytorch",
            "framework_version": torch.__version__,
            "launcher_name": args.launcher_kind,
            "launcher_mode": args.runtime_backend,
            "runtime_name": args.runtime_backend,
            "runtime_version": None,
            "container_or_env_id": os.environ.get("CONDA_DEFAULT_ENV", "system_python"),
            "cuda_or_platform_stack": args.topology_label,
        },
        "quality_guardrail": {
            "model_family": "transformer",
            "model_size_label": args.model_size_label,
            "optimizer_family": "adamw",
            "sequence_length": args.seq_len,
            "precision_mode": args.precision,
            "checkpointing_mode": args.activation_checkpointing,
            "warmup_steps": args.warmup_steps,
            "measured_steps": args.measured_steps,
            "seed": args.seed,
        },
        "mature_stack": {
            "runtime_backend": args.runtime_backend,
            "deepspeed_config": args.deepspeed_config or None,
            "pipeline_stages": args.pipeline_stages if args.mode == "pp" else None,
            "pipeline_microbatches": args.pipeline_microbatches if args.mode == "pp" else None,
            "tensor_parallel_degree": args.tensor_parallel_degree if args.mode == "tp" else None,
            "effective_data_parallel_degree": (
                pp_shape["effective_data_parallel_degree"] if pp_shape is not None else None
            ),
            "available_pipeline_layer_spec_count": (
                pp_shape["available_pipeline_layer_spec_count"] if pp_shape is not None else None
            ),
        },
        "telemetry_bundle_version": "telemetry_v1",
        "deterministic_contract_version": "engine_reference_contract_v1",
        "status": status,
        "artifact_refs": {
            "environment_fingerprint": "environment_fingerprint.json",
            "software_provenance": "software_provenance.json",
            "build_check": "build_check.json",
            "portability_check": "portability_check.json",
            "summary_metrics": "summary_metrics.json",
            "step_metrics": "step_metrics.csv",
            "device_metrics": "device_metrics.csv",
            "communication_profile": "communication_profile.json",
            "bandwidth_capture": "bandwidth_capture.json",
            "communication_metrics": "communication_metrics.json",
            "bandwidth_metrics": "bandwidth_metrics.json",
            "telemetry_capability": "telemetry_capability.json",
            "fabric_inventory": "fabric_inventory.json",
            "dcgm_metrics": "dcgm_metrics.json",
            "profiler_trace_index": "profiler_trace_index.json" if profiler_trace_ref else None,
            "profiler_trace": profiler_trace_ref,
            "pp_schedule": "pp_schedule.json" if args.mode == "pp" else None,
            "failure_report": failure_report_name,
        },
        "experiment_contract": {
            "schema_version": SCHEMA_VERSION,
            "config_id": experiment_config_id(args.mode, args.node_count, world_size),
            "repeat_id": experiment_repeat_id(args.trial_index),
            "compatibility_surface_dir": (
                f"runs/{experiment_config_id(args.mode, args.node_count, world_size)}/"
                f"repeats/{experiment_repeat_id(args.trial_index)}"
            ),
        },
        "portability_claim_scope": "run_only" if status == "success" else "explicit_failure",
        "sustainability_claim_scope": (
            "bandwidth_complete"
            if bandwidth_summary.get("evidence_tier") == "bandwidth_complete"
            else "bounded_unavailable"
        ),
        "telemetry_evidence_tier": bandwidth_summary.get("evidence_tier"),
        "telemetry_profile_id": telemetry_capability.get("profile_id"),
        "allowed_merge_scope": "merge_partial_only",
    }


def write_step_metrics(path: Path, outputs: RunOutputs) -> None:
    import csv

    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as handle:
        csv_writer = csv.writer(handle)
        csv_writer.writerow(["measured_step_index", "step_time_ms", "throughput_tokens_per_s", "loss"])
        for idx, (step_ms, throughput, loss) in enumerate(
            zip(outputs.step_times_ms, outputs.throughputs, outputs.losses, strict=True),
            start=1,
        ):
            csv_writer.writerow([idx, f"{step_ms:.6f}", f"{throughput:.6f}", f"{loss:.6f}"])


def write_summary_metrics(
    path: Path,
    args: argparse.Namespace,
    world_size: int,
    outputs: RunOutputs,
    avg_power: float | None,
    max_power: float | None,
    sampler_error: str | None,
    telemetry_capability: dict[str, Any],
) -> None:
    runtime_ci = ci95(outputs.step_times_ms)
    throughput_ci = ci95(outputs.throughputs)
    runtime_tensor = torch.tensor(outputs.step_times_ms, dtype=torch.float64)
    throughput_tensor = torch.tensor(outputs.throughputs, dtype=torch.float64)
    payload = {
        "generated_at": utc_now(),
        "anchor_id": args.anchor_id,
        "run_id": f"RUN-{args.anchor_id}-{args.scale_label}-{args.trial_id}",
        "scale_label": args.scale_label,
        "trial_id": args.trial_id,
        "trial_index": args.trial_index,
        "device_count": world_size,
        "node_count": args.node_count,
        "runtime_backend": args.runtime_backend,
        "runtime_aggregate_ms": {
            "mean": runtime_tensor.mean().item(),
            "median": runtime_tensor.median().item(),
            "std": runtime_tensor.std(unbiased=False).item() if len(outputs.step_times_ms) > 1 else 0.0,
            "p95": percentile(outputs.step_times_ms, 0.95),
            "ci95_low": runtime_ci[0],
            "ci95_high": runtime_ci[1],
            "sample_count": len(outputs.step_times_ms),
        },
        "throughput_aggregate_tokens_per_s": {
            "mean": throughput_tensor.mean().item(),
            "median": throughput_tensor.median().item(),
            "std": throughput_tensor.std(unbiased=False).item() if len(outputs.throughputs) > 1 else 0.0,
            "p95": percentile(outputs.throughputs, 0.95),
            "ci95_low": throughput_ci[0],
            "ci95_high": throughput_ci[1],
            "sample_count": len(outputs.throughputs),
        },
        "power_aggregate_watts": {"mean": avg_power, "max": max_power},
        "memory_aggregate": {"peak_gpu_memory_bytes": outputs.max_memory_bytes},
        "communication_profile": outputs.profiler_summary,
        "collective_proxy_ms": outputs.collective_ms,
        "telemetry_completeness_flags": {
            "power_samples_present": avg_power is not None,
            "device_samples_present": True,
            "bandwidth_metric_present": outputs.bandwidth_summary["avg_memory_bandwidth_gbps"] is not None,
            "communication_profile_present": outputs.profiler_summary["status"] == "captured",
            "fabric_inventory_present": True,
            "telemetry_capability_present": True,
            "dcgm_metrics_present": telemetry_capability.get("surfaces", {}).get("dcgm_counters", {}).get("status") not in {None, "missing"},
            "sampler_error": sampler_error,
        },
        "bandwidth_summary": outputs.bandwidth_summary,
        "telemetry_evidence_tier": outputs.bandwidth_summary.get("evidence_tier"),
        "telemetry_profile_id": telemetry_capability.get("profile_id"),
        "raw_file_refs": {
            "step_metrics": "step_metrics.csv",
            "device_metrics": "device_metrics.csv",
            "communication_profile": "communication_profile.json",
            "bandwidth_capture": "bandwidth_capture.json",
            "communication_metrics": "communication_metrics.json",
            "bandwidth_metrics": "bandwidth_metrics.json",
            "telemetry_capability": "telemetry_capability.json",
            "fabric_inventory": "fabric_inventory.json",
            "dcgm_metrics": "dcgm_metrics.json",
            "profiler_trace_index": "profiler_trace_index.json" if outputs.profiler_trace_ref else None,
            "profiler_trace": outputs.profiler_trace_ref,
        },
    }
    write_json(path, payload)


def loss_fn(logits: torch.Tensor, labels: torch.Tensor, vocab_size: int) -> torch.Tensor:
    criterion = nn.CrossEntropyLoss()
    return criterion(logits.reshape(-1, vocab_size), labels.reshape(-1))


def deepspeed_versions() -> dict[str, Any]:
    try:
        import deepspeed  # type: ignore
    except Exception as exc:
        return {"available": False, "error": str(exc)}
    return {"available": True, "version": getattr(deepspeed, "__version__", None)}


def initialize_deepspeed_model(
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[Any, int, int, dict[str, Any]]:
    import deepspeed  # type: ignore

    if not args.deepspeed_config:
        raise ValueError("DeepSpeed mode requires --deepspeed-config")
    config = json.loads(Path(args.deepspeed_config).read_text(encoding="utf-8"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    runtime_notes: dict[str, Any] = {"deepspeed_version": getattr(deepspeed, "__version__", None)}

    if args.mode == "pp":
        from deepspeed.pipe import LayerSpec, PipelineModule  # type: ignore

        shape = pp_runtime_shape_details(args, world_size_from_env())
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
        deepspeed.init_distributed(dist_backend=backend)
        layers: list[Any] = [LayerSpec(EmbeddingPipeLayer, args.vocab_size, args.hidden_size)]
        for _ in range(args.num_layers):
            layers.append(LayerSpec(TransformerBlock, args.hidden_size, args.num_heads, args.mlp_ratio))
        layers.append(LayerSpec(LMHeadPipeLayer, args.hidden_size, args.vocab_size))
        model = PipelineModule(
            layers=layers,
            loss_fn=lambda outputs, labels: loss_fn(outputs, labels, args.vocab_size),
            num_stages=args.pipeline_stages,
            partition_method="parameters",
            activation_checkpoint_interval=0,
        )
        optimizer = torch.optim.AdamW(
            (param for param in model.parameters() if param.requires_grad),
            lr=args.learning_rate,
            foreach=False,
        )
        engine, _, _, _ = deepspeed.initialize(
            model=model,
            model_parameters=[param for param in model.parameters() if param.requires_grad],
            optimizer=optimizer,
            config=config,
        )
        runtime_notes["pipeline_stages"] = args.pipeline_stages
        runtime_notes["pipeline_microbatches"] = args.pipeline_microbatches
        runtime_notes["effective_data_parallel_degree"] = shape["effective_data_parallel_degree"]
        runtime_notes["available_pipeline_layer_spec_count"] = shape["available_pipeline_layer_spec_count"]
        return engine, rank, local_rank, runtime_notes

    model = build_model(args).to(device)
    optimizer = torch.optim.AdamW(
        (param for param in model.parameters() if param.requires_grad),
        lr=args.learning_rate,
        foreach=False,
    )
    engine, _, _, _ = deepspeed.initialize(
        model=model,
        model_parameters=[param for param in model.parameters() if param.requires_grad],
        optimizer=optimizer,
        config=config,
    )
    return engine, rank, local_rank, runtime_notes


def run_deepspeed_training(args: argparse.Namespace, profiler: Any) -> tuple[RunOutputs, dict[str, Any]]:
    local_rank = local_rank_from_env()
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    engine, rank, _local_rank, runtime_notes = initialize_deepspeed_model(args, device)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_batch = args.micro_batch_size
    global_tokens = args.global_batch_size * args.seq_len
    step_times_ms: list[float] = []
    throughputs: list[float] = []
    losses: list[float] = []
    total_steps = args.warmup_steps + args.measured_steps
    data_iter = SyntheticPipelineIterator(args, device, local_batch)
    torch.cuda.reset_peak_memory_stats(device)
    if profiler is not None:
        profiler.__enter__()
    for step_idx in range(total_steps):
        if args.mode == "pp":
            torch.cuda.synchronize(device)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            loss = engine.train_batch(data_iter=data_iter)
            end.record()
            torch.cuda.synchronize(device)
            step_ms = float(start.elapsed_time(end))
            reduced_loss = float(loss.detach().item() if hasattr(loss, "detach") else loss)
        else:
            inputs, labels = next(data_iter)
            engine.zero_grad()
            torch.cuda.synchronize(device)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            logits = engine(inputs)
            loss = loss_fn(logits, labels, args.vocab_size)
            engine.backward(loss)
            engine.step()
            end.record()
            torch.cuda.synchronize(device)
            step_ms = float(start.elapsed_time(end))
            reduced_loss = float(loss.detach().item())
        if profiler is not None and step_idx >= args.warmup_steps:
            profiler.step()
        if step_idx >= args.warmup_steps and rank == 0:
            step_times_ms.append(step_ms)
            throughputs.append(global_tokens / (step_ms / 1000.0))
            losses.append(reduced_loss)
    if profiler is not None:
        profiler.__exit__(None, None, None)
    collective_ms = 0.0
    if dist.is_initialized():
        collective_ms = measure_collective_ms(device)
    max_memory_bytes = gather_max_memory(device) if dist.is_initialized() else float(torch.cuda.max_memory_allocated(device))
    profiler_summary = summarize_profiler(profiler)
    profiler_trace_ref = None
    if profiler is not None and args.write_profiler_trace and rank == 0:
        profiler_trace_ref = "profiler_trace.json"
        profiler.export_chrome_trace(str(Path(args.output_dir) / profiler_trace_ref))
    outputs = RunOutputs(
        step_times_ms=step_times_ms,
        throughputs=throughputs,
        losses=losses,
        collective_ms=collective_ms,
        max_memory_bytes=max_memory_bytes,
        profiler_summary=profiler_summary,
        profiler_trace_ref=profiler_trace_ref,
        bandwidth_summary=make_bandwidth_summary(
            detect_runtime_tools(),
            profiler_summary,
            None,
            args.node_count,
        ),
    )
    return outputs, runtime_notes


def run_torch_tp_training(args: argparse.Namespace, profiler: Any) -> tuple[RunOutputs, dict[str, Any]]:
    rank, world_size, local_rank = init_torch_dist()
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    degree = args.tensor_parallel_degree or world_size
    model = build_model(args).to(device)
    model = configure_tp_model(model, degree)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, foreach=False)
    torch.cuda.reset_peak_memory_stats(device)
    step_times_ms: list[float] = []
    throughputs: list[float] = []
    losses: list[float] = []
    total_steps = args.warmup_steps + args.measured_steps
    if profiler is not None:
        profiler.__enter__()
    for step_idx in range(total_steps):
        inputs, labels = synthetic_batch(args.micro_batch_size, args.seq_len, args.vocab_size, device)
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16 if args.precision == "bf16" else torch.float16):
            logits = model(inputs)
            loss = loss_fn(logits, labels, args.vocab_size)
        loss.backward()
        optimizer.step()
        end.record()
        torch.cuda.synchronize(device)
        step_ms = float(start.elapsed_time(end))
        reduced_loss = gather_max_scalar(float(loss.detach().item()), device)
        if profiler is not None and step_idx >= args.warmup_steps:
            profiler.step()
        if step_idx >= args.warmup_steps and rank == 0:
            step_times_ms.append(step_ms)
            throughputs.append((args.global_batch_size * args.seq_len) / (step_ms / 1000.0))
            losses.append(reduced_loss)
    if profiler is not None:
        profiler.__exit__(None, None, None)
    collective_ms = measure_collective_ms(device)
    max_memory_bytes = gather_max_memory(device)
    profiler_summary = summarize_profiler(profiler)
    profiler_trace_ref = None
    if profiler is not None and args.write_profiler_trace and rank == 0:
        profiler_trace_ref = "profiler_trace.json"
        profiler.export_chrome_trace(str(Path(args.output_dir) / profiler_trace_ref))
    outputs = RunOutputs(
        step_times_ms=step_times_ms,
        throughputs=throughputs,
        losses=losses,
        collective_ms=collective_ms,
        max_memory_bytes=max_memory_bytes,
        profiler_summary=profiler_summary,
        profiler_trace_ref=profiler_trace_ref,
        bandwidth_summary=make_bandwidth_summary(
            detect_runtime_tools(),
            profiler_summary,
            None,
            args.node_count,
        ),
    )
    return outputs, {"tensor_parallel_degree": degree, "runtime_backend_detail": "torch.distributed.tensor.parallel"}


def write_failure(output_dir: Path, report: FailureReport) -> None:
    write_json(output_dir / "failure_report.json", report.to_json())


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)
    rank = rank_from_env()
    world_size = world_size_from_env()
    telemetry_profile = load_telemetry_profile(args.telemetry_profile)
    current_local_rank = local_rank_from_env()
    telemetry_context: dict[str, Any] | None = None
    if torch.cuda.is_available() and current_local_rank == 0:
        telemetry_context = start_node_telemetry(
            output_dir=output_dir,
            profile=telemetry_profile,
            visible_gpu_count=torch.cuda.device_count(),
            dcgm_poll_ms=args.dcgm_poll_ms,
        )
    if rank == 0:
        if args.mode == "pp":
            write_json(output_dir / "pp_schedule.json", pp_schedule_payload(args, world_size, "planned"))
        write_json(
            output_dir / "environment_fingerprint.json",
            environment_fingerprint(args, world_size, telemetry_profile.get("profile_id")),
        )
        capture_software_provenance(output_dir / "software_provenance.json", args.runtime_backend)
        build_extra = {
            "runtime_versions": deepspeed_versions() if args.runtime_backend == "deepspeed" else {"available": True, "version": "torch_tp_companion"},
            "runtime_tools_ref": "runtime_tools.json",
            "telemetry_profile_id": telemetry_profile.get("profile_id"),
        }
        write_json(
            output_dir / "build_check.json",
            build_check_payload(args, True, "imports and launch env captured successfully", build_extra),
        )
        write_json(
            output_dir / "portability_check.json",
            portability_check_payload(args, "build_verified", "partial", "build_ok", "launch environment captured"),
        )

    sampler: NvidiaSampler | None = None
    profiler = profiler_context(args.enable_torch_profiler)
    runtime_notes: dict[str, Any] = {}
    try:
        if rank == 0:
            sampler = NvidiaSampler(output_dir / "device_metrics.csv", args.sampler_poll_ms / 1000.0, world_size)
            sampler.start()
        if args.runtime_backend == "deepspeed":
            outputs, runtime_notes = run_deepspeed_training(args, profiler)
        elif args.runtime_backend == "torch_tp":
            outputs, runtime_notes = run_torch_tp_training(args, profiler)
        else:
            raise ValueError(f"Unsupported runtime backend: {args.runtime_backend}")

        if telemetry_context is not None:
            finish_node_telemetry(telemetry_context)
        if dist.is_initialized():
            dist.barrier()

        if rank == 0:
            if sampler is not None:
                sampler.stop()
                sampler.join(timeout=5)
            telemetry_bundle = aggregate_run_telemetry(
                output_dir=output_dir,
                profile=telemetry_profile,
                world_size=world_size,
                node_count=args.node_count,
                profiler_summary=outputs.profiler_summary,
            )
            outputs.bandwidth_summary = telemetry_bundle["bandwidth_summary"]
            write_step_metrics(output_dir / "step_metrics.csv", outputs)
            avg_power, max_power = summarize_device_metrics(output_dir / "device_metrics.csv", world_size)
            write_json(output_dir / "communication_profile.json", outputs.profiler_summary)
            write_json(output_dir / "fabric_inventory.json", telemetry_bundle["fabric_inventory"])
            write_json(output_dir / "telemetry_capability.json", telemetry_bundle["telemetry_capability"])
            write_json(output_dir / "dcgm_metrics.json", telemetry_bundle["dcgm_metrics"])
            write_json(output_dir / "bandwidth_capture.json", outputs.bandwidth_summary)
            write_json(
                output_dir / "communication_metrics.json",
                communication_metrics_payload(outputs.profiler_summary, outputs.collective_ms),
            )
            write_json(
                output_dir / "bandwidth_metrics.json",
                bandwidth_metrics_payload(outputs.bandwidth_summary),
            )
            if outputs.profiler_trace_ref:
                write_json(
                    output_dir / "profiler_trace_index.json",
                    profiler_trace_index_payload(outputs.profiler_trace_ref),
                )
            if args.mode == "pp":
                write_json(output_dir / "pp_schedule.json", pp_schedule_payload(args, world_size, "success"))
            write_summary_metrics(
                output_dir / "summary_metrics.json",
                args,
                world_size,
                outputs,
                avg_power,
                max_power,
                sampler.error if sampler else None,
                telemetry_bundle["telemetry_capability"],
            )
            write_json(
                output_dir / "portability_check.json",
                portability_check_payload(
                    args,
                    "run_verified",
                    "native" if args.runtime_backend == "deepspeed" else "partial",
                    "success",
                    f"{args.runtime_backend} run completed",
                    runtime_notes.get("required_nondefault_changes", []),
                ),
            )
            write_json(
                output_dir / "run_manifest.json",
                run_manifest_payload(
                    args,
                    world_size,
                    "success",
                    None,
                    outputs.profiler_trace_ref,
                    outputs.bandwidth_summary,
                    telemetry_bundle["telemetry_capability"],
                ),
            )
        return 0
    except Exception as exc:
        if telemetry_context is not None:
            try:
                finish_node_telemetry(telemetry_context)
            except Exception:
                pass
        if dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
        if rank == 0:
            if sampler is not None:
                sampler.stop()
                sampler.join(timeout=5)
            profiler_summary = summarize_profiler(profiler)
            tools = detect_runtime_tools()
            try:
                telemetry_bundle = aggregate_run_telemetry(
                    output_dir=output_dir,
                    profile=telemetry_profile,
                    world_size=world_size,
                    node_count=args.node_count,
                    profiler_summary=profiler_summary,
                )
                bandwidth_summary = telemetry_bundle["bandwidth_summary"]
                telemetry_capability = telemetry_bundle["telemetry_capability"]
                fabric_inventory = telemetry_bundle["fabric_inventory"]
                dcgm_metrics = telemetry_bundle["dcgm_metrics"]
            except Exception as telemetry_exc:
                bandwidth_summary = make_bandwidth_summary(
                    tools,
                    profiler_summary,
                    telemetry_profile.get("profile_id"),
                    args.node_count,
                )
                telemetry_capability = make_fallback_telemetry_capability(
                    telemetry_profile.get("profile_id"),
                    profiler_summary,
                    tools,
                    args.node_count,
                    f"Telemetry aggregation failed: {telemetry_exc}",
                )
                fabric_inventory = make_fallback_fabric_inventory(
                    args.node_count,
                    f"Telemetry aggregation failed: {telemetry_exc}",
                )
                dcgm_metrics = {
                    "generated_at": utc_now(),
                    "status": "missing",
                    "reason": f"Telemetry aggregation failed: {telemetry_exc}",
                    "node_refs": [],
                }
            report = FailureReport(
                failed_at=utc_now(),
                phase="run_training",
                error_class=exc.__class__.__name__,
                error_message=str(exc),
                traceback_text=traceback.format_exc(),
                runtime_backend=args.runtime_backend,
                launcher_kind=args.launcher_kind,
                stdout_log_ref=args.stdout_log_ref or None,
                stderr_log_ref=args.stderr_log_ref or None,
                context={
                    "anchor_id": args.anchor_id,
                    "scale_label": args.scale_label,
                    "trial_id": args.trial_id,
                    "mode": args.mode,
                    "node_count": args.node_count,
                    "pipeline_stages": args.pipeline_stages if args.mode == "pp" else None,
                    "pipeline_microbatches": args.pipeline_microbatches if args.mode == "pp" else None,
                    "tensor_parallel_degree": args.tensor_parallel_degree if args.mode == "tp" else None,
                },
            )
            write_failure(output_dir, report)
            write_json(output_dir / "communication_profile.json", profiler_summary)
            write_json(output_dir / "fabric_inventory.json", fabric_inventory)
            write_json(output_dir / "telemetry_capability.json", telemetry_capability)
            write_json(output_dir / "dcgm_metrics.json", dcgm_metrics)
            write_json(output_dir / "bandwidth_capture.json", bandwidth_summary)
            write_json(
                output_dir / "communication_metrics.json",
                communication_metrics_payload(profiler_summary, 0.0),
            )
            write_json(
                output_dir / "bandwidth_metrics.json",
                bandwidth_metrics_payload(bandwidth_summary),
            )
            if args.mode == "pp":
                write_json(output_dir / "pp_schedule.json", pp_schedule_payload(args, world_size, "run_failed"))
            write_json(
                output_dir / "run_manifest.json",
                run_manifest_payload(
                    args,
                    world_size,
                    "run_failed",
                    "failure_report.json",
                    None,
                    bandwidth_summary,
                    telemetry_capability,
                ),
            )
            write_json(
                output_dir / "portability_check.json",
                portability_check_payload(args, "explicit_failure", "unsupported", "failed", str(exc)),
            )
        raise
    finally:
        if dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
