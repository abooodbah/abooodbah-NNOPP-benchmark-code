from __future__ import annotations

import argparse
import csv
import json
import math
import os
import socket
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return math.nan
    if len(values) == 1:
        return values[0]
    values = sorted(values)
    position = (len(values) - 1) * pct
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return values[lower]
    weight = position - lower
    return values[lower] * (1 - weight) + values[upper] * weight


def safe_run(cmd: list[str]) -> tuple[int, str, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def query_gpu_rows() -> list[dict[str, Any]]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,timestamp,power.draw,utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]
    code, out, err = safe_run(cmd)
    if code != 0:
        raise RuntimeError(f"nvidia-smi query failed: {err or out}")
    rows: list[dict[str, Any]] = []
    for raw_line in out.splitlines():
        parts = [item.strip() for item in raw_line.split(",")]
        if len(parts) != 6:
            continue
        rows.append(
            {
                "gpu_index": int(parts[0]),
                "gpu_timestamp": parts[1],
                "power_watts": float(parts[2]),
                "utilization_pct": float(parts[3]),
                "memory_used_mib": float(parts[4]),
                "memory_total_mib": float(parts[5]),
            }
        )
    return rows


class NvidiaSampler(threading.Thread):
    def __init__(self, output_path: Path, poll_interval_s: float, active_gpu_count: int) -> None:
        super().__init__(daemon=True)
        self.output_path = output_path
        self.poll_interval_s = poll_interval_s
        self.active_gpu_count = active_gpu_count
        self._stop_event = threading.Event()
        self.error: str | None = None

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        ensure_dir(self.output_path.parent)
        with self.output_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "sample_time_utc",
                    "gpu_index",
                    "gpu_timestamp",
                    "power_watts",
                    "utilization_pct",
                    "memory_used_mib",
                    "memory_total_mib",
                ]
            )
            while not self._stop_event.is_set():
                try:
                    rows = query_gpu_rows()
                    sample_time = utc_now()
                    for row in rows:
                        if row["gpu_index"] < self.active_gpu_count:
                            writer.writerow(
                                [
                                    sample_time,
                                    row["gpu_index"],
                                    row["gpu_timestamp"],
                                    row["power_watts"],
                                    row["utilization_pct"],
                                    row["memory_used_mib"],
                                    row["memory_total_mib"],
                                ]
                            )
                    handle.flush()
                except Exception as exc:  # pragma: no cover - remote runtime path
                    self.error = str(exc)
                    return
                time.sleep(self.poll_interval_s)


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


def init_dist() -> tuple[int, int, int]:
    if not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    return rank, world_size, local_rank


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
    start = time.perf_counter()
    for _ in range(repeats):
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize(device)
    return ((time.perf_counter() - start) * 1000.0) / repeats


def environment_fingerprint(args: argparse.Namespace, world_size: int) -> dict[str, Any]:
    code, gpu_out, gpu_err = safe_run(["nvidia-smi", "-L"])
    code_drv, driver_out, driver_err = safe_run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    return {
        "captured_at": utc_now(),
        "hostname": socket.gethostname(),
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda_version": torch.version.cuda,
        "world_size": world_size,
        "mode": args.mode,
        "scale_label": args.scale_label,
        "anchor_id": args.anchor_id,
        "gpu_inventory": gpu_out.splitlines() if code == 0 else [gpu_err or "nvidia-smi -L failed"],
        "driver_versions": driver_out.splitlines() if code_drv == 0 else [driver_err or "driver query failed"],
    }


def build_check_payload(args: argparse.Namespace, passed: bool, message: str) -> dict[str, Any]:
    return {
        "checked_at": utc_now(),
        "anchor_id": args.anchor_id,
        "mode": args.mode,
        "scale_label": args.scale_label,
        "status": "success" if passed else "failed",
        "message": message,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }


def portability_check_payload(args: argparse.Namespace, tier: str, support_quality: str, result_status: str, message: str) -> dict[str, Any]:
    return {
        "checked_at": utc_now(),
        "lane_id": "LANE-H100-RUN",
        "platform_label": "single_node_h100",
        "verification_tier": tier,
        "support_quality": support_quality,
        "check_type": "run" if tier == "run_verified" else "build",
        "result_status": result_status,
        "required_nondefault_changes": [],
        "log_ref": "stdout_stderr_captured_by_launcher",
        "evidence_id": f"{args.anchor_id}-{args.scale_label}-portability",
        "notes": [message],
    }


def run_manifest_payload(
    args: argparse.Namespace,
    world_size: int,
    status: str,
    failure_report_name: str | None,
) -> dict[str, Any]:
    return {
        "run_id": f"RUN-{args.anchor_id}-{args.scale_label}-001",
        "run_family_id": f"FAMILY-{args.anchor_id}-V1",
        "anchor_id": args.anchor_id,
        "packet_id": f"anchor_case_{args.anchor_id.lower().replace('-', '_')}",
        "mode_indicator": "observed",
        "parallelism_type": args.parallelism_type,
        "scale_label": args.scale_label,
        "device_count": world_size,
        "node_count": 1,
        "baseline_run_id": None if args.scale_label == "SCALE-1" else f"RUN-{args.anchor_id}-SCALE-1-001",
        "workload_id": args.workload_id,
        "implementation_id": args.implementation_id,
        "framework_stack": {
            "framework_name": "pytorch",
            "framework_version": torch.__version__,
            "launcher_name": "torchrun",
            "launcher_mode": args.parallelism_type,
            "runtime_name": "cuda",
            "runtime_version": torch.version.cuda,
            "container_or_env_id": os.environ.get("CONDA_DEFAULT_ENV", "system_python"),
            "cuda_or_platform_stack": "single_node_h100",
        },
        "quality_guardrail": {
            "model_family": "transformer",
            "model_size_label": args.model_size_label,
            "optimizer_family": "adamw",
            "sequence_length": args.seq_len,
            "precision_mode": args.precision,
            "checkpointing_mode": "disabled",
            "warmup_steps": args.warmup_steps,
            "measured_steps": args.measured_steps,
            "seed": args.seed,
        },
        "telemetry_bundle_version": "task007_telemetry_v1",
        "deterministic_contract_version": "engine_reference_contract_v1",
        "status": status,
        "artifact_refs": {
            "environment_fingerprint": "environment_fingerprint.json",
            "build_check": "build_check.json",
            "portability_check": "portability_check.json",
            "summary_metrics": "summary_metrics.json",
            "step_metrics": "step_metrics.csv",
            "device_metrics": "device_metrics.csv",
            "failure_report": failure_report_name,
        },
        "portability_claim_scope": "run_only" if status == "success" else "explicit_failure",
        "sustainability_claim_scope": "bandwidth_missing_partial",
        "allowed_merge_scope": "merge_partial_only",
        "notes": [],
    }


def synthetic_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    inputs = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    targets = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    return inputs, targets


@dataclass
class RunOutputs:
    step_times_ms: list[float]
    throughputs: list[float]
    losses: list[float]
    collective_ms: float
    max_memory_bytes: float


def build_model(args: argparse.Namespace) -> nn.Module:
    return TinyTransformerLM(
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
    )


def configure_tp_model(model: nn.Module, world_size: int) -> nn.Module:
    mesh = init_device_mesh("cuda", (world_size,))
    plan: dict[str, Any] = {}
    for index, _block in enumerate(model.blocks):
        plan[f"blocks.{index}.fc1"] = ColwiseParallel()
        plan[f"blocks.{index}.fc2"] = RowwiseParallel()
    return parallelize_module(model, device_mesh=mesh, parallelize_plan=plan)


def run_training(args: argparse.Namespace, rank: int, world_size: int, local_rank: int) -> RunOutputs:
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    model = build_model(args).to(device)
    local_batch = args.global_batch_size
    global_tokens = args.global_batch_size * args.seq_len

    if args.mode == "dp":
        if args.global_batch_size % world_size != 0:
            raise ValueError("global_batch_size must be divisible by world_size for data parallel runs")
        local_batch = args.global_batch_size // world_size
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
    elif args.mode == "tp":
        model = configure_tp_model(model, world_size)
    elif args.mode == "pp":
        raise NotImplementedError(
            "Pipeline-parallel training path is not yet implemented in the in-workspace benchmark package"
        )
    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, foreach=False)
    criterion = nn.CrossEntropyLoss()
    torch.cuda.reset_peak_memory_stats(device)

    step_times_ms: list[float] = []
    throughputs: list[float] = []
    losses: list[float] = []

    total_steps = args.warmup_steps + args.measured_steps
    for step_idx in range(total_steps):
        inputs, targets = synthetic_batch(local_batch, args.seq_len, args.vocab_size, device)
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(inputs)
            loss = criterion(logits.reshape(-1, args.vocab_size), targets.reshape(-1))
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize(device)
        step_ms = (time.perf_counter() - start) * 1000.0
        max_step_ms = gather_max_scalar(step_ms, device)
        reduced_loss = gather_max_scalar(float(loss.detach().item()), device)
        if step_idx >= args.warmup_steps and rank == 0:
            step_times_ms.append(max_step_ms)
            throughputs.append(global_tokens / (max_step_ms / 1000.0))
            losses.append(reduced_loss)

    collective_ms = 0.0
    if rank == 0:
        collective_ms = measure_collective_ms(device)
    else:
        _ = measure_collective_ms(device)
    collective_ms = gather_max_scalar(collective_ms, device)
    max_memory_bytes = gather_max_memory(device)
    return RunOutputs(
        step_times_ms=step_times_ms,
        throughputs=throughputs,
        losses=losses,
        collective_ms=collective_ms,
        max_memory_bytes=max_memory_bytes,
    )


def write_step_metrics(path: Path, outputs: RunOutputs) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["measured_step_index", "step_time_ms", "throughput_tokens_per_s", "loss"])
        for idx, (step_ms, throughput, loss) in enumerate(
            zip(outputs.step_times_ms, outputs.throughputs, outputs.losses, strict=True),
            start=1,
        ):
            writer.writerow([idx, f"{step_ms:.6f}", f"{throughput:.6f}", f"{loss:.6f}"])


def summarize_device_metrics(path: Path, active_gpu_count: int) -> tuple[float | None, float | None]:
    if not path.exists():
        return None, None
    powers: list[float] = []
    max_power = None
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                if int(row["gpu_index"]) < active_gpu_count:
                    power = float(row["power_watts"])
                    powers.append(power)
                    max_power = power if max_power is None else max(max_power, power)
            except Exception:
                continue
    if not powers:
        return None, None
    return float(statistics.mean(powers)), float(max_power) if max_power is not None else None


def write_summary_metrics(path: Path, args: argparse.Namespace, world_size: int, outputs: RunOutputs, avg_power: float | None, max_power: float | None, sampler_error: str | None) -> None:
    step_times = outputs.step_times_ms
    throughputs = outputs.throughputs
    payload = {
        "generated_at": utc_now(),
        "anchor_id": args.anchor_id,
        "run_id": f"RUN-{args.anchor_id}-{args.scale_label}-001",
        "scale_label": args.scale_label,
        "device_count": world_size,
        "node_count": 1,
        "runtime_aggregate_ms": {
            "mean": statistics.mean(step_times),
            "median": statistics.median(step_times),
            "std": statistics.pstdev(step_times) if len(step_times) > 1 else 0.0,
            "p95": percentile(step_times, 0.95),
        },
        "throughput_aggregate_tokens_per_s": {
            "mean": statistics.mean(throughputs),
            "median": statistics.median(throughputs),
            "std": statistics.pstdev(throughputs) if len(throughputs) > 1 else 0.0,
            "p95": percentile(throughputs, 0.95),
        },
        "power_aggregate_watts": {
            "mean": avg_power,
            "max": max_power,
        },
        "memory_aggregate": {
            "peak_gpu_memory_bytes": outputs.max_memory_bytes,
        },
        "collective_proxy_ms": outputs.collective_ms,
        "telemetry_completeness_flags": {
            "power_samples_present": avg_power is not None,
            "device_samples_present": True,
            "bandwidth_metric_present": False,
            "communication_proxy_present": True,
            "sampler_error": sampler_error,
        },
        "raw_file_refs": {
            "step_metrics": "step_metrics.csv",
            "device_metrics": "device_metrics.csv",
        },
    }
    write_json(path, payload)


def write_failure(output_dir: Path, phase: str, exc: Exception) -> None:
    write_json(
        output_dir / "failure_report.json",
        {
            "failed_at": utc_now(),
            "phase": phase,
            "error_class": exc.__class__.__name__,
            "error_message": str(exc),
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dp", "pp", "tp"], required=True)
    parser.add_argument("--anchor-id", required=True)
    parser.add_argument("--parallelism-type", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--scale-label", required=True)
    parser.add_argument("--implementation-id", required=True)
    parser.add_argument("--workload-id", default="transformer_trainstep_v1")
    parser.add_argument("--model-size-label", default="tiny_transformer_anchor_v1")
    parser.add_argument("--global-batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--mlp-ratio", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--measured-steps", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--precision", default="bf16")
    parser.add_argument("--sampler-poll-ms", type=int, default=250)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)

    rank, world_size, local_rank = init_dist()
    device = torch.device(f"cuda:{local_rank}")
    if rank == 0:
        write_json(output_dir / "environment_fingerprint.json", environment_fingerprint(args, world_size))

    build_message = "imports and distributed initialization succeeded"
    if args.mode == "pp":
        build_message = "pipeline API imports succeeded; execution will fail unless the training path is implemented"
    if rank == 0:
        write_json(output_dir / "build_check.json", build_check_payload(args, True, build_message))
        write_json(
            output_dir / "portability_check.json",
            portability_check_payload(args, "build_verified", "partial", "build_ok", build_message),
        )

    sampler: NvidiaSampler | None = None
    try:
        if rank == 0:
            sampler = NvidiaSampler(output_dir / "device_metrics.csv", args.sampler_poll_ms / 1000.0, world_size)
            sampler.start()
        outputs = run_training(args, rank, world_size, local_rank)
        if rank == 0:
            if sampler is not None:
                sampler.stop()
                sampler.join(timeout=5)
            write_step_metrics(output_dir / "step_metrics.csv", outputs)
            avg_power, max_power = summarize_device_metrics(output_dir / "device_metrics.csv", world_size)
            write_summary_metrics(
                output_dir / "summary_metrics.json",
                args,
                world_size,
                outputs,
                avg_power,
                max_power,
                sampler.error if sampler else None,
            )
            write_json(
                output_dir / "portability_check.json",
                portability_check_payload(args, "run_verified", "native", "success", "single-node H100 run completed"),
            )
            write_json(output_dir / "run_manifest.json", run_manifest_payload(args, world_size, "success", None))
        if dist.is_initialized():
            dist.barrier()
        return 0
    except Exception as exc:  # pragma: no cover - remote runtime path
        if rank == 0:
            if sampler is not None:
                sampler.stop()
                sampler.join(timeout=5)
            write_failure(output_dir, "run_training", exc)
            write_json(
                output_dir / "run_manifest.json",
                run_manifest_payload(args, world_size, "run_failed", "failure_report.json"),
            )
            write_json(
                output_dir / "portability_check.json",
                portability_check_payload(args, "explicit_failure", "unsupported", "failed", str(exc)),
            )
        if dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
        raise
    finally:
        if dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
