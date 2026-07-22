#!/usr/bin/env python3
"""PVC (Intel Data Center GPU Max) port of the anchor step-benchmark.

Mirrors the H100 runtime-stack workload contract exactly (TinyTransformerLM
vocab 8192 / hidden 512 / heads 8 / layers 6 / mlp x4; bf16; seed 17;
seq 1024; 3 warmup + 10 measured steps) on torch XPU. DDP and TP use
torch-native paths (TP identical to the H100 study: ColwiseParallel fc1 /
RowwiseParallel fc2 over a 1-D device mesh). PP attempts
torch.distributed.pipelining and, on any failure, writes a preserved
failure_report.json instead of a result: runtime substitution and support
quality are themselves portability evidence.

Launched per-rank by torchrun. Rank 0 writes summary_metrics.json and
run_manifest.json under --output-dir.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn


def utc_now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class TransformerBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size, hidden_size * mlp_ratio)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_size * mlp_ratio, hidden_size)

    def forward(self, x):
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        h = self.norm2(x)
        return x + self.fc2(self.act(self.fc1(h)))


class TinyTransformerLM(nn.Module):
    def __init__(self, vocab_size, hidden_size, num_layers, num_heads, mlp_ratio):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.blocks = nn.ModuleList(
            [TransformerBlock(hidden_size, num_heads, mlp_ratio) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        x = self.embed(x)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


def loss_fn(logits, targets, vocab_size):
    return nn.functional.cross_entropy(logits.float().view(-1, vocab_size), targets.view(-1))


def synthetic_batch(batch_size, seq_len, vocab_size, device, generator):
    inputs = torch.randint(0, vocab_size, (batch_size, seq_len), device=device, generator=generator)
    targets = torch.randint(0, vocab_size, (batch_size, seq_len), device=device, generator=generator)
    return inputs, targets


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["ddp", "tp", "pp"], required=True)
    p.add_argument("--config-id", required=True)
    p.add_argument("--repeat-id", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--node-count", type=int, required=True)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--vocab-size", type=int, default=8192)
    p.add_argument("--hidden-size", type=int, default=512)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--num-layers", type=int, default=6)
    p.add_argument("--mlp-ratio", type=int, default=4)
    p.add_argument("--micro-batch-size", type=int, default=8)
    p.add_argument("--global-batch-size", type=int, default=0)  # 0 => 8 x world (ddp/tp)
    p.add_argument("--pipeline-stages", type=int, default=0)
    p.add_argument("--pipeline-microbatches", type=int, default=0)
    p.add_argument("--warmup-steps", type=int, default=3)
    p.add_argument("--measured-steps", type=int, default=10)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--precision", default="bf16")
    p.add_argument("--dist-backend", default="auto",
                   choices=["auto", "xccl", "ccl", "gloo"])
    return p.parse_args()


def init_dist(requested="auto"):
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    backend = None
    if world > 1:
        if requested != "auto":
            backend = requested
        else:
            try:
                if hasattr(dist, "is_xccl_available") and dist.is_xccl_available():
                    backend = "xccl"
            except Exception:
                backend = None
            if backend is None:
                backend = "ccl"
        dist.init_process_group(backend=backend)
    return rank, world, local_rank, backend


def env_capture():
    keys = ("SLURM_JOB_ID", "SLURM_JOB_NODELIST", "SLURM_NNODES", "SLURMD_NODENAME")
    env = {k: os.environ.get(k) for k in keys}
    env.update({k: v for k, v in os.environ.items() if k.startswith(("CCL_", "ZE_", "TORCH_", "FI_"))})
    return env


def xpu_inventory():
    inv = {"device_count": torch.xpu.device_count(), "devices": []}
    for i in range(torch.xpu.device_count()):
        props = torch.xpu.get_device_properties(i)
        inv["devices"].append({
            "index": i,
            "name": getattr(props, "name", "unknown"),
            "total_memory_bytes": getattr(props, "total_memory", None),
        })
    return inv


class PowerSampler:
    """Polls xpu-smi for card power in the background; degrades to absent."""

    def __init__(self, out_csv, interval_ms=250):
        self.out_csv = out_csv
        self.proc = None
        self.status = "absent"
        try:
            probe = subprocess.run(["xpu-smi", "discovery"], capture_output=True, timeout=20)
            if probe.returncode != 0:
                return
            handle = open(self.out_csv, "w")
            self.proc = subprocess.Popen(
                ["xpu-smi", "dump", "-d", "-1", "-m", "1", "-i", str(max(1, interval_ms // 1000) )],
                stdout=handle, stderr=subprocess.DEVNULL)
            self.status = "sampling"
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            self.status = "absent"

    def stop(self):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.status != "sampling":
            return {"status": self.status}
        samples = []
        try:
            for line in open(self.out_csv):
                parts = [x.strip() for x in line.split(",")]
                for cell in parts[2:]:
                    try:
                        samples.append(float(cell))
                    except ValueError:
                        pass
        except OSError:
            pass
        if not samples:
            return {"status": "no_samples"}
        return {"status": "captured", "sample_count": len(samples),
                "power_w_mean": sum(samples) / len(samples), "power_w_max": max(samples)}


def run_ddp_or_tp(args, rank, world, local_rank):
    device = torch.device(f"xpu:{local_rank}")
    torch.xpu.set_device(device)
    torch.manual_seed(args.seed)
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed + rank)
    model = TinyTransformerLM(args.vocab_size, args.hidden_size, args.num_layers,
                              args.num_heads, args.mlp_ratio).to(device)
    backend_detail = "single_device"
    global_batch = args.global_batch_size or args.micro_batch_size * world
    per_rank_batch = args.micro_batch_size

    host_staged = world > 1 and dist.is_initialized() and dist.get_backend() == "gloo"
    if args.mode == "ddp" and world > 1 and not host_staged:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(model)
        backend_detail = "torch_ddp"
    elif args.mode == "ddp" and host_staged:
        # Reference data parallelism with host-staged gradient averaging: the
        # native collective stack could not initialize on this system, so the
        # gradient all-reduce runs on CPU via gloo. Disclosed as a portability
        # support-quality result, not an optimized path.
        backend_detail = "manual_ddp_gloo_host_staged"
    elif args.mode == "tp" and world > 1:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor.parallel import (ColwiseParallel, RowwiseParallel,
                                                       parallelize_module)
        mesh = init_device_mesh("xpu", (world,))
        plan = {}
        for index in range(args.num_layers):
            plan[f"blocks.{index}.fc1"] = ColwiseParallel()
            plan[f"blocks.{index}.fc2"] = RowwiseParallel()
        model = parallelize_module(model, device_mesh=mesh, parallelize_plan=plan)
        backend_detail = "torch.distributed.tensor.parallel"
        per_rank_batch = global_batch  # replicated inputs, sharded MLP compute

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, foreach=False)
    torch.xpu.reset_peak_memory_stats(device)
    step_ms, tps, losses = [], [], []
    for step_idx in range(args.warmup_steps + args.measured_steps):
        inputs, targets = synthetic_batch(per_rank_batch, args.seq_len, args.vocab_size,
                                          device, generator)
        optimizer.zero_grad(set_to_none=True)
        torch.xpu.synchronize(device)
        t0 = time.perf_counter()
        with torch.autocast(device_type="xpu", dtype=torch.bfloat16):
            logits = model(inputs)
            loss = loss_fn(logits, targets, args.vocab_size)
        loss.backward()
        if args.mode == "ddp" and host_staged:
            for param in model.parameters():
                if param.grad is None:
                    continue
                g = param.grad.detach().float().to("cpu")
                dist.all_reduce(g, op=dist.ReduceOp.SUM)
                param.grad.copy_((g / world).to(device=device, dtype=param.grad.dtype))
        optimizer.step()
        torch.xpu.synchronize(device)
        ms = (time.perf_counter() - t0) * 1000.0
        if step_idx >= args.warmup_steps and rank == 0:
            step_ms.append(ms)
            tps.append(global_batch * args.seq_len / (ms / 1000.0))
            losses.append(float(loss.detach().item()))
    mem = torch.xpu.max_memory_allocated(device)
    if world > 1:
        t = torch.tensor([float(mem)])
        if dist.get_backend() != "gloo":
            t = t.to(device)
        t[0] = float(mem)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        mem = int(t.item())
    return step_ms, tps, losses, mem, backend_detail, global_batch


def run_pp(args, rank, world, local_rank):
    """Attempt torch.distributed.pipelining; failures are preserved evidence."""
    device = torch.device(f"xpu:{local_rank}")
    torch.xpu.set_device(device)
    torch.manual_seed(args.seed)
    from torch.distributed.pipelining import ScheduleGPipe, SplitPoint, pipeline

    stages = args.pipeline_stages or world
    microbatches = args.pipeline_microbatches or 2 * stages
    if stages > args.num_layers + 2:
        raise ValueError(
            f"invalid pipeline shape: {stages} stages exceed the {args.num_layers}-layer "
            f"model's partitionable depth (structural invalid-shape case)")
    global_batch = args.global_batch_size or 16
    model = TinyTransformerLM(args.vocab_size, args.hidden_size, args.num_layers,
                              args.num_heads, args.mlp_ratio)
    example = torch.randint(0, args.vocab_size, (global_batch // microbatches, args.seq_len))
    split_spec = {}
    per_stage = max(1, args.num_layers // stages)
    for s in range(1, stages):
        split_spec[f"blocks.{min(s * per_stage, args.num_layers - 1)}"] = SplitPoint.BEGINNING
    pipe = pipeline(model, mb_args=(example,), split_spec=split_spec)
    stage = pipe.build_stage(rank % stages, device=device)
    schedule = ScheduleGPipe(stage, n_microbatches=microbatches,
                             loss_fn=lambda out, tgt: loss_fn(out, tgt, args.vocab_size))
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed + rank)
    params = [p for p in stage.submod.parameters()]
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, foreach=False)
    torch.xpu.reset_peak_memory_stats(device)
    step_ms, tps, losses = [], [], []
    is_first = (rank % stages) == 0
    is_last = (rank % stages) == stages - 1
    for step_idx in range(args.warmup_steps + args.measured_steps):
        inputs, targets = synthetic_batch(global_batch, args.seq_len, args.vocab_size,
                                          device, generator)
        optimizer.zero_grad(set_to_none=True)
        torch.xpu.synchronize(device)
        t0 = time.perf_counter()
        with torch.autocast(device_type="xpu", dtype=torch.bfloat16):
            if is_first:
                schedule.step(inputs)
            elif is_last:
                out_losses = []
                schedule.step(target=targets, losses=out_losses)
            else:
                schedule.step()
        optimizer.step()
        torch.xpu.synchronize(device)
        ms = (time.perf_counter() - t0) * 1000.0
        if step_idx >= args.warmup_steps and rank == 0:
            step_ms.append(ms)
            tps.append(global_batch * args.seq_len / (ms / 1000.0))
            losses.append(0.0)
    mem = torch.xpu.max_memory_allocated(device)
    if world > 1:
        t = torch.tensor([float(mem)], device=device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        mem = int(t.item())
    return step_ms, tps, losses, mem, "torch.distributed.pipelining", global_batch


def main():
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rank, world, local_rank, backend = init_dist(args.dist_backend)
    started = utc_now()
    sampler = PowerSampler(str(out / "power_samples.csv")) if rank == 0 else None
    status, failure = "completed", None
    step_ms = tps = losses = []
    mem = 0
    backend_detail = None
    global_batch = None
    try:
        if args.mode in ("ddp", "tp"):
            step_ms, tps, losses, mem, backend_detail, global_batch = run_ddp_or_tp(
                args, rank, world, local_rank)
        else:
            step_ms, tps, losses, mem, backend_detail, global_batch = run_pp(
                args, rank, world, local_rank)
    except Exception:
        status = "failed"
        failure = {"failure_class": "runtime_exception", "traceback": traceback.format_exc()}
    power = sampler.stop() if sampler else {"status": "not_rank0"}
    if world > 1 and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    if rank != 0:
        return 0 if status == "completed" else 3

    manifest = {
        "schema": "pvc_anchor_run_v1",
        "config_id": args.config_id,
        "repeat_id": args.repeat_id,
        "paradigm": args.mode,
        "world_size": world,
        "node_count": args.node_count,
        "workload": {
            "model": "TinyTransformerLM",
            "vocab_size": args.vocab_size, "hidden_size": args.hidden_size,
            "num_layers": args.num_layers, "num_heads": args.num_heads,
            "mlp_ratio": args.mlp_ratio, "seq_len": args.seq_len,
            "micro_batch_size": args.micro_batch_size, "global_batch_size": global_batch,
            "pipeline_stages": args.pipeline_stages or None,
            "pipeline_microbatches": args.pipeline_microbatches or None,
            "warmup_steps": args.warmup_steps, "measured_steps": args.measured_steps,
            "precision": args.precision, "seed": args.seed,
            "learning_rate": args.learning_rate,
            "activation_checkpointing": "disabled",
        },
        "stack": {
            "torch_version": torch.__version__,
            "dist_backend": backend,
            "runtime_backend_detail": backend_detail,
            "python": platform.python_version(),
            "hostname": platform.node(),
        },
        "xpu_inventory": xpu_inventory(),
        "env": env_capture(),
        "started_at": started,
        "finished_at": utc_now(),
        "status": status,
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    if status == "failed":
        (out / "failure_report.json").write_text(json.dumps(failure, indent=1), encoding="utf-8")
        print(f"FAILED {args.config_id} {args.repeat_id}", file=sys.stderr)
        return 3
    mean_ms = sum(step_ms) / len(step_ms)
    summary = {
        "schema": "pvc_anchor_summary_v1",
        "config_id": args.config_id,
        "repeat_id": args.repeat_id,
        "paradigm": args.mode,
        "world_size": world,
        "node_count": args.node_count,
        "step_time_ms": step_ms,
        "step_time_ms_mean": mean_ms,
        "throughput_tokens_per_s": tps,
        "throughput_tokens_per_s_mean": sum(tps) / len(tps),
        "tokens_per_step": (global_batch or 0) * args.seq_len,
        "loss_series": losses,
        "max_memory_bytes": mem,
        "power": power,
    }
    (out / "summary_metrics.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({"config": args.config_id, "repeat": args.repeat_id,
                      "mean_ms": round(mean_ms, 2),
                      "mean_mtoks": round(summary["throughput_tokens_per_s_mean"] / 1e6, 3),
                      "power": power.get("status")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
