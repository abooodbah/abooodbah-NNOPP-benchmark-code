#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""First-order communication attribution on the Max 1550 node.

Two measurements per world size, same workload contract as the anchor
ladder, launched by torchrun with the native xccl stack:

1. Unoverlapped step decomposition: forward+backward without gradient
   synchronization (compute_ms), explicit all-reduce of every gradient
   (comm_ms), optimizer step (opt_ms). Together with the fused DDP step
   time from the anchor ladder this bounds communication exposure and
   yields the overlap benefit of the fused path.
2. All-reduce bus-bandwidth sweep over bf16 payloads (1--256 MB), reported
   as algorithmic bus bandwidth 2(n-1)/n * bytes / time, the collective
   analog of the H100 archive's local peer-bandwidth captures.

Rank 0 writes one JSON per world size.
"""

import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pvc_anchor_bench import TinyTransformerLM, loss_fn, synthetic_batch  # noqa: E402

WARM, MEAS = 3, 10
SIZES_MB = [1, 4, 16, 64, 256]


def timed(fn, device):
    torch.xpu.synchronize(device)
    t0 = time.perf_counter()
    fn()
    torch.xpu.synchronize(device)
    return (time.perf_counter() - t0) * 1000.0


def main():
    out_path = sys.argv[1]
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])
    dist.init_process_group(backend="xccl")
    device = torch.device(f"xpu:{local}")
    torch.xpu.set_device(device)
    torch.manual_seed(17)
    gen = torch.Generator(device=device)
    gen.manual_seed(17 + rank)

    model = TinyTransformerLM(8192, 512, 6, 8, 4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
    grads = None
    rows = []
    for step in range(WARM + MEAS):
        inputs, targets = synthetic_batch(8, 1024, 8192, device, gen)

        def fwd_bwd():
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="xpu", dtype=torch.bfloat16):
                loss = loss_fn(model(inputs), targets, 8192)
            loss.backward()

        compute_ms = timed(fwd_bwd, device)

        def allreduce():
            for p in model.parameters():
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)

        comm_ms = timed(allreduce, device)
        opt_ms = timed(opt.step, device)
        if step >= WARM and rank == 0:
            rows.append({"compute_ms": compute_ms, "comm_ms": comm_ms, "opt_ms": opt_ms})

    bw = []
    for mb in SIZES_MB:
        n = mb * 1024 * 1024 // 2  # bf16 elements
        t = torch.ones(n, dtype=torch.bfloat16, device=device)
        for _ in range(5):
            dist.all_reduce(t)
        torch.xpu.synchronize(device)
        t0 = time.perf_counter()
        iters = 10
        for _ in range(iters):
            dist.all_reduce(t)
        torch.xpu.synchronize(device)
        sec = (time.perf_counter() - t0) / iters
        bus_gbps = 2 * (world - 1) / world * (mb / 1024) / sec
        if rank == 0:
            bw.append({"payload_mb": mb, "time_ms": sec * 1000.0,
                       "bus_bandwidth_gbps": round(bus_gbps, 2)})

    dist.barrier()
    dist.destroy_process_group()
    if rank != 0:
        return
    mean = lambda k: sum(r[k] for r in rows) / len(rows)
    report = {
        "schema": "pvc_comm_bench_v1",
        "world_size": world,
        "decomposition_ms": {
            "compute_mean": round(mean("compute_ms"), 2),
            "comm_mean": round(mean("comm_ms"), 2),
            "opt_mean": round(mean("opt_ms"), 2),
            "rows": rows,
        },
        "comm_share_unoverlapped": round(mean("comm_ms") /
                                         (mean("compute_ms") + mean("comm_ms") + mean("opt_ms")), 4),
        "allreduce_bus_bandwidth": bw,
        "peak_bus_bandwidth_gbps": max(b["bus_bandwidth_gbps"] for b in bw),
        "torch": torch.__version__,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: report[k] for k in
                      ("world_size", "comm_share_unoverlapped", "peak_bus_bandwidth_gbps")}))


if __name__ == "__main__":
    main()
