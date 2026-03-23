from __future__ import annotations

import json
import os
import socket

import torch
import torch.distributed as dist


def main() -> None:
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    tensor = torch.tensor([dist.get_rank() + 1], device=device, dtype=torch.float32)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    payload = {
        "hostname": socket.gethostname(),
        "rank": dist.get_rank(),
        "world_size": dist.get_world_size(),
        "local_rank": local_rank,
        "all_reduce_result": float(tensor.item()),
    }
    print(json.dumps(payload, sort_keys=True))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
