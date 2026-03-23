from __future__ import annotations

import json
import os
import socket

import torch
import torch.distributed as dist


def main() -> None:
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    if not dist.is_initialized():
        dist.init_process_group(backend=backend)
    payload = {
        "hostname": socket.gethostname(),
        "rank": dist.get_rank(),
        "world_size": dist.get_world_size(),
        "local_rank": int(os.environ.get("LOCAL_RANK", dist.get_rank())),
        "cuda_available": torch.cuda.is_available(),
    }
    print(json.dumps(payload, sort_keys=True))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
