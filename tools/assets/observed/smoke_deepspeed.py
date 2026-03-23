from __future__ import annotations

import json
import os
import socket
import sys
import traceback

import torch
import torch.distributed as dist
import torch.nn as nn


class TinyLinear(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Linear(16, 16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


def main() -> None:
    import deepspeed  # type: ignore

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    backend = "nccl" if torch.cuda.is_available() else "gloo"

    try:
        deepspeed.init_distributed(dist_backend=backend)
        world_size = int(os.environ.get("WORLD_SIZE", "1"))

        model = TinyLinear().to(device)
        config = {
            "train_batch_size": world_size,
            "train_micro_batch_size_per_gpu": 1,
            "gradient_accumulation_steps": 1,
            "steps_per_print": 1000,
            "zero_optimization": {"stage": 0},
            "bf16": {"enabled": False},
            "fp16": {"enabled": False},
        }
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        engine, _, _, _ = deepspeed.initialize(
            model=model,
            model_parameters=[param for param in model.parameters() if param.requires_grad],
            optimizer=optimizer,
            config=config,
        )
        input_dtype = next(engine.module.parameters()).dtype
        x = torch.randn(1, 16, device=device, dtype=input_dtype)
        y = engine(x)
        loss = y.sum()
        engine.backward(loss)
        engine.step()
        payload = {
            "hostname": socket.gethostname(),
            "rank": int(os.environ.get("RANK", "0")),
            "local_rank": local_rank,
            "world_size": int(os.environ.get("WORLD_SIZE", "1")),
            "deepspeed_version": getattr(deepspeed, "__version__", None),
            "loss": float(loss.detach().item()),
        }
        print(json.dumps(payload, sort_keys=True))
    except Exception as exc:
        failure = {
            "hostname": socket.gethostname(),
            "rank": int(os.environ.get("RANK", "0")),
            "local_rank": local_rank,
            "world_size": int(os.environ.get("WORLD_SIZE", "1")),
            "error_class": exc.__class__.__name__,
            "error_message": str(exc),
        }
        print(json.dumps(failure, sort_keys=True), file=sys.stderr)
        traceback.print_exc()
        raise
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
