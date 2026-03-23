from __future__ import annotations

import argparse
import shlex
import subprocess
from pathlib import Path

from runtime_paths import DEFAULT_LIVE_RUNTIME_ROOT, ROOT
from runtime_common import ensure_dir, utc_now, write_json

DEFAULT_RUNTIME_ROOT = DEFAULT_LIVE_RUNTIME_ROOT
SMOKE_SCRIPTS = {
    "torchrun": ROOT / "tools" / "assets" / "observed" / "smoke_torchrun.py",
    "nccl": ROOT / "tools" / "assets" / "observed" / "smoke_nccl.py",
    "deepspeed": ROOT / "tools" / "assets" / "observed" / "smoke_deepspeed.py",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-root", default=str(DEFAULT_RUNTIME_ROOT))
    parser.add_argument("--smoke-kind", choices=sorted(SMOKE_SCRIPTS), required=True)
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--node-count", type=int, required=True)
    parser.add_argument("--master-port", type=int, default=29500)
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args()


def resolve_runtime_root(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return ROOT / path


def smoke_scope(node_count: int) -> str:
    return "single_node" if node_count == 1 else "two_node"


def build_command(smoke_kind: str, world_size: int, node_count: int, master_port: int) -> list[str]:
    script_path = SMOKE_SCRIPTS[smoke_kind]
    if node_count < 1:
        raise ValueError("node-count must be positive")
    if world_size < node_count or world_size % node_count != 0:
        raise ValueError(
            f"world-size {world_size} must divide evenly across node-count {node_count}"
        )
    nproc_per_node = world_size // node_count
    if node_count == 1:
        return [
            "torchrun",
            "--standalone",
            "--nproc_per_node",
            str(world_size),
            str(script_path),
        ]
    inner = (
        f"export MASTER_ADDR=$(scontrol show hostnames \"$SLURM_JOB_NODELIST\" | head -n1); "
        f"export MASTER_PORT={master_port}; "
        f"torchrun --nnodes={node_count} --nproc_per_node={nproc_per_node} "
        f"--node_rank=$SLURM_NODEID --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT "
        f"{shlex.quote(str(script_path))}"
    )
    return [
        "srun",
        "--nodes",
        str(node_count),
        "--ntasks",
        str(node_count),
        "--ntasks-per-node",
        "1",
        "--gpus-per-node",
        str(nproc_per_node),
        "bash",
        "-lc",
        inner,
    ]


def main() -> int:
    args = parse_args()
    runtime_root = resolve_runtime_root(args.runtime_root)
    ensure_dir(runtime_root / "smoke_logs")
    ensure_dir(runtime_root / "smoke_jobs")

    scope = smoke_scope(args.node_count)
    log_path = runtime_root / "smoke_logs" / f"{scope}_{args.smoke_kind}_ws{args.world_size}.log"
    manifest_path = runtime_root / "smoke_jobs" / f"{scope}_{args.smoke_kind}_ws{args.world_size}.json"
    command = build_command(args.smoke_kind, args.world_size, args.node_count, args.master_port)
    payload = {
        "generated_at": utc_now(),
        "execute": args.execute,
        "smoke_kind": args.smoke_kind,
        "world_size": args.world_size,
        "node_count": args.node_count,
        "command": command,
        "command_display": shlex.join(command),
        "log_ref": str(log_path.relative_to(ROOT)).replace("\\", "/"),
    }
    if args.execute:
        with log_path.open("w", encoding="utf-8") as handle:
            proc = subprocess.run(command, cwd=str(ROOT), stdout=handle, stderr=subprocess.STDOUT)
        payload["completed_at"] = utc_now()
        payload["returncode"] = proc.returncode
        write_json(manifest_path, payload)
        if proc.returncode != 0:
            raise SystemExit(proc.returncode)
        return 0

    payload["returncode"] = None
    write_json(manifest_path, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
