from __future__ import annotations

import csv
import json
import math
import os
import platform
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        prefix="tmp.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        temp_path = Path(handle.name)
    temp_path.replace(path)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    position = (len(ordered) - 1) * pct
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def ci95(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    if len(values) == 1:
        return values[0], values[0]
    mean_value = statistics.mean(values)
    std = statistics.stdev(values)
    margin = 1.96 * (std / math.sqrt(len(values)))
    return mean_value - margin, mean_value + margin


def safe_run(cmd: list[str], cwd: Path | None = None) -> tuple[int, str, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(cwd) if cwd else None)
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def command_exists(name: str) -> bool:
    return shutil.which(name) is not None


def capture_text_command(path: Path, cmd: list[str], cwd: Path | None = None) -> dict[str, Any]:
    code, out, err = safe_run(cmd, cwd=cwd)
    payload = {
        "captured_at": utc_now(),
        "command": cmd,
        "returncode": code,
        "stdout": out,
        "stderr": err,
    }
    write_json(path, payload)
    return payload


def detect_runtime_tools() -> dict[str, Any]:
    tools = {
        "nvidia_smi": shutil.which("nvidia-smi"),
        "torchrun": shutil.which("torchrun"),
        "deepspeed": shutil.which("deepspeed"),
        "nsys": shutil.which("nsys"),
        "nv_nsight_cu_cli": shutil.which("nv-nsight-cu-cli"),
        "nvbandwidth": shutil.which("nvbandwidth"),
        "nv_hostengine": shutil.which("nv-hostengine"),
        "ibv_devinfo": shutil.which("ibv_devinfo"),
        "ibstat": shutil.which("ibstat"),
        "perfquery": shutil.which("perfquery"),
        "dcgmi": shutil.which("dcgmi"),
        "srun": shutil.which("srun"),
        "sbatch": shutil.which("sbatch"),
    }
    return {
        "captured_at": utc_now(),
        "hostname": socket.gethostname(),
        "tools": tools,
    }


def detect_nccl_version() -> dict[str, Any]:
    try:
        import torch  # type: ignore
    except Exception as exc:
        return {
            "status": "torch_import_failed",
            "version": None,
            "source": None,
            "error": str(exc),
        }

    try:
        nccl_api = getattr(torch.cuda, "nccl", None)
        version_fn = getattr(nccl_api, "version", None) if nccl_api is not None else None
        if callable(version_fn):
            value = version_fn()
            if isinstance(value, tuple):
                version = ".".join(str(item) for item in value)
            else:
                version = str(value)
            return {
                "status": "captured",
                "version": version,
                "source": "torch.cuda.nccl.version",
                "error": None,
            }
        return {
            "status": "not_exposed",
            "version": None,
            "source": None,
            "error": "torch.cuda.nccl.version is unavailable",
        }
    except Exception as exc:
        return {
            "status": "query_failed",
            "version": None,
            "source": "torch.cuda.nccl.version",
            "error": str(exc),
        }


def capture_software_provenance(
    output_path: Path,
    runtime_backend: str,
    extra_env_prefixes: tuple[str, ...] = ("CUDA", "NCCL", "MASTER", "WORLD", "LOCAL", "SLURM", "PMI", "RANK"),
) -> dict[str, Any]:
    env_snapshot: dict[str, str] = {}
    for key, value in os.environ.items():
        if key.startswith(extra_env_prefixes):
            env_snapshot[key] = value
    nccl_env_snapshot = {
        key: value for key, value in env_snapshot.items() if key.startswith("NCCL")
    }
    distributed_runtime = {
        "master_addr": env_snapshot.get("MASTER_ADDR"),
        "master_port": env_snapshot.get("MASTER_PORT"),
        "world_size": env_snapshot.get("WORLD_SIZE"),
        "local_world_size": env_snapshot.get("LOCAL_WORLD_SIZE"),
        "rank": env_snapshot.get("RANK"),
        "local_rank": env_snapshot.get("LOCAL_RANK"),
        "slurm_job_id": env_snapshot.get("SLURM_JOB_ID"),
        "slurm_job_nodelist": env_snapshot.get("SLURM_JOB_NODELIST"),
        "pmi_rank": env_snapshot.get("PMI_RANK"),
        "pmi_size": env_snapshot.get("PMI_SIZE"),
        "nccl_env": nccl_env_snapshot,
    }
    distributed_runtime["nccl"] = detect_nccl_version()

    pip_freeze_code, pip_freeze_out, pip_freeze_err = safe_run([sys.executable, "-m", "pip", "freeze"])
    git_code, git_out, git_err = safe_run(["git", "rev-parse", "HEAD"])
    nvidia_code, nvidia_out, nvidia_err = safe_run(["nvidia-smi", "-L"]) if command_exists("nvidia-smi") else (127, "", "missing")

    payload = {
        "captured_at": utc_now(),
        "runtime_backend": runtime_backend,
        "hostname": socket.gethostname(),
        "platform": {
            "python_version": sys.version,
            "platform": platform.platform(),
            "executable": sys.executable,
        },
        "git": {
            "returncode": git_code,
            "commit": git_out if git_code == 0 else None,
            "stderr": git_err if git_code != 0 else "",
        },
        "pip_freeze": {
            "returncode": pip_freeze_code,
            "stdout": pip_freeze_out,
            "stderr": pip_freeze_err,
        },
        "nvidia_smi_inventory": {
            "returncode": nvidia_code,
            "stdout": nvidia_out,
            "stderr": nvidia_err,
        },
        "environment": env_snapshot,
        "distributed_runtime": distributed_runtime,
    }
    write_json(output_path, payload)
    return payload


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
                except Exception as exc:
                    self.error = str(exc)
                    return
                time.sleep(self.poll_interval_s)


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


@dataclass
class FailureReport:
    failed_at: str
    phase: str
    error_class: str
    error_message: str
    traceback_text: str | None
    runtime_backend: str
    launcher_kind: str
    stdout_log_ref: str | None
    stderr_log_ref: str | None
    context: dict[str, Any]

    def to_json(self) -> dict[str, Any]:
        return {
            "failed_at": self.failed_at,
            "phase": self.phase,
            "error_class": self.error_class,
            "error_message": self.error_message,
            "traceback_text": self.traceback_text,
            "runtime_backend": self.runtime_backend,
            "launcher_kind": self.launcher_kind,
            "stdout_log_ref": self.stdout_log_ref,
            "stderr_log_ref": self.stderr_log_ref,
            "context": self.context,
        }
