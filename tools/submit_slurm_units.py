from __future__ import annotations

import argparse
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from export_experiment_contract import config_id_for, export_contract_surface
from launch_observed_batch import load_plan, scale_label, trial_id
from runtime_paths import DEFAULT_LIVE_RUNTIME_ROOT, ROOT
from runtime_common import ensure_dir, read_json, utc_now, write_json

DEFAULT_PLAN = ROOT / "tools" / "assets" / "observed" / "plans" / "execution_matrix_v1.json"
DEFAULT_RUNTIME_ROOT = DEFAULT_LIVE_RUNTIME_ROOT
AGGREGATOR = ROOT / "tools" / "aggregate_observed_results.py"
UNIT_RUNNER = ROOT / "tools" / "run_slurm_unit.py"
TERMINAL_STATES = {
    "BOOT_FAIL",
    "CANCELLED",
    "COMPLETED",
    "DEADLINE",
    "FAILED",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "PREEMPTED",
    "TIMEOUT",
}
ACTIVE_STATES = {"PENDING", "RUNNING", "COMPLETING", "CONFIGURING", "SUSPENDED"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan_parser = subparsers.add_parser("plan")
    plan_parser.add_argument("--plan", required=True)
    plan_parser.add_argument("--plan-file", default=str(DEFAULT_PLAN))
    plan_parser.add_argument("--runtime-root", default=str(DEFAULT_RUNTIME_ROOT))
    plan_parser.add_argument("--config-id")
    plan_parser.add_argument("--mode")
    plan_parser.add_argument("--node-count", type=int)
    plan_parser.add_argument("--scale", type=int)
    plan_parser.add_argument("--trial-index", type=int)
    plan_parser.add_argument("--wait", action="store_true")
    plan_parser.add_argument("--aggregate-after", action="store_true")
    plan_parser.add_argument("--materialize-after", action="store_true")
    plan_parser.add_argument("--dry-run", action="store_true")
    plan_parser.add_argument("--skip-existing", action="store_true")

    smoke_parser = subparsers.add_parser("smoke")
    smoke_parser.add_argument("--runtime-root", default=str(DEFAULT_RUNTIME_ROOT))
    smoke_parser.add_argument("--smoke-kind", choices=["torchrun", "nccl", "deepspeed"], required=True)
    smoke_parser.add_argument("--world-size", type=int, required=True)
    smoke_parser.add_argument("--node-count", type=int, required=True)
    smoke_parser.add_argument("--wait", action="store_true")
    smoke_parser.add_argument("--dry-run", action="store_true")
    smoke_parser.add_argument("--master-port", type=int, default=29500)
    return parser.parse_args()


def resolve_path(path_text: str, default_root: Path = ROOT) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return default_root / path


def relpath(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def sanitize_fragment(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def estimate_unit_time_limit(plan_name: str, node_count: int, scale_value: int) -> str:
    if "smoke" in plan_name:
        if node_count == 1:
            return "00:25:00"
        return "00:35:00" if scale_value <= 8 else "00:45:00"
    if node_count == 1:
        return "00:50:00" if scale_value <= 4 else "01:15:00"
    return "01:20:00" if scale_value <= 8 else "01:50:00"


def unit_run_dir(runtime_root: Path, config: dict[str, Any], scale_value: int, trial_index_value: int) -> Path:
    config_id = config_id_for(config["mode"], int(config["node_count"]), int(scale_value))
    return (
        runtime_root
        / "raw_runs"
        / config_id
        / trial_id(trial_index_value)
    )


def expand_plan_units(plan: dict[str, Any]) -> list[dict[str, Any]]:
    units: list[dict[str, Any]] = []
    for config in plan["configurations"]:
        for scale_value in config["scales"]:
            for trial_index_value in range(1, int(config["trial_count"]) + 1):
                units.append(
                    {
                        "config": config,
                        "scale_value": int(scale_value),
                        "trial_index": trial_index_value,
                        "config_id": config_id_for(config["mode"], int(config["node_count"]), int(scale_value)),
                    }
                )
    return units


def filter_units(units: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    for unit in units:
        config = unit["config"]
        if args.config_id and unit["config_id"] != args.config_id:
            continue
        if args.mode and config["mode"] != args.mode:
            continue
        if args.node_count is not None and int(config["node_count"]) != args.node_count:
            continue
        if args.scale is not None and int(unit["scale_value"]) != args.scale:
            continue
        if args.trial_index is not None and int(unit["trial_index"]) != args.trial_index:
            continue
        filtered.append(unit)
    return filtered


def completed_unit(run_dir: Path) -> bool:
    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.exists():
        return False
    payload = read_json(manifest_path)
    return payload.get("status") in {"success", "run_failed"}


def allowed_structured_failure(unit: dict[str, Any], run_dir: Path) -> bool:
    if unit["config"]["mode"] != "pp":
        return False
    manifest_path = run_dir / "run_manifest.json"
    failure_path = run_dir / "failure_report.json"
    if not manifest_path.exists() or not failure_path.exists():
        return False
    payload = read_json(manifest_path)
    return payload.get("status") == "run_failed"


def record_submission(manifest_path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(manifest_path.parent)
    write_json(manifest_path, payload)


def parse_sacct_state(text: str) -> tuple[str | None, str | None]:
    for raw_line in text.splitlines():
        if "|" not in raw_line:
            continue
        parts = raw_line.split("|")
        if len(parts) < 3:
            continue
        job_id = parts[0].strip()
        state = parts[1].strip()
        exit_code = parts[2].strip()
        if "." in job_id:
            continue
        if state:
            return state.split()[0], exit_code
    return None, None


def wait_for_job(job_id: str, poll_seconds: float = 5.0) -> tuple[str, str | None]:
    while True:
        sacct = subprocess.run(
            [
                "sacct",
                "-j",
                job_id,
                "--format=JobID,State,ExitCode",
                "--parsable2",
                "--noheader",
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        if sacct.returncode == 0:
            state, exit_code = parse_sacct_state(sacct.stdout)
            if state in TERMINAL_STATES:
                return state, exit_code
            if state in ACTIVE_STATES:
                time.sleep(poll_seconds)
                continue

        squeue = subprocess.run(
            ["squeue", "-j", job_id, "-h", "-o", "%T"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        state = squeue.stdout.strip().upper()
        if state in ACTIVE_STATES:
            time.sleep(poll_seconds)
            continue
        if state in TERMINAL_STATES:
            return state, None
        time.sleep(poll_seconds)


def run_aggregator(runtime_root: Path, materialize_after: bool) -> None:
    cmd = [
        sys.executable,
        str(AGGREGATOR),
        "--runtime-root",
        str(runtime_root),
    ]
    if materialize_after:
        cmd.append("--materialize-after")
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def prepare_unit_contract(plan_name: str, plan_file: Path, runtime_root: Path, unit: dict[str, Any]) -> None:
    cmd = [
        sys.executable,
        str(UNIT_RUNNER),
        "--plan",
        plan_name,
        "--plan-file",
        str(plan_file),
        "--runtime-root",
        str(runtime_root),
        "--config-id",
        unit["config_id"],
        "--trial-index",
        str(unit["trial_index"]),
    ]
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def build_benchmark_command(
    unit: dict[str, Any],
    plan_name: str,
    plan_file: Path,
    runtime_root: Path,
    plan_defaults: dict[str, Any],
) -> tuple[list[str], Path]:
    config = unit["config"]
    scale_value = int(unit["scale_value"])
    node_count = int(config["node_count"])
    nproc_per_node = scale_value if node_count == 1 else scale_value // node_count
    log_dir = runtime_root / "slurm_logs"
    ensure_dir(log_dir)
    job_name = sanitize_fragment(
        f"t207_{config['mode']}_{'sn' if node_count == 1 else 'tn'}_s{scale_value}_t{unit['trial_index']}"
    )
    out_path = log_dir / f"{job_name}_%j.out"
    err_path = log_dir / f"{job_name}_%j.err"
    script_path = (
        ROOT / "tools" / "assets" / "observed" / "slurm" / (
            "observed_single_node_full.sbatch" if node_count == 1 else "observed_two_node_full.sbatch"
        )
    )
    command = [
        "sbatch",
        "--parsable",
        "--job-name",
        job_name,
        "--nodes",
        str(node_count),
        "--ntasks",
        str(node_count),
        "--ntasks-per-node",
        "1",
        "--gpus-per-node",
        str(nproc_per_node),
        "--cpus-per-task",
        str(plan_defaults.get("cpus_per_task", 24)),
        "--time",
        estimate_unit_time_limit(plan_name, node_count, scale_value),
        "--output",
        str(out_path),
        "--error",
        str(err_path),
        "--export",
        ",".join(
            [
                "ALL",
                f"NNOPP_OBSERVED_REPO_ROOT={ROOT}",
                f"NNOPP_OBSERVED_RUNTIME_ROOT={runtime_root}",
                f"NNOPP_OBSERVED_PLAN_NAME={plan_name}",
                f"NNOPP_OBSERVED_PLAN_FILE={plan_file}",
                f"NNOPP_OBSERVED_CONFIG_ID={unit['config_id']}",
                f"NNOPP_OBSERVED_TRIAL_INDEX={unit['trial_index']}",
            ]
        ),
        str(script_path),
    ]
    return command, unit_run_dir(runtime_root, config, scale_value, int(unit["trial_index"]))


def build_smoke_command(args: argparse.Namespace, runtime_root: Path) -> tuple[list[str], Path]:
    if args.node_count < 1:
        raise ValueError("node-count must be positive")
    if args.world_size < args.node_count or args.world_size % args.node_count != 0:
        raise ValueError("world-size must divide evenly across node-count")
    nproc_per_node = args.world_size // args.node_count
    scope = "sn" if args.node_count == 1 else "tn"
    job_name = sanitize_fragment(f"t207_{scope}_{args.smoke_kind}_ws{args.world_size}")
    log_dir = runtime_root / "slurm_logs"
    ensure_dir(log_dir)
    out_path = log_dir / f"{job_name}_%j.out"
    err_path = log_dir / f"{job_name}_%j.err"
    script_path = (
        ROOT / "tools" / "assets" / "observed" / "slurm" / (
            "observed_single_node_smoke.sbatch" if args.node_count == 1 else "observed_two_node_smoke.sbatch"
        )
    )
    command = [
        "sbatch",
        "--parsable",
        "--job-name",
        job_name,
        "--nodes",
        str(args.node_count),
        "--ntasks",
        str(args.node_count),
        "--ntasks-per-node",
        "1",
        "--gpus-per-node",
        str(nproc_per_node),
        "--cpus-per-task",
        "24",
        "--time",
        estimate_unit_time_limit("smoke", args.node_count, args.world_size),
        "--output",
        str(out_path),
        "--error",
        str(err_path),
        "--export",
        ",".join(
            [
                "ALL",
                f"NNOPP_OBSERVED_REPO_ROOT={ROOT}",
                f"NNOPP_OBSERVED_RUNTIME_ROOT={runtime_root}",
                f"NNOPP_OBSERVED_SMOKE_KIND={args.smoke_kind}",
                f"NNOPP_OBSERVED_WORLD_SIZE={args.world_size}",
                f"NNOPP_OBSERVED_MASTER_PORT={args.master_port}",
            ]
        ),
        str(script_path),
    ]
    manifest_path = runtime_root / "smoke_jobs" / f"{'single_node' if args.node_count == 1 else 'two_node'}_{args.smoke_kind}_ws{args.world_size}.json"
    return command, manifest_path


def submit_command(command: list[str]) -> str:
    result = subprocess.run(command, cwd=str(ROOT), capture_output=True, text=True, check=True)
    return result.stdout.strip().splitlines()[-1].strip()


def handle_plan(args: argparse.Namespace) -> int:
    plan_file = resolve_path(args.plan_file)
    runtime_root = resolve_path(args.runtime_root)
    ensure_dir(runtime_root)
    plan = load_plan(plan_file, args.plan)
    plan_defaults = plan["defaults"]
    export_contract_surface(runtime_root, args.plan, plan_file)

    units = filter_units(expand_plan_units(plan), args)
    if not units:
        raise SystemExit("No units matched the requested filters.")

    submission_records: list[dict[str, Any]] = []
    for unit in units:
        run_dir = unit_run_dir(runtime_root, unit["config"], int(unit["scale_value"]), int(unit["trial_index"]))
        if args.skip_existing and completed_unit(run_dir):
            submission_records.append(
                {
                    "config_id": unit["config_id"],
                    "trial_index": unit["trial_index"],
                    "status": "skipped_existing",
                    "run_dir": relpath(run_dir),
                    "recorded_at": utc_now(),
                }
            )
            continue

        prepare_unit_contract(args.plan, plan_file, runtime_root, unit)
        command, run_dir = build_benchmark_command(unit, args.plan, plan_file, runtime_root, plan_defaults)
        payload = {
            "recorded_at": utc_now(),
            "plan": args.plan,
            "config_id": unit["config_id"],
            "trial_index": unit["trial_index"],
            "run_dir": relpath(run_dir),
            "sbatch_command": command,
            "sbatch_command_display": shlex.join(command),
        }
        if args.dry_run:
            payload["status"] = "planned_submission"
            record_submission(run_dir / "controller_submission.json", payload)
            submission_records.append(payload)
            continue

        job_id = submit_command(command)
        payload["status"] = "submitted"
        payload["job_id"] = job_id
        record_submission(run_dir / "controller_submission.json", payload)
        if args.wait:
            state, exit_code = wait_for_job(job_id)
            payload["completed_at"] = utc_now()
            payload["slurm_state"] = state
            payload["slurm_exit_code"] = exit_code
            record_submission(run_dir / "controller_submission.json", payload)
            if state != "COMPLETED" and not allowed_structured_failure(unit, run_dir):
                raise RuntimeError(
                    f"Unit {unit['config_id']} trial {unit['trial_index']} ended in state {state}."
                )
            if args.aggregate_after:
                run_aggregator(runtime_root, args.materialize_after)
            else:
                export_contract_surface(runtime_root, None, plan_file)
        submission_records.append(payload)

    write_json(
        runtime_root / "controller_plan_manifest.json",
        {
            "generated_at": utc_now(),
            "plan": args.plan,
            "dry_run": args.dry_run,
            "wait": args.wait,
            "submission_records": submission_records,
        },
    )
    return 0


def handle_smoke(args: argparse.Namespace) -> int:
    runtime_root = resolve_path(args.runtime_root)
    ensure_dir(runtime_root / "smoke_jobs")
    command, manifest_path = build_smoke_command(args, runtime_root)
    payload = {
        "recorded_at": utc_now(),
        "smoke_kind": args.smoke_kind,
        "world_size": args.world_size,
        "node_count": args.node_count,
        "sbatch_command": command,
        "sbatch_command_display": shlex.join(command),
    }
    if args.dry_run:
        payload["status"] = "planned_submission"
        write_json(manifest_path, payload)
        return 0

    job_id = submit_command(command)
    payload["status"] = "submitted"
    payload["job_id"] = job_id
    write_json(manifest_path, payload)
    if args.wait:
        state, exit_code = wait_for_job(job_id)
        payload["completed_at"] = utc_now()
        payload["slurm_state"] = state
        payload["slurm_exit_code"] = exit_code
        write_json(manifest_path, payload)
        if state != "COMPLETED":
            raise RuntimeError(
                f"Smoke {args.smoke_kind} ws{args.world_size} ended in state {state}."
            )
    return 0


def main() -> int:
    args = parse_args()
    if args.command == "plan":
        return handle_plan(args)
    return handle_smoke(args)


if __name__ == "__main__":
    raise SystemExit(main())
