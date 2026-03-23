from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any

from export_experiment_contract import config_id_for, export_contract_surface
from launch_observed_batch import (
    build_command,
    execute_or_record,
    load_plan,
    scale_label,
    trial_id,
)
from runtime_paths import DEFAULT_LIVE_RUNTIME_ROOT, ROOT
from runtime_common import ensure_dir

DEFAULT_PLAN = ROOT / "tools" / "assets" / "observed" / "plans" / "execution_matrix_v1.json"
DEFAULT_RUNTIME_ROOT = DEFAULT_LIVE_RUNTIME_ROOT
AGGREGATOR = ROOT / "tools" / "aggregate_observed_results.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--plan-file", default=str(DEFAULT_PLAN))
    parser.add_argument("--runtime-root", default=str(DEFAULT_RUNTIME_ROOT))
    parser.add_argument("--config-id", required=True)
    parser.add_argument("--trial-index", type=int, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--aggregate-after", action="store_true")
    parser.add_argument("--materialize-after", action="store_true")
    return parser.parse_args()


def resolve_path(path_text: str, default_root: Path = ROOT) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return default_root / path


def find_config_and_scale(plan: dict[str, Any], config_id: str) -> tuple[dict[str, Any], int]:
    matches: list[tuple[dict[str, Any], int]] = []
    for config in plan["configurations"]:
        for scale_value in config["scales"]:
            if config_id_for(config["mode"], int(config["node_count"]), int(scale_value)) == config_id:
                matches.append((config, int(scale_value)))
    if not matches:
        raise KeyError(f"Config id {config_id} not found in plan.")
    if len(matches) > 1:
        raise ValueError(f"Config id {config_id} is ambiguous within plan.")
    return matches[0]


def aggregate(runtime_root: Path, materialize_after: bool) -> None:
    cmd = [
        sys.executable,
        str(AGGREGATOR),
        "--runtime-root",
        str(runtime_root),
    ]
    if materialize_after:
        cmd.append("--materialize-after")
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def main() -> int:
    args = parse_args()
    plan_file = resolve_path(args.plan_file)
    runtime_root = resolve_path(args.runtime_root)
    ensure_dir(runtime_root)

    plan = load_plan(plan_file, args.plan)
    plan["execution_context"] = "slurm"
    config, scale_value = find_config_and_scale(plan, args.config_id)
    run_dir = (
        runtime_root
        / "raw_runs"
        / args.config_id
        / trial_id(args.trial_index)
    )
    ensure_dir(run_dir)

    export_contract_surface(runtime_root, args.plan, plan_file)
    command, metadata = build_command(
        config=config,
        plan=plan,
        scale_value=scale_value,
        trial_index_value=args.trial_index,
        run_dir=run_dir,
    )
    execute_or_record(command, metadata, run_dir / "launcher_manifest.json", args.execute)
    export_contract_surface(runtime_root, None, plan_file)

    if args.aggregate_after:
        aggregate(runtime_root, args.materialize_after)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
