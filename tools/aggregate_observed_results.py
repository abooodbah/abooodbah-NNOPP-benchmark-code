from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from runtime_paths import DEFAULT_LIVE_RUNTIME_ROOT, ROOT
from export_experiment_contract import export_contract_surface
from runtime_common import ci95, ensure_dir, percentile, read_json, write_json

DEFAULT_RUNTIME_ROOT = DEFAULT_LIVE_RUNTIME_ROOT
MATERIALIZER = ROOT / "tools" / "materialize_mature_stack_artifacts.py"
BASELINE_RUNS = ROOT / "results" / "observed" / "baseline_runs"


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-root", default=str(DEFAULT_RUNTIME_ROOT))
    parser.add_argument("--materialize-after", action="store_true")
    return parser.parse_args()


def successful_trials(trial_dirs: list[Path]) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for trial_dir in trial_dirs:
        summary_path = trial_dir / "summary_metrics.json"
        manifest_path = trial_dir / "run_manifest.json"
        if summary_path.exists() and manifest_path.exists():
            payloads.append(
                {
                    "trial_dir": trial_dir,
                    "summary": read_json(summary_path),
                    "manifest": read_json(manifest_path),
                    "build_check": read_json(trial_dir / "build_check.json"),
                    "portability_check": read_json(trial_dir / "portability_check.json"),
                    "communication_profile": read_json(trial_dir / "communication_profile.json"),
                    "bandwidth_capture": read_json(trial_dir / "bandwidth_capture.json"),
                }
            )
    return payloads


def failed_trials(trial_dirs: list[Path]) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for trial_dir in trial_dirs:
        failure_path = trial_dir / "failure_report.json"
        manifest_path = trial_dir / "run_manifest.json"
        if failure_path.exists() and manifest_path.exists():
            payloads.append(
                {
                    "trial_dir": trial_dir,
                    "failure": read_json(failure_path),
                    "manifest": read_json(manifest_path),
                }
            )
    return payloads


def baseline_summary(anchor_id: str, scale: str) -> dict[str, Any] | None:
    path = BASELINE_RUNS / anchor_id.replace("-207", "-001") / scale / "summary_metrics.json"
    if not path.exists():
        return None
    return read_json(path)


def aggregate_success(anchor_id: str, scale_label: str, successes: list[dict[str, Any]], failures: list[dict[str, Any]]) -> dict[str, Any]:
    runtime_means = [item["summary"]["runtime_aggregate_ms"]["mean"] for item in successes]
    throughput_means = [item["summary"]["throughput_aggregate_tokens_per_s"]["mean"] for item in successes]
    power_means = [
        item["summary"]["power_aggregate_watts"]["mean"]
        for item in successes
        if item["summary"]["power_aggregate_watts"]["mean"] is not None
    ]
    comm_ms = [
        item["summary"]["communication_profile"]["communication_cuda_ms"]
        for item in successes
        if item["summary"]["communication_profile"]["communication_cuda_ms"] is not None
    ]
    compute_ms = [
        item["summary"]["communication_profile"]["compute_cuda_ms"]
        for item in successes
        if item["summary"]["communication_profile"]["compute_cuda_ms"] is not None
    ]
    peak_memory = [item["summary"]["memory_aggregate"]["peak_gpu_memory_bytes"] for item in successes]
    baseline = baseline_summary(anchor_id, scale_label)

    runtime_ci = ci95(runtime_means)
    throughput_ci = ci95(throughput_means)
    result = {
        "generated_at": utc_now(),
        "anchor_id": anchor_id,
        "scale_label": scale_label,
        "successful_trials": len(successes),
        "failed_trials": len(failures),
        "runtime_aggregate_ms": {
            "mean": statistics.mean(runtime_means),
            "median": statistics.median(runtime_means),
            "std": statistics.stdev(runtime_means) if len(runtime_means) > 1 else 0.0,
            "p95": percentile(runtime_means, 0.95),
            "ci95_low": runtime_ci[0],
            "ci95_high": runtime_ci[1],
            "sample_count": len(runtime_means),
        },
        "throughput_aggregate_tokens_per_s": {
            "mean": statistics.mean(throughput_means),
            "median": statistics.median(throughput_means),
            "std": statistics.stdev(throughput_means) if len(throughput_means) > 1 else 0.0,
            "p95": percentile(throughput_means, 0.95),
            "ci95_low": throughput_ci[0],
            "ci95_high": throughput_ci[1],
            "sample_count": len(throughput_means),
        },
        "power_aggregate_watts": {
            "mean": statistics.mean(power_means) if power_means else None,
            "max": max(power_means) if power_means else None,
        },
        "memory_aggregate": {
            "peak_gpu_memory_bytes": max(peak_memory) if peak_memory else None,
        },
        "communication_profile": {
            "status": "captured" if comm_ms or compute_ms else "disabled",
            "communication_cuda_ms": statistics.mean(comm_ms) if comm_ms else None,
            "compute_cuda_ms": statistics.mean(compute_ms) if compute_ms else None,
            "communication_share": (statistics.mean(comm_ms) / (statistics.mean(comm_ms) + statistics.mean(compute_ms)))
            if comm_ms and compute_ms and (statistics.mean(comm_ms) + statistics.mean(compute_ms)) > 0
            else None,
        },
        "bandwidth_summary": successes[0]["bandwidth_capture"],
        "baseline_comparison": {
            "available": baseline is not None,
            "baseline_runtime_mean_ms": baseline["runtime_aggregate_ms"]["mean"] if baseline else None,
            "baseline_throughput_mean_tokens_per_s": baseline["throughput_aggregate_tokens_per_s"]["mean"] if baseline else None,
            "runtime_delta_ms": statistics.mean(runtime_means) - baseline["runtime_aggregate_ms"]["mean"] if baseline else None,
            "throughput_delta_tokens_per_s": statistics.mean(throughput_means) - baseline["throughput_aggregate_tokens_per_s"]["mean"] if baseline else None,
        },
    }
    return result


def aggregate_failures(anchor_id: str, scale_label: str, failures: list[dict[str, Any]]) -> dict[str, Any]:
    reasons = [item["failure"]["error_message"] for item in failures]
    return {
        "generated_at": utc_now(),
        "anchor_id": anchor_id,
        "scale_label": scale_label,
        "successful_trials": 0,
        "failed_trials": len(failures),
        "failure_reasons": reasons,
        "primary_failure_reason": reasons[0] if reasons else "unknown",
    }


def infer_identity(successes: list[dict[str, Any]], failures: list[dict[str, Any]]) -> tuple[str, str]:
    payloads = successes if successes else failures
    if not payloads:
        raise ValueError("Cannot infer config identity without realized trial payloads.")
    manifest = payloads[0]["manifest"]
    return str(manifest["anchor_id"]), str(manifest["scale_label"])


def write_config_bundle(config_id: str, config_dir: Path, successes: list[dict[str, Any]], failures: list[dict[str, Any]]) -> None:
    ensure_dir(config_dir)
    if not successes and not failures:
        return
    anchor_id, run_scale_label = infer_identity(successes, failures)
    if successes:
        aggregate = aggregate_success(anchor_id, run_scale_label, successes, failures)
        aggregate["config_id"] = config_id
        write_json(config_dir / "summary_metrics.json", aggregate)
        write_json(
            config_dir / "run_manifest.json",
            {
                **successes[0]["manifest"],
                "config_id": config_id,
                "trial_id": "aggregate",
                "trial_index": 0,
                "status": "success",
                "artifact_refs": {
                    **successes[0]["manifest"]["artifact_refs"],
                    "repeated_trial_summary": "repeated_trial_summary.json",
                },
            },
        )
        write_json(config_dir / "build_check.json", successes[0]["build_check"])
        write_json(config_dir / "portability_check.json", successes[0]["portability_check"])
        write_json(
            config_dir / "repeated_trial_summary.json",
            {
                "generated_at": utc_now(),
                "config_id": config_id,
                "anchor_id": anchor_id,
                "scale_label": run_scale_label,
                "successful_trials": [str(item["trial_dir"].relative_to(ROOT)).replace("\\", "/") for item in successes],
                "failed_trials": [str(item["trial_dir"].relative_to(ROOT)).replace("\\", "/") for item in failures],
            },
        )
        write_json(config_dir / "communication_profile.json", aggregate["communication_profile"])
        write_json(config_dir / "bandwidth_capture.json", successes[0]["bandwidth_capture"])
    else:
        aggregate = aggregate_failures(anchor_id, run_scale_label, failures)
        aggregate["config_id"] = config_id
        write_json(config_dir / "failure_report.json", aggregate)
        write_json(
            config_dir / "run_manifest.json",
            {
                **failures[0]["manifest"],
                "config_id": config_id,
                "trial_id": "aggregate",
                "trial_index": 0,
                "status": "run_failed",
                "artifact_refs": {
                    **failures[0]["manifest"]["artifact_refs"],
                    "repeated_trial_summary": "repeated_trial_summary.json",
                    "failure_report": "failure_report.json",
                },
            },
        )
        write_json(
            config_dir / "build_check.json",
            {
                "status": "failed",
                "message": "All repeated trials failed.",
            },
        )
        write_json(
            config_dir / "portability_check.json",
            {
                "verification_tier": "explicit_failure",
                "result_status": "failed",
                "notes": aggregate["failure_reasons"],
            },
        )
        write_json(
            config_dir / "repeated_trial_summary.json",
            {
                "generated_at": utc_now(),
                "config_id": config_id,
                "anchor_id": anchor_id,
                "scale_label": run_scale_label,
                "successful_trials": [],
                "failed_trials": [str(item["trial_dir"].relative_to(ROOT)).replace("\\", "/") for item in failures],
            },
        )


def write_markdown_summary(runtime_root: Path, aggregate_root: Path) -> None:
    lines = [
        "# Mature-Stack Aggregation Summary",
        "",
        f"**Date:** `{utc_now()}`",
        "",
        "| Config | Anchor | Scale | Status | Successful trials | Failed trials | Runtime mean ms | Throughput mean | Baseline comparison |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for config_dir in sorted(aggregate_root.iterdir()):
        if not config_dir.is_dir():
            continue
        summary_path = config_dir / "summary_metrics.json"
        failure_path = config_dir / "failure_report.json"
        if summary_path.exists():
            payload = read_json(summary_path)
            lines.append(
                f"| {config_dir.name} | {payload['anchor_id']} | {payload['scale_label']} | success | {payload['successful_trials']} | {payload['failed_trials']} | "
                f"{payload['runtime_aggregate_ms']['mean']:.4f} | {payload['throughput_aggregate_tokens_per_s']['mean']:.4f} | "
                f"{'yes' if payload['baseline_comparison']['available'] else 'no'} |"
            )
        elif failure_path.exists():
            payload = read_json(failure_path)
            lines.append(
                f"| {config_dir.name} | {payload['anchor_id']} | {payload['scale_label']} | failed | 0 | {payload['failed_trials']} | - | - | no |"
            )
    (runtime_root / "NNOPP_OBSERVED_AGGREGATION_SUMMARY_v1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    runtime_root = Path(args.runtime_root).resolve()
    raw_root = runtime_root / "raw_runs"
    aggregate_root = runtime_root / "aggregate_runs"
    ensure_dir(aggregate_root)

    for config_dir in sorted(raw_root.iterdir()):
        if not config_dir.is_dir():
            continue
        trial_dirs = sorted([item for item in config_dir.iterdir() if item.is_dir()])
        successes = successful_trials(trial_dirs)
        failures = failed_trials(trial_dirs)
        write_config_bundle(config_dir.name, aggregate_root / config_dir.name, successes, failures)

    write_markdown_summary(runtime_root, aggregate_root)
    export_contract_surface(runtime_root, None, ROOT / "tools" / "assets" / "observed" / "plans" / "execution_matrix_v1.json")

    if args.materialize_after:
        subprocess.run(
            [sys.executable, str(MATERIALIZER), "--runtime-root", str(runtime_root)],
            cwd=str(ROOT),
            check=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
