"""Aggregate repeat-level observed observed-batch outputs into table-ready summaries."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from experiment_validation_common import (
    BANDWIDTH_FILE,
    COMMUNICATION_FILE,
    SUMMARY_REPORT_VERSION,
    default_spec_template,
    detect_repeat_state,
    ensure_workspace_relative,
    find_config_dir,
    list_repeat_dirs,
    load_json,
    load_batch_spec,
    mean_std_ci95,
    metric_from_sidecar,
    metric_from_summary,
    relpath,
    utc_now,
    write_csv,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-root", default=".")
    parser.add_argument("--run-root", help="Future experiment-output directory to summarize.")
    parser.add_argument("--spec", help="Artifact contract JSON. Defaults to <run-root>/planned_matrix.json.")
    parser.add_argument(
        "--output-dir",
        help="Directory for summary outputs. Defaults to <run-root>/postrun_validation.",
    )
    parser.add_argument(
        "--write-spec-template",
        help="Write a ready-to-edit spec template JSON to this path and exit.",
    )
    return parser.parse_args()


def discover_spec_path(
    workspace_root: Path, run_root: Path, explicit_spec: str | None
) -> Path:
    if explicit_spec:
        return ensure_workspace_relative(explicit_spec, workspace_root)
    for candidate in (
        run_root / "planned_matrix.json",
        run_root / "validation_spec.json",
        run_root / "manifest" / "planned_matrix.json",
    ):
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(
        "No artifact spec found. Provide --spec or create <run-root>/planned_matrix.json."
    )


def render_markdown_summary(
    *,
    run_id: str,
    config_rows: list[dict[str, Any]],
    skipped_rows: list[dict[str, Any]],
) -> str:
    lines = [
        "# Postrun Summary",
        "",
        f"Generated at: `{utc_now()}`",
        f"Run id: `{run_id}`",
        "",
        "## Aggregated Config Metrics",
        "| Config | Paradigm | Scope | Successful repeats | Runtime ms mean | Throughput mean | Power mean | Bandwidth mean |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in config_rows:
        lines.append(
            f"| `{row['config_id']}` | `{row['paradigm']}` | `{row['scope']}` | "
            f"{row['successful_repeats']} | {row['runtime_ms_mean'] or ''} | "
            f"{row['throughput_tokens_per_s_mean'] or ''} | {row['power_watts_mean'] or ''} | "
            f"{row['bandwidth_gbps_mean'] or ''} |"
        )

    lines.extend(["", "## Skipped Or Incomplete Configs"])
    if not skipped_rows:
        lines.append("- No configs were skipped.")
    else:
        for row in skipped_rows:
            lines.append(
                f"- `{row['config_id']}`: no successful repeats were available; states seen = {row['states_seen']}"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    workspace_root = Path(args.workspace_root).resolve()

    if args.write_spec_template:
        template_path = ensure_workspace_relative(args.write_spec_template, workspace_root)
        write_json(template_path, default_spec_template())
        return

    if not args.run_root:
        raise SystemExit("--run-root is required unless --write-spec-template is used.")

    run_root = ensure_workspace_relative(args.run_root, workspace_root)
    spec_path = discover_spec_path(workspace_root, run_root, args.spec)
    spec = load_batch_spec(spec_path)
    output_dir = (
        ensure_workspace_relative(args.output_dir, workspace_root)
        if args.output_dir
        else run_root / "postrun_validation"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    repeat_rows: list[dict[str, Any]] = []
    aggregate_rows: list[dict[str, Any]] = []
    skipped_rows: list[dict[str, Any]] = []

    for config in spec.planned_configs:
        config_dir = find_config_dir(run_root, config.config_id)
        if config_dir is None:
            skipped_rows.append(
                {
                    "config_id": config.config_id,
                    "states_seen": "missing_config_directory",
                }
            )
            continue

        realized_repeats = list_repeat_dirs(config_dir)
        success_metrics: dict[str, list[float]] = {
            "runtime_ms": [],
            "throughput_tokens_per_s": [],
            "power_watts": [],
            "bandwidth_gbps": [],
            "peak_memory_bytes": [],
            "compute_time_ms": [],
            "communication_time_ms": [],
            "overlap_fraction": [],
        }
        states_seen: set[str] = set()
        successful_repeats = 0

        for repeat_id in config.expected_repeat_ids:
            repeat_dir = realized_repeats.get(repeat_id)
            if repeat_dir is None:
                states_seen.add("missing")
                continue
            state = detect_repeat_state(repeat_dir)
            states_seen.add(state)
            if state != "success":
                continue

            summary = load_json(repeat_dir / "summary_metrics.json")
            run_manifest = load_json(repeat_dir / "run_manifest.json")

            metrics = {
                "runtime_ms": metric_from_summary(summary, "runtime_ms"),
                "throughput_tokens_per_s": metric_from_summary(summary, "throughput_tokens_per_s"),
                "power_watts": metric_from_summary(summary, "power_watts"),
                "bandwidth_gbps": metric_from_summary(summary, "bandwidth_gbps")
                or metric_from_sidecar(repeat_dir / BANDWIDTH_FILE, "bandwidth_gbps"),
                "peak_memory_bytes": metric_from_summary(summary, "peak_memory_bytes"),
                "compute_time_ms": metric_from_sidecar(repeat_dir / COMMUNICATION_FILE, "compute_time_ms"),
                "communication_time_ms": metric_from_sidecar(
                    repeat_dir / COMMUNICATION_FILE, "communication_time_ms"
                ),
                "overlap_fraction": metric_from_sidecar(
                    repeat_dir / COMMUNICATION_FILE, "overlap_fraction"
                ),
            }

            repeat_rows.append(
                {
                    "config_id": config.config_id,
                    "repeat_id": repeat_id,
                    "paradigm": config.paradigm,
                    "scope": config.scope,
                    "device_count": config.device_count,
                    "node_count": config.node_count,
                    "path": relpath(repeat_dir, workspace_root),
                    "run_manifest_status": run_manifest.get("status"),
                    **metrics,
                }
            )
            successful_repeats += 1

            for key, value in metrics.items():
                if value is not None:
                    success_metrics[key].append(value)

        if successful_repeats == 0:
            skipped_rows.append(
                {
                    "config_id": config.config_id,
                    "states_seen": ", ".join(sorted(states_seen)) if states_seen else "missing",
                }
            )
            continue

        runtime_stats = mean_std_ci95(success_metrics["runtime_ms"])
        throughput_stats = mean_std_ci95(success_metrics["throughput_tokens_per_s"])
        power_stats = mean_std_ci95(success_metrics["power_watts"])
        bandwidth_stats = mean_std_ci95(success_metrics["bandwidth_gbps"])
        peak_memory_stats = mean_std_ci95(success_metrics["peak_memory_bytes"])
        compute_stats = mean_std_ci95(success_metrics["compute_time_ms"])
        communication_stats = mean_std_ci95(success_metrics["communication_time_ms"])
        overlap_stats = mean_std_ci95(success_metrics["overlap_fraction"])

        aggregate_rows.append(
            {
                "config_id": config.config_id,
                "paradigm": config.paradigm,
                "scope": config.scope,
                "device_count": config.device_count,
                "node_count": config.node_count,
                "successful_repeats": successful_repeats,
                "runtime_ms_mean": runtime_stats["mean"],
                "runtime_ms_std": runtime_stats["std"],
                "runtime_ms_ci95": runtime_stats["ci95_half_width"],
                "throughput_tokens_per_s_mean": throughput_stats["mean"],
                "throughput_tokens_per_s_std": throughput_stats["std"],
                "throughput_tokens_per_s_ci95": throughput_stats["ci95_half_width"],
                "power_watts_mean": power_stats["mean"],
                "power_watts_std": power_stats["std"],
                "bandwidth_gbps_mean": bandwidth_stats["mean"],
                "bandwidth_gbps_std": bandwidth_stats["std"],
                "peak_memory_bytes_mean": peak_memory_stats["mean"],
                "peak_memory_bytes_std": peak_memory_stats["std"],
                "compute_time_ms_mean": compute_stats["mean"],
                "communication_time_ms_mean": communication_stats["mean"],
                "overlap_fraction_mean": overlap_stats["mean"],
            }
        )

    report = {
        "schema_version": SUMMARY_REPORT_VERSION,
        "generated_at": utc_now(),
        "run_root": relpath(run_root, workspace_root),
        "spec_path": relpath(spec_path, workspace_root),
        "aggregate_rows": aggregate_rows,
        "skipped_rows": skipped_rows,
    }

    write_json(output_dir / "postrun_summary_report.json", report)
    write_csv(
        output_dir / "repeat_level_metrics.csv",
        [
            "config_id",
            "repeat_id",
            "paradigm",
            "scope",
            "device_count",
            "node_count",
            "path",
            "run_manifest_status",
            "runtime_ms",
            "throughput_tokens_per_s",
            "power_watts",
            "bandwidth_gbps",
            "peak_memory_bytes",
            "compute_time_ms",
            "communication_time_ms",
            "overlap_fraction",
        ],
        repeat_rows,
    )
    write_csv(
        output_dir / "table_ready_config_summary.csv",
        [
            "config_id",
            "paradigm",
            "scope",
            "device_count",
            "node_count",
            "successful_repeats",
            "runtime_ms_mean",
            "runtime_ms_std",
            "runtime_ms_ci95",
            "throughput_tokens_per_s_mean",
            "throughput_tokens_per_s_std",
            "throughput_tokens_per_s_ci95",
            "power_watts_mean",
            "power_watts_std",
            "bandwidth_gbps_mean",
            "bandwidth_gbps_std",
            "peak_memory_bytes_mean",
            "peak_memory_bytes_std",
            "compute_time_ms_mean",
            "communication_time_ms_mean",
            "overlap_fraction_mean",
        ],
        aggregate_rows,
    )
    (output_dir / "postrun_summary.md").write_text(
        render_markdown_summary(
            run_id=spec.run_id,
            config_rows=aggregate_rows,
            skipped_rows=skipped_rows,
        ),
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
