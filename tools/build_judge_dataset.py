"""Build the frozen judge adapter training/eval dataset bundle."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

from judge_common import (
    CRITERIA,
    DETERMINISTIC_PRIMARY_CRITERIA,
    EVIDENCE_COLUMNS,
    HUMAN_PRIMARY_CRITERIA,
    HUMAN_SCORE_COLUMNS,
    ROLE_SPECS,
    RUN_ID,
    STATUS_COLUMNS,
    build_aggregate_request,
    build_aggregate_target,
    build_score_request,
    build_score_target,
    dumps_json_compact,
    ensure_workspace_relative,
    load_gold_rows,
    load_json,
    load_merge_records,
    make_example_id,
    make_run_bundle_manifest,
    parse_evidence_ids,
    parse_manifest,
    render_prompt,
    summarize_counts,
    write_json,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-root", default=".")
    parser.add_argument(
        "--train-manifest",
        default="datasets/judge/JUDGE_TRAIN_MANIFEST_v1.csv",
    )
    parser.add_argument(
        "--dev-manifest",
        default="datasets/judge/JUDGE_DEV_MANIFEST_v1.csv",
    )
    parser.add_argument(
        "--gold-release",
        default="annotation/auxiliary_gold_release.csv",
    )
    parser.add_argument(
        "--merge-records",
        default="results/deterministic/DETERMINISTIC_MERGE_READY_RECORDS_v1.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        default="datasets/judge/release_v2",
    )
    parser.add_argument(
        "--summary-md",
        default="datasets/judge/JUDGE_DATASET_BUNDLE.md",
    )
    return parser.parse_args()


def build_role_records(
    *,
    workspace_root: Path,
    manifest_rows: list[Any],
    gold_rows: dict[str, dict[str, str]],
    merge_records: dict[tuple[str, str], dict[str, Any]],
    model_role: str,
) -> list[dict[str, Any]]:
    role_spec = ROLE_SPECS[model_role]
    adapter_id = f"lora-{model_role}-{RUN_ID}"
    all_records: list[dict[str, Any]] = []
    per_paper_score_records: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for manifest_row in manifest_rows:
        packet_path = ensure_workspace_relative(manifest_row.packet_ref, workspace_root)
        card_path = ensure_workspace_relative(manifest_row.card_ref, workspace_root)
        packet = load_json(packet_path)
        card = load_json(card_path)
        gold_row = gold_rows[manifest_row.paper_id]

        if manifest_row.corpus_role != "auxiliary_candidate":
            raise ValueError(f"Illegal corpus role for judge adapter: {manifest_row.paper_id}")

        for criterion_name in CRITERIA:
            merge_record = merge_records.get((manifest_row.paper_id, criterion_name))
            request = build_score_request(
                manifest_row=manifest_row,
                packet=packet,
                card=card,
                merge_record=merge_record,
                criterion_name=criterion_name,
                model_role=model_role,
            )

            evidence_ids = parse_evidence_ids(gold_row[EVIDENCE_COLUMNS[criterion_name]])
            evidence_status = card["criteria_cards"][criterion_name]["evidence_status"]
            missing_data_flag = card["criteria_cards"][criterion_name]["missing_data_flag"]

            if criterion_name in HUMAN_PRIMARY_CRITERIA:
                label_source = "model-assisted double annotation + adjudication"
                score_status = "scored"
                score_value = int(gold_row[HUMAN_SCORE_COLUMNS[criterion_name]])
            elif criterion_name in DETERMINISTIC_PRIMARY_CRITERIA:
                label_source = "auxiliary_deterministic_merge"
                score_status = gold_row[STATUS_COLUMNS[criterion_name]]
                score_value = None
            else:
                raise ValueError(f"Unknown criterion: {criterion_name}")

            target_json = build_score_target(
                paper_id=manifest_row.paper_id,
                criterion_name=criterion_name,
                model_role=model_role,
                model_id=role_spec["hf_id"],
                adapter_id=adapter_id,
                cited_evidence_ids=evidence_ids,
                evidence_status=evidence_status,
                missing_data_flag=missing_data_flag,
                score_status=score_status,
                score_value=score_value,
                label_source=label_source,
            )
            record = {
                "example_id": make_example_id(
                    "SCORE_CRITERION",
                    manifest_row.paper_id,
                    criterion_name,
                    model_role,
                ),
                "training_split": manifest_row.training_split,
                "task_tag": "SCORE_CRITERION",
                "paper_id": manifest_row.paper_id,
                "criterion_name": criterion_name,
                "model_role": model_role,
                "model_id": role_spec["hf_id"],
                "adapter_id": adapter_id,
                "run_id": RUN_ID,
                "label_source": label_source,
                "gold_state": "locked",
                "request": request,
                "target_json": target_json,
                "prompt_text": render_prompt(request),
                "completion_text": dumps_json_compact(target_json) + "\n",
                "packet_ref": manifest_row.packet_ref,
                "card_ref": manifest_row.card_ref,
            }
            all_records.append(record)
            per_paper_score_records[manifest_row.paper_id].append(record)

        score_outputs = [
            item["target_json"]
            for item in sorted(
                per_paper_score_records[manifest_row.paper_id],
                key=lambda row: CRITERIA.index(row["criterion_name"]),
            )
        ]
        aggregate_request = build_aggregate_request(
            manifest_row=manifest_row,
            packet=packet,
            card=card,
            model_role=model_role,
            score_outputs=score_outputs,
        )
        aggregate_target = build_aggregate_target(
            paper_id=manifest_row.paper_id,
            model_role=model_role,
            model_id=role_spec["hf_id"],
            adapter_id=adapter_id,
            score_outputs=score_outputs,
        )
        all_records.append(
            {
                "example_id": make_example_id(
                    "AGGREGATE_FINAL",
                    manifest_row.paper_id,
                    None,
                    model_role,
                ),
                "training_split": manifest_row.training_split,
                "task_tag": "AGGREGATE_FINAL",
                "paper_id": manifest_row.paper_id,
                "criterion_name": None,
                "model_role": model_role,
                "model_id": role_spec["hf_id"],
                "adapter_id": adapter_id,
                "run_id": RUN_ID,
                "label_source": "auxiliary_locked_bundle",
                "gold_state": "locked",
                "request": aggregate_request,
                "target_json": aggregate_target,
                "prompt_text": render_prompt(aggregate_request),
                "completion_text": dumps_json_compact(aggregate_target) + "\n",
                "packet_ref": manifest_row.packet_ref,
                "card_ref": manifest_row.card_ref,
            }
        )
    return all_records


def summary_markdown(
    *,
    bundle_manifest: dict[str, Any],
    output_dir: Path,
    train_records_by_role: dict[str, list[dict[str, Any]]],
    dev_records_by_role: dict[str, list[dict[str, Any]]],
) -> str:
    lines = [
        "# JUDGE_DATASET_BUNDLE",
        "",
        f"**Run ID:** `{bundle_manifest['run_id']}`",
        "",
        "## Scope",
        "- Reduced first release judge adapter bundle for the frozen three-model slate.",
        "- Covers `SCORE_CRITERION` and `AGGREGATE_FINAL` only.",
        "- `EXTRACT_EVIDENCE` remains excluded because no canonical slot-level adjudicated release exists.",
        "- Auxiliary supervision provenance is `model-assisted double annotation + adjudication` and `not human-validated`.",
        "",
        "## Source Hashes",
    ]
    for key, value in bundle_manifest["source_hashes"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Role Datasets"])
    for model_role in ROLE_SPECS:
        train_counts = summarize_counts(train_records_by_role[model_role])
        dev_counts = summarize_counts(dev_records_by_role[model_role])
        lines.extend(
            [
                f"### `{model_role}`",
                f"- Base model: `{ROLE_SPECS[model_role]['hf_id']}`",
                f"- Train file: `{(output_dir / f'{model_role}_train.jsonl').as_posix()}`",
                f"- Dev file: `{(output_dir / f'{model_role}_dev.jsonl').as_posix()}`",
                f"- Train counts: `{train_counts}`",
                f"- Dev counts: `{dev_counts}`",
            ]
        )
    lines.extend(
        [
            "",
            "## Execution Notes",
            "- Every example is paper-disjoint by construction because it is derived from the frozen paper-level manifests.",
            "- Focal papers are absent from this bundle.",
            "- Calibration papers remain absent from this bundle.",
            "- Aggregate requests are constructed from the same role-specific criterion outputs used for criterion training.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    workspace_root = Path(args.workspace_root).resolve()
    train_manifest_path = ensure_workspace_relative(args.train_manifest, workspace_root)
    dev_manifest_path = ensure_workspace_relative(args.dev_manifest, workspace_root)
    gold_path = ensure_workspace_relative(args.gold_release, workspace_root)
    merge_path = ensure_workspace_relative(args.merge_records, workspace_root)
    output_dir = ensure_workspace_relative(args.output_dir, workspace_root)
    summary_md = ensure_workspace_relative(args.summary_md, workspace_root)

    train_rows = parse_manifest(train_manifest_path)
    dev_rows = parse_manifest(dev_manifest_path)
    gold_rows = load_gold_rows(gold_path)
    merge_records = load_merge_records(merge_path)

    bundle_manifest = make_run_bundle_manifest(
        train_manifest_path=train_manifest_path,
        dev_manifest_path=dev_manifest_path,
        gold_path=gold_path,
        merge_path=merge_path,
    )
    write_json(output_dir / "bundle_manifest.json", bundle_manifest)

    train_records_by_role: dict[str, list[dict[str, Any]]] = {}
    dev_records_by_role: dict[str, list[dict[str, Any]]] = {}
    for model_role in ROLE_SPECS:
        train_records = build_role_records(
            workspace_root=workspace_root,
            manifest_rows=train_rows,
            gold_rows=gold_rows,
            merge_records=merge_records,
            model_role=model_role,
        )
        dev_records = build_role_records(
            workspace_root=workspace_root,
            manifest_rows=dev_rows,
            gold_rows=gold_rows,
            merge_records=merge_records,
            model_role=model_role,
        )
        train_records_by_role[model_role] = train_records
        dev_records_by_role[model_role] = dev_records
        write_jsonl(output_dir / f"{model_role}_train.jsonl", train_records)
        write_jsonl(output_dir / f"{model_role}_dev.jsonl", dev_records)

    summary_md.write_text(
        summary_markdown(
            bundle_manifest=bundle_manifest,
            output_dir=output_dir,
            train_records_by_role=train_records_by_role,
            dev_records_by_role=dev_records_by_role,
        ),
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
