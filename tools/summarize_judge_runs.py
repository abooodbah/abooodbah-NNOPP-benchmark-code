"""Aggregate cross-role judge adapter dev metrics and pairwise agreement."""

from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path
from typing import Any

from judge_common import ROLE_SPECS, RUN_ID, load_json, load_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-root", default=".")
    parser.add_argument("--eval-root", default="results/judge")
    parser.add_argument("--run-id", default=RUN_ID)
    return parser.parse_args()


def load_score_predictions(eval_root: Path, run_id: str, model_role: str) -> dict[tuple[str, str], dict[str, Any]]:
    path = eval_root / run_id / model_role / "parsed" / "score_criterion_predictions.jsonl"
    rows = load_jsonl(path)
    return {
        (row["paper_id"], row["criterion_name"]): row["prediction"]
        for row in rows
        if row["prediction"] is not None
    }


def pairwise_rows(eval_root: Path, run_id: str) -> list[dict[str, Any]]:
    role_predictions = {
        role: load_score_predictions(eval_root, run_id, role) for role in ROLE_SPECS
    }
    rows: list[dict[str, Any]] = []
    for role_a, role_b in combinations(sorted(ROLE_SPECS), 2):
        shared_keys = sorted(set(role_predictions[role_a]) & set(role_predictions[role_b]))
        matches = 0
        for key in shared_keys:
            pred_a = role_predictions[role_a][key]
            pred_b = role_predictions[role_b][key]
            if pred_a["decision"]["score_status"] == pred_b["decision"]["score_status"]:
                matches += 1
        rows.append(
            {
                "role_a": role_a,
                "role_b": role_b,
                "shared_examples": len(shared_keys),
                "score_status_agreement": matches / len(shared_keys) if shared_keys else 0.0,
            }
        )
    return rows


def write_pairwise_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["role_a", "role_b", "shared_examples", "score_status_agreement"],
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    workspace_root = Path(args.workspace_root).resolve()
    eval_root = (workspace_root / args.eval_root).resolve()
    run_dir = eval_root / args.run_id

    pairwise = pairwise_rows(eval_root, args.run_id)
    write_pairwise_csv(run_dir / "pairwise_agreement.csv", pairwise)

    summary = {
        "run_id": args.run_id,
        "roles": sorted(ROLE_SPECS),
        "pairwise_agreement_rows": pairwise,
        "role_summaries": {
            role: load_json(run_dir / role / "summary_metrics.json") for role in ROLE_SPECS
        },
    }
    with (run_dir / "cross_role_summary.json").open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
