"""Shared helpers for judge adapter / judge adapter follow-on judge-model training and evaluation.

This module keeps the reduced first release run tied to the frozen
`judge_contract_v1` / `judge_output_v1` artifacts from project release.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

RUN_ID = "judge_release_v2_seed1"
PROMPT_TEMPLATE_VERSION = "judge_prompt_v2"
JUDGE_CONTRACT_VERSION = "judge_contract_v1"
JUDGE_OUTPUT_VERSION = "judge_output_v1"

CRITERIA = [
    "novelty",
    "portability",
    "performance",
    "scalability",
    "complexity",
    "usefulness",
    "sustainability",
]

HUMAN_PRIMARY_CRITERIA = {"novelty", "complexity", "usefulness"}
DETERMINISTIC_PRIMARY_CRITERIA = {
    "portability",
    "performance",
    "scalability",
    "sustainability",
}

HUMAN_SCORE_COLUMNS = {
    "novelty": "novelty_score",
    "complexity": "complexity_score",
    "usefulness": "usefulness_score",
}

STATUS_COLUMNS = {
    "portability": "portability_status",
    "performance": "performance_status",
    "scalability": "scalability_status",
    "sustainability": "sustainability_status",
}

EVIDENCE_COLUMNS = {
    "novelty": "novelty_evidence_ids",
    "portability": "portability_evidence_ids",
    "performance": "performance_evidence_ids",
    "scalability": "scalability_evidence_ids",
    "complexity": "complexity_evidence_ids",
    "usefulness": "usefulness_evidence_ids",
    "sustainability": "sustainability_evidence_ids",
}

ROLE_SPECS = {
    "judge_primary_a": {
        "hf_id": "openai/gpt-oss-20b",
        "model_slug": "gpt-oss-20b",
        "family": "gpt-oss",
        "remote_snapshot_path": None,
        "expected_snapshot_commit": "6cee5e81ee83917806bbde320786a8fb61efebee",
    },
    "judge_primary_b": {
        "hf_id": "Qwen/Qwen2.5-7B-Instruct",
        "model_slug": "qwen2_5_7b_instruct",
        "family": "qwen",
        "remote_snapshot_path": None,
        "expected_snapshot_commit": "a09a35458c702b33eeacc393d103063234e8bc28",
    },
    "judge_control_c": {
        "hf_id": "Qwen/Qwen2.5-3B-Instruct",
        "model_slug": "qwen2_5_3b_instruct",
        "family": "qwen",
        "remote_snapshot_path": None,
        "expected_snapshot_commit": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
    },
}


@dataclass(frozen=True)
class ManifestRow:
    paper_id: str
    training_split: str
    corpus_role: str
    family_bucket: str
    title: str
    packet_ref: str
    card_ref: str
    annotation_status: str
    release_state: str
    training_policy: str
    used_in_calibration: str
    exclude_from_judge_training: str
    historical_scores_hidden: str
    human_labels_hidden_for_inference: str
    model_outputs_hidden: str
    paper_packet_schema_version: str
    evidence_card_schema_version: str
    judge_contract_version: str
    judge_output_schema_version: str
    adjudication_basis: str
    adjudicator_id: str
    adjudicated_at: str


def utc_now() -> str:
    return datetime.now(tz=UTC).replace(microsecond=0).isoformat()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, ensure_ascii=True))
            handle.write("\n")


def dumps_json(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True)


def dumps_json_compact(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_workspace_relative(path_str: str, workspace_root: Path) -> Path:
    path = workspace_root / Path(path_str)
    resolved = path.resolve()
    if workspace_root not in resolved.parents and resolved != workspace_root:
        raise ValueError(f"Path escapes workspace: {path_str}")
    return resolved


def parse_manifest(path: Path) -> list[ManifestRow]:
    rows: list[ManifestRow] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            rows.append(
                ManifestRow(
                    paper_id=raw["paper_id"],
                    training_split=raw["training_split"],
                    corpus_role=raw["corpus_role"],
                    family_bucket=raw["family_bucket"],
                    title=raw["title"],
                    packet_ref=raw["packet_ref"],
                    card_ref=raw["card_ref"],
                    annotation_status=raw["annotation_status"],
                    release_state=raw["release_state"],
                    training_policy=raw["training_policy"],
                    used_in_calibration=raw["used_in_calibration"],
                    exclude_from_judge_training=raw["exclude_from_judge_training"],
                    historical_scores_hidden=raw["historical_scores_hidden"],
                    human_labels_hidden_for_inference=raw["human_labels_hidden_for_inference"],
                    model_outputs_hidden=raw["model_outputs_hidden"],
                    paper_packet_schema_version=raw["paper_packet_schema_version"],
                    evidence_card_schema_version=raw["evidence_card_schema_version"],
                    judge_contract_version=raw["judge_contract_version"],
                    judge_output_schema_version=raw["judge_output_schema_version"],
                    adjudication_basis=raw["adjudication_basis"],
                    adjudicator_id=raw["adjudicator_id"],
                    adjudicated_at=raw["adjudicated_at"],
                )
            )
    return rows


def load_gold_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return {row["paper_id"]: row for row in reader}


def load_merge_records(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    records: dict[tuple[str, str], dict[str, Any]] = {}
    for row in load_jsonl(path):
        key = (row["paper_id"], row["criterion_name"])
        records[key] = row
    return records


def parse_evidence_ids(raw_value: str | None) -> list[str]:
    if not raw_value:
        return []
    return [item for item in raw_value.split(";") if item]


def build_split_guard(packet: dict[str, Any]) -> dict[str, Any]:
    policy = packet["corpus_split_policy"]
    return {
        "exclude_from_model_training": bool(policy["exclude_from_model_training"]),
        "exclude_from_model_dev": bool(policy["exclude_from_model_dev"]),
        "exclude_from_calibration": bool(policy["exclude_from_calibration"]),
        "exclude_from_judge_training": bool(policy["exclude_from_judge_training"]),
        "historical_scores_hidden": True,
        "human_labels_hidden": True,
        "model_outputs_hidden": True,
    }


def make_request_id(task_tag: str, paper_id: str, criterion_name: str | None, model_role: str) -> str:
    scope = criterion_name if criterion_name is not None else "all"
    return f"REQ-{task_tag}-{paper_id}-{scope}-{RUN_ID}-{model_role}"


def make_example_id(task_tag: str, paper_id: str, criterion_name: str | None, model_role: str) -> str:
    scope = criterion_name if criterion_name is not None else "all"
    return f"TRAIN-{task_tag}-{paper_id}-{scope}-{RUN_ID}-{model_role}"


def system_prompt() -> str:
    return (
        "You are a benchmarking judge model. Emit exactly one compact single-line JSON object "
        "that matches judge_output_v1. Start with '{' and stop immediately after the matching "
        "final '}'. Do not add commentary, markdown, code fences, or trailing text. Preserve "
        "unavailable and deterministic_pending states. Use only evidence IDs already present in the request. "
        "Auxiliary supervision provenance: model-assisted double annotation + adjudication; "
        "not human-validated."
    )


def render_prompt(request_obj: dict[str, Any]) -> str:
    return (
        "[SYSTEM]\n"
        f"{system_prompt()}\n\n"
        "[USER]\n"
        "Return the judge_output_v1 response for this request.\n"
        f"{dumps_json_compact(request_obj)}\n\n"
        "[ASSISTANT]\n"
    )


def confidence_block(score_status: str, evidence_status: str, label_source: str) -> dict[str, Any]:
    if score_status == "scored" and evidence_status in {"partial", "observed"}:
        return {
            "confidence_score": 0.74 if evidence_status == "observed" else 0.61,
            "confidence_band": "medium" if evidence_status == "partial" else "high",
            "confidence_basis": [label_source, "builder_template_target"],
        }
    if score_status == "deterministic_pending":
        return {
            "confidence_score": 0.44,
            "confidence_band": "medium",
            "confidence_basis": [label_source, "deterministic_merge_deferred"],
        }
    return {
        "confidence_score": 0.23,
        "confidence_band": "low",
        "confidence_basis": [label_source, "missing_or_unavailable_state"],
    }


def concise_rationale(
    criterion_name: str,
    evidence_status: str,
    score_status: str,
) -> str:
    if score_status == "scored":
        return (
            f"The evidence card provides {evidence_status} support for {criterion_name}. "
            "The released auxiliary adjudication resolves this criterion as scored with the cited evidence."
        )
    if score_status == "deterministic_pending":
        return (
            f"The evidence card provides {evidence_status} evidence for {criterion_name}, "
            "but numeric authority remains outside the model. The target preserves deterministic_pending "
            "and defers scoring to the deterministic merge."
        )
    return (
        f"The released record does not support a scored output for {criterion_name}. "
        "The target preserves unavailable rather than inferring a value."
    )


def build_score_target(
    *,
    paper_id: str,
    criterion_name: str,
    model_role: str,
    model_id: str,
    adapter_id: str,
    cited_evidence_ids: list[str],
    evidence_status: str,
    missing_data_flag: str,
    score_status: str,
    score_value: int | None,
    label_source: str,
) -> dict[str, Any]:
    requires_merge = score_status == "deterministic_pending"
    decision = {
        "score_value": score_value,
        "score_status": score_status,
        "score_source": "model_inferred" if score_status == "scored" else "none",
        "evidence_status": evidence_status,
        "missing_data_flag": missing_data_flag,
        "requires_deterministic_merge": requires_merge,
        "requires_human_review": False,
    }
    confidence = confidence_block(score_status, evidence_status, label_source)
    return {
        "output_schema_version": JUDGE_OUTPUT_VERSION,
        "task_tag": "SCORE_CRITERION",
        "request_id": make_request_id("SCORE_CRITERION", paper_id, criterion_name, model_role),
        "paper_id": paper_id,
        "criterion_name": criterion_name,
        "model_role": model_role,
        "model_id": model_id,
        "adapter_id": adapter_id,
        "run_id": RUN_ID,
        "decision": decision,
        "subanswers": [],
        "cited_evidence_ids": cited_evidence_ids,
        "confidence": confidence,
        "concise_rationale": concise_rationale(criterion_name, evidence_status, score_status),
        "numeric_claim_audit": [],
        "quality_flags": {
            "requires_human_review": False,
            "requires_deterministic_merge": requires_merge,
            "contains_uncited_numeric_claim": False,
            "used_hidden_fields": False,
            "schema_valid": True,
        },
        "provenance": {
            "generated_at": utc_now(),
            "prompt_template_version": PROMPT_TEMPLATE_VERSION,
            "label_source": label_source,
            "builder": "tools/build_judge_dataset.py",
        },
    }


def score_summary(score_output: dict[str, Any]) -> dict[str, Any]:
    decision = score_output["decision"]
    return {
        "criterion_name": score_output["criterion_name"],
        "score_value": decision["score_value"],
        "score_status": decision["score_status"],
        "evidence_status": decision["evidence_status"],
        "missing_data_flag": decision["missing_data_flag"],
        "requires_deterministic_merge": decision["requires_deterministic_merge"],
        "requires_human_review": decision["requires_human_review"],
    }


def aggregate_release_recommendation(score_outputs: list[dict[str, Any]]) -> str:
    if any(item["decision"]["requires_human_review"] for item in score_outputs):
        return "requires_human_review"
    if any(item["decision"]["requires_deterministic_merge"] for item in score_outputs):
        return "ready_for_merge"
    return "model_only"


def build_aggregate_target(
    *,
    paper_id: str,
    model_role: str,
    model_id: str,
    adapter_id: str,
    score_outputs: list[dict[str, Any]],
) -> dict[str, Any]:
    unresolved = [
        item["criterion_name"]
        for item in score_outputs
        if item["decision"]["score_status"] != "scored" or item["decision"]["requires_human_review"]
    ]
    cited_union = sorted(
        {
            evidence_id
            for item in score_outputs
            for evidence_id in item.get("cited_evidence_ids", [])
        }
    )
    release_recommendation = aggregate_release_recommendation(score_outputs)
    requires_merge = release_recommendation == "ready_for_merge"
    paper_summary = (
        "Human-primary criteria are scored where supported, while deterministic-primary criteria "
        "remain explicitly routed to merge or unavailable handling."
    )
    return {
        "output_schema_version": JUDGE_OUTPUT_VERSION,
        "task_tag": "AGGREGATE_FINAL",
        "request_id": make_request_id("AGGREGATE_FINAL", paper_id, None, model_role),
        "paper_id": paper_id,
        "criterion_name": None,
        "model_role": model_role,
        "model_id": model_id,
        "adapter_id": adapter_id,
        "run_id": RUN_ID,
        "decision": {
            "criterion_results": [score_summary(item) for item in score_outputs],
            "release_recommendation": release_recommendation,
            "unresolved_criteria": unresolved,
            "paper_summary": paper_summary,
        },
        "subanswers": [],
        "cited_evidence_ids": cited_union,
        "confidence": {
            "confidence_score": 0.58 if unresolved else 0.71,
            "confidence_band": "medium",
            "confidence_basis": ["aggregate_template_target", "criterion_output_bundle"],
        },
        "concise_rationale": paper_summary,
        "numeric_claim_audit": [],
        "quality_flags": {
            "requires_human_review": release_recommendation == "requires_human_review",
            "requires_deterministic_merge": requires_merge,
            "contains_uncited_numeric_claim": False,
            "used_hidden_fields": False,
            "schema_valid": True,
        },
        "provenance": {
            "generated_at": utc_now(),
            "prompt_template_version": PROMPT_TEMPLATE_VERSION,
            "label_source": "auxiliary_locked_bundle",
            "builder": "tools/build_judge_dataset.py",
        },
    }


def build_score_request(
    *,
    manifest_row: ManifestRow,
    packet: dict[str, Any],
    card: dict[str, Any],
    merge_record: dict[str, Any] | None,
    criterion_name: str,
    model_role: str,
) -> dict[str, Any]:
    criterion_card = deepcopy(card["criteria_cards"][criterion_name])
    scoring_regime = (
        "human_primary" if criterion_name in HUMAN_PRIMARY_CRITERIA else "deterministic_primary"
    )
    deterministic_context_ref = None
    if merge_record is not None:
        deterministic_context_ref = {
            "merge_record_id": merge_record["merge_record_id"],
            "merge_record_version": merge_record["merge_record_version"],
            "merge_disposition": merge_record["merge_disposition"],
            "merge_target_namespace": merge_record["merge_target_namespace"],
        }
    return {
        "judge_contract_version": JUDGE_CONTRACT_VERSION,
        "task_tag": "SCORE_CRITERION",
        "request_id": make_request_id("SCORE_CRITERION", manifest_row.paper_id, criterion_name, model_role),
        "paper_id": manifest_row.paper_id,
        "packet_ref": manifest_row.packet_ref,
        "card_ref": manifest_row.card_ref,
        "corpus_role": manifest_row.corpus_role,
        "criterion_name": criterion_name,
        "model_role": model_role,
        "schema_refs": {
            "paper_packet_schema_version": manifest_row.paper_packet_schema_version,
            "evidence_card_schema_version": manifest_row.evidence_card_schema_version,
            "annotation_guide_version": "ANNOTATION_GUIDE_v1",
            "output_schema_version": manifest_row.judge_output_schema_version,
        },
        "split_guard": build_split_guard(packet),
        "input_payload": {
            "criterion_card": criterion_card,
            "extracted_evidence_bundle": None,
            "scoring_regime": scoring_regime,
            "deterministic_context_ref": deterministic_context_ref,
            "annotation_rules_ref": (
                "docs/annotation_guide.md"
            ),
        },
        "provenance": {
            "prompt_template_version": PROMPT_TEMPLATE_VERSION,
            "built_by": "project_release",
            "built_at": utc_now(),
        },
    }


def build_aggregate_request(
    *,
    manifest_row: ManifestRow,
    packet: dict[str, Any],
    card: dict[str, Any],
    model_role: str,
    score_outputs: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "judge_contract_version": JUDGE_CONTRACT_VERSION,
        "task_tag": "AGGREGATE_FINAL",
        "request_id": make_request_id("AGGREGATE_FINAL", manifest_row.paper_id, None, model_role),
        "paper_id": manifest_row.paper_id,
        "packet_ref": manifest_row.packet_ref,
        "card_ref": manifest_row.card_ref,
        "corpus_role": manifest_row.corpus_role,
        "criterion_name": None,
        "model_role": model_role,
        "schema_refs": {
            "paper_packet_schema_version": manifest_row.paper_packet_schema_version,
            "evidence_card_schema_version": manifest_row.evidence_card_schema_version,
            "annotation_guide_version": "ANNOTATION_GUIDE_v1",
            "output_schema_version": manifest_row.judge_output_schema_version,
        },
        "split_guard": build_split_guard(packet),
        "input_payload": {
            "paper_context": {
                "bibliographic_stub": card["bibliographic_stub"],
                "corpus_role": manifest_row.corpus_role,
                "study_stub": card["study_stub"],
            },
            "criterion_results": score_outputs,
            "release_context": {
                "is_focal_holdout": manifest_row.corpus_role == "focal_holdout",
                "human_freeze_occurred": True,
                "deterministic_merges_exist": True,
            },
            "control_comparison_ref": None,
        },
        "provenance": {
            "prompt_template_version": PROMPT_TEMPLATE_VERSION,
            "built_by": "project_release",
            "built_at": utc_now(),
        },
    }


def make_run_bundle_manifest(
    *,
    train_manifest_path: Path,
    dev_manifest_path: Path,
    gold_path: Path,
    merge_path: Path,
) -> dict[str, Any]:
    return {
        "run_id": RUN_ID,
        "prompt_template_version": PROMPT_TEMPLATE_VERSION,
        "judge_contract_version": JUDGE_CONTRACT_VERSION,
        "judge_output_version": JUDGE_OUTPUT_VERSION,
        "role_specs": ROLE_SPECS,
        "source_hashes": {
            "train_manifest": sha256_file(train_manifest_path),
            "dev_manifest": sha256_file(dev_manifest_path),
            "gold_release": sha256_file(gold_path),
            "deterministic_merge_ready_records": sha256_file(merge_path),
        },
        "scope_note": (
            "Reduced first release judge adapter dataset covers SCORE_CRITERION and AGGREGATE_FINAL only. "
            "EXTRACT_EVIDENCE is intentionally excluded because no canonical slot-level adjudicated release exists."
        ),
        "generated_at": utc_now(),
    }


def load_role_dataset(
    dataset_dir: Path,
    model_role: str,
    split: str,
) -> list[dict[str, Any]]:
    return load_jsonl(dataset_dir / f"{model_role}_{split}.jsonl")


def summarize_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for record in records:
        counts[record["task_tag"]] += 1
    return dict(sorted(counts.items()))
