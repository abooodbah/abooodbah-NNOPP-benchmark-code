"""Run dev evaluation and serving validation for one judge adapter."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
)

from judge_common import (
    CRITERIA,
    ROLE_SPECS,
    RUN_ID,
    build_aggregate_request,
    ensure_workspace_relative,
    load_json,
    load_role_dataset,
    render_prompt,
    write_json,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-root", default=".")
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--model-role", choices=sorted(ROLE_SPECS), required=True)
    parser.add_argument("--base-model-path", required=True)
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--eval-root", default="results/judge")
    parser.add_argument("--run-id", default=RUN_ID)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    return parser.parse_args()


def extract_complete_json_object(text: str) -> tuple[str | None, str | None]:
    stripped = text.strip()
    if not stripped:
        return None, "empty_generation"
    start = stripped.find("{")
    if start == -1:
        return None, "missing_json_object_start"
    if stripped[:start].strip():
        return None, "leading_text_before_json_object"
    depth = 0
    in_string = False
    escape = False
    for index, char in enumerate(stripped[start:], start=start):
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                candidate = stripped[start : index + 1]
                trailing = stripped[index + 1 :].strip()
                if trailing:
                    return None, "trailing_text_after_json_object"
                return candidate, None
    return None, "incomplete_json_object"


def _is_scalar_of_type(value: Any, allowed: tuple[type, ...]) -> bool:
    if value is None:
        return type(None) in allowed
    return isinstance(value, allowed)


def validate_score_output(payload: Any) -> list[str]:
    errors: list[str] = []
    required_scalar_fields = {
        "output_schema_version": (str,),
        "task_tag": (str,),
        "request_id": (str,),
        "paper_id": (str,),
        "criterion_name": (str,),
        "model_role": (str,),
        "model_id": (str,),
        "adapter_id": (str,),
        "run_id": (str,),
        "concise_rationale": (str,),
    }
    if not isinstance(payload, dict):
        return ["root:not_object"]
    for field_name, allowed in required_scalar_fields.items():
        if field_name not in payload:
            errors.append(f"{field_name}:missing")
        elif not _is_scalar_of_type(payload[field_name], allowed):
            errors.append(f"{field_name}:wrong_type")
    for list_field in ("subanswers", "cited_evidence_ids", "numeric_claim_audit"):
        if list_field not in payload:
            errors.append(f"{list_field}:missing")
        elif not isinstance(payload[list_field], list):
            errors.append(f"{list_field}:wrong_type")

    decision = payload.get("decision")
    if not isinstance(decision, dict):
        errors.append("decision:missing_or_not_object")
    else:
        decision_types = {
            "score_value": (int, float, type(None)),
            "score_status": (str,),
            "score_source": (str,),
            "evidence_status": (str,),
            "missing_data_flag": (str,),
            "requires_deterministic_merge": (bool,),
            "requires_human_review": (bool,),
        }
        for field_name, allowed in decision_types.items():
            if field_name not in decision:
                errors.append(f"decision.{field_name}:missing")
            elif not _is_scalar_of_type(decision[field_name], allowed):
                errors.append(f"decision.{field_name}:wrong_type")

    confidence = payload.get("confidence")
    if not isinstance(confidence, dict):
        errors.append("confidence:missing_or_not_object")
    else:
        if not _is_scalar_of_type(confidence.get("confidence_score"), (int, float)):
            errors.append("confidence.confidence_score:wrong_type")
        if not _is_scalar_of_type(confidence.get("confidence_band"), (str,)):
            errors.append("confidence.confidence_band:wrong_type")
        if not isinstance(confidence.get("confidence_basis"), list):
            errors.append("confidence.confidence_basis:wrong_type")

    quality_flags = payload.get("quality_flags")
    if not isinstance(quality_flags, dict):
        errors.append("quality_flags:missing_or_not_object")
    else:
        for field_name in (
            "requires_human_review",
            "requires_deterministic_merge",
            "contains_uncited_numeric_claim",
            "used_hidden_fields",
            "schema_valid",
        ):
            if not isinstance(quality_flags.get(field_name), bool):
                errors.append(f"quality_flags.{field_name}:wrong_type")

    provenance = payload.get("provenance")
    if not isinstance(provenance, dict):
        errors.append("provenance:missing_or_not_object")
    else:
        for field_name in ("generated_at", "prompt_template_version", "label_source", "builder"):
            if not _is_scalar_of_type(provenance.get(field_name), (str,)):
                errors.append(f"provenance.{field_name}:wrong_type")

    if payload.get("task_tag") != "SCORE_CRITERION":
        errors.append("task_tag:not_score_criterion")
    return errors


def validate_aggregate_output(payload: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(payload, dict):
        return ["root:not_object"]
    required_scalar_fields = {
        "output_schema_version": (str,),
        "task_tag": (str,),
        "request_id": (str,),
        "paper_id": (str,),
        "model_role": (str,),
        "model_id": (str,),
        "adapter_id": (str,),
        "run_id": (str,),
        "concise_rationale": (str,),
    }
    for field_name, allowed in required_scalar_fields.items():
        if field_name not in payload:
            errors.append(f"{field_name}:missing")
        elif not _is_scalar_of_type(payload[field_name], allowed):
            errors.append(f"{field_name}:wrong_type")
    if payload.get("criterion_name", None) is not None:
        errors.append("criterion_name:not_null")
    for list_field in ("subanswers", "cited_evidence_ids", "numeric_claim_audit"):
        if list_field not in payload:
            errors.append(f"{list_field}:missing")
        elif not isinstance(payload[list_field], list):
            errors.append(f"{list_field}:wrong_type")

    decision = payload.get("decision")
    if not isinstance(decision, dict):
        errors.append("decision:missing_or_not_object")
    else:
        if not isinstance(decision.get("criterion_results"), list):
            errors.append("decision.criterion_results:wrong_type")
        else:
            for index, row in enumerate(decision["criterion_results"]):
                if not isinstance(row, dict):
                    errors.append(f"decision.criterion_results[{index}]:not_object")
                    continue
                for field_name, allowed in {
                    "criterion_name": (str,),
                    "score_value": (int, float, type(None)),
                    "score_status": (str,),
                    "evidence_status": (str,),
                    "missing_data_flag": (str,),
                    "requires_deterministic_merge": (bool,),
                    "requires_human_review": (bool,),
                }.items():
                    if field_name not in row:
                        errors.append(f"decision.criterion_results[{index}].{field_name}:missing")
                    elif not _is_scalar_of_type(row[field_name], allowed):
                        errors.append(f"decision.criterion_results[{index}].{field_name}:wrong_type")
        if not _is_scalar_of_type(decision.get("release_recommendation"), (str,)):
            errors.append("decision.release_recommendation:wrong_type")
        if not isinstance(decision.get("unresolved_criteria"), list):
            errors.append("decision.unresolved_criteria:wrong_type")
        if not _is_scalar_of_type(decision.get("paper_summary"), (str,)):
            errors.append("decision.paper_summary:wrong_type")

    confidence = payload.get("confidence")
    if not isinstance(confidence, dict):
        errors.append("confidence:missing_or_not_object")
    else:
        if not _is_scalar_of_type(confidence.get("confidence_score"), (int, float)):
            errors.append("confidence.confidence_score:wrong_type")
        if not _is_scalar_of_type(confidence.get("confidence_band"), (str,)):
            errors.append("confidence.confidence_band:wrong_type")
        if not isinstance(confidence.get("confidence_basis"), list):
            errors.append("confidence.confidence_basis:wrong_type")

    quality_flags = payload.get("quality_flags")
    if not isinstance(quality_flags, dict):
        errors.append("quality_flags:missing_or_not_object")
    else:
        for field_name in (
            "requires_human_review",
            "requires_deterministic_merge",
            "contains_uncited_numeric_claim",
            "used_hidden_fields",
            "schema_valid",
        ):
            if not isinstance(quality_flags.get(field_name), bool):
                errors.append(f"quality_flags.{field_name}:wrong_type")

    provenance = payload.get("provenance")
    if not isinstance(provenance, dict):
        errors.append("provenance:missing_or_not_object")
    else:
        for field_name in ("generated_at", "prompt_template_version", "label_source", "builder"):
            if not _is_scalar_of_type(provenance.get(field_name), (str,)):
                errors.append(f"provenance.{field_name}:wrong_type")

    if payload.get("task_tag") != "AGGREGATE_FINAL":
        errors.append("task_tag:not_aggregate_final")
    return errors


def parse_and_validate_output(
    text: str,
    expected_task_tag: str,
) -> tuple[dict[str, Any] | None, str | None]:
    candidate_text, extraction_error = extract_complete_json_object(text)
    if candidate_text is None:
        return None, extraction_error
    try:
        parsed = json.loads(candidate_text)
    except json.JSONDecodeError as exc:
        return None, f"json_decode_error:{exc.msg}"
    errors = (
        validate_score_output(parsed)
        if expected_task_tag == "SCORE_CRITERION"
        else validate_aggregate_output(parsed)
    )
    if errors:
        return None, f"schema_validation_error:{';'.join(errors[:8])}"
    return parsed, None


class BalancedJsonStoppingCriteria(StoppingCriteria):
    def __init__(self, tokenizer: Any, prompt_length: int) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        completion_ids = input_ids[0][self.prompt_length :]
        if completion_ids.numel() == 0:
            return False
        completion_text = self.tokenizer.decode(completion_ids, skip_special_tokens=True)
        candidate_text, extraction_error = extract_complete_json_object(completion_text)
        return candidate_text is not None and extraction_error is None


def render_generation(
    *,
    tokenizer: Any,
    model: Any,
    prompt_text: str,
    max_new_tokens: int,
    expected_task_tag: str,
) -> tuple[str, dict[str, Any] | None, str | None]:
    encoded = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    stopping_criteria = StoppingCriteriaList(
        [BalancedJsonStoppingCriteria(tokenizer, encoded["input_ids"].shape[1])]
    )
    generated = model.generate(
        **encoded,
        do_sample=False,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        stopping_criteria=stopping_criteria,
    )
    output_tokens = generated[0][encoded["input_ids"].shape[1] :]
    completion_text = tokenizer.decode(output_tokens, skip_special_tokens=True)
    parsed, error = parse_and_validate_output(completion_text, expected_task_tag)
    return completion_text, parsed, error


def criterion_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_criterion: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "count": 0,
            "json_valid": 0,
            "score_status_match": 0,
            "evidence_status_match": 0,
            "missing_data_flag_match": 0,
            "numeric_count": 0,
            "mae_total": 0.0,
            "hallucinated_numeric_claims": 0,
            "total_numeric_claims": 0,
        }
    )
    for record in records:
        gold = record["gold"]
        criterion_name = gold["criterion_name"]
        bucket = by_criterion[criterion_name]
        bucket["count"] += 1
        parsed = record["prediction"]
        if parsed is None:
            continue
        bucket["json_valid"] += 1
        gold_decision = gold["decision"]
        pred_decision = parsed.get("decision", {})
        if pred_decision.get("score_status") == gold_decision["score_status"]:
            bucket["score_status_match"] += 1
        if pred_decision.get("evidence_status") == gold_decision["evidence_status"]:
            bucket["evidence_status_match"] += 1
        if pred_decision.get("missing_data_flag") == gold_decision["missing_data_flag"]:
            bucket["missing_data_flag_match"] += 1
        gold_value = gold_decision["score_value"]
        pred_value = pred_decision.get("score_value")
        if isinstance(gold_value, (int, float)) and isinstance(pred_value, (int, float)):
            bucket["numeric_count"] += 1
            bucket["mae_total"] += abs(float(pred_value) - float(gold_value))
        numeric_claims = parsed.get("numeric_claim_audit", [])
        bucket["total_numeric_claims"] += len(numeric_claims)
        bucket["hallucinated_numeric_claims"] += sum(
            1 for claim in numeric_claims if claim.get("verification_status") == "unsupported"
        )
        if parsed.get("quality_flags", {}).get("contains_uncited_numeric_claim"):
            bucket["hallucinated_numeric_claims"] += 1
            bucket["total_numeric_claims"] += 1
    return by_criterion


def aggregate_summary(parsed_records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [row for row in parsed_records if row["prediction"] is not None]
    return {
        "count": len(parsed_records),
        "json_valid": len(valid),
        "ready_for_merge": sum(
            1
            for row in valid
            if row["prediction"].get("decision", {}).get("release_recommendation") == "ready_for_merge"
        ),
        "requires_human_review": sum(
            1
            for row in valid
            if row["prediction"].get("decision", {}).get("release_recommendation") == "requires_human_review"
        ),
    }


def main() -> None:
    args = parse_args()
    workspace_root = Path(args.workspace_root).resolve()
    dataset_dir = ensure_workspace_relative(args.dataset_dir, workspace_root)
    adapter_dir = Path(args.adapter_dir).resolve()
    eval_root = ensure_workspace_relative(args.eval_root, workspace_root)
    role_eval_root = eval_root / args.run_id / args.model_role
    raw_root = role_eval_root / "raw_outputs"
    parsed_root = role_eval_root / "parsed"
    raw_root.mkdir(parents=True, exist_ok=True)
    parsed_root.mkdir(parents=True, exist_ok=True)

    dev_records = load_role_dataset(dataset_dir, args.model_role, "dev")
    role_score_records = [row for row in dev_records if row["task_tag"] == "SCORE_CRITERION"]
    role_aggregate_records = [row for row in dev_records if row["task_tag"] == "AGGREGATE_FINAL"]

    tokenizer = AutoTokenizer.from_pretrained(args.base_model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval().to("cuda")

    parsed_score_rows: list[dict[str, Any]] = []
    for record in role_score_records:
        completion_text, parsed, error = render_generation(
            tokenizer=tokenizer,
            model=model,
            prompt_text=record["prompt_text"],
            max_new_tokens=args.max_new_tokens,
            expected_task_tag="SCORE_CRITERION",
        )
        raw_payload = {
            "example_id": record["example_id"],
            "paper_id": record["paper_id"],
            "criterion_name": record["criterion_name"],
            "completion_text": completion_text,
            "parse_error": error,
        }
        parsed_payload = {
            "example_id": record["example_id"],
            "paper_id": record["paper_id"],
            "criterion_name": record["criterion_name"],
            "prediction": parsed,
            "gold": record["target_json"],
            "parse_error": error,
        }
        parsed_score_rows.append(parsed_payload)
        write_json(raw_root / f"{record['example_id']}.json", raw_payload)

    criterion_stats = criterion_metrics(parsed_score_rows)
    write_jsonl(parsed_root / "score_criterion_predictions.jsonl", parsed_score_rows)

    criterion_rows: list[dict[str, Any]] = []
    numeric_claim_rows: list[dict[str, Any]] = []
    error_lines = [
        "# Judge Error Slices",
        "",
        f"Model role: `{args.model_role}`",
        "",
    ]
    for criterion, stats in sorted(criterion_stats.items()):
        criterion_rows.append(
            {
                "criterion_name": criterion,
                "count": stats["count"],
                "json_valid_rate": stats["json_valid"] / stats["count"] if stats["count"] else 0.0,
                "score_status_agreement": (
                    stats["score_status_match"] / stats["count"] if stats["count"] else 0.0
                ),
                "evidence_status_agreement": (
                    stats["evidence_status_match"] / stats["count"] if stats["count"] else 0.0
                ),
                "missing_data_flag_agreement": (
                    stats["missing_data_flag_match"] / stats["count"] if stats["count"] else 0.0
                ),
                "mae": stats["mae_total"] / stats["numeric_count"] if stats["numeric_count"] else "",
                "hallucinated_numeric_claim_rate": (
                    stats["hallucinated_numeric_claims"] / stats["total_numeric_claims"]
                    if stats["total_numeric_claims"]
                    else 0.0
                ),
            }
        )
    for row in parsed_score_rows:
        prediction = row["prediction"]
        if prediction is None:
            error_lines.append(
                f"- Invalid JSON: `{row['paper_id']}` / `{row['criterion_name']}` -> `{row['parse_error']}`"
            )
            continue
        gold_decision = row["gold"]["decision"]
        pred_decision = prediction.get("decision", {})
        if pred_decision.get("score_status") != gold_decision["score_status"]:
            error_lines.append(
                f"- Score-status mismatch: `{row['paper_id']}` / `{row['criterion_name']}` "
                f"pred=`{pred_decision.get('score_status')}` gold=`{gold_decision['score_status']}`"
            )
        if pred_decision.get("evidence_status") != gold_decision["evidence_status"]:
            error_lines.append(
                f"- Evidence-status mismatch: `{row['paper_id']}` / `{row['criterion_name']}` "
                f"pred=`{pred_decision.get('evidence_status')}` gold=`{gold_decision['evidence_status']}`"
            )
        for claim in prediction.get("numeric_claim_audit", []):
            numeric_claim_rows.append(
                {
                    "paper_id": row["paper_id"],
                    "criterion_name": row["criterion_name"],
                    "claim_id": claim.get("claim_id"),
                    "numeric_value": claim.get("numeric_value"),
                    "unit": claim.get("unit"),
                    "claim_context": claim.get("claim_context"),
                    "verification_status": claim.get("verification_status"),
                }
            )

    aggregate_input_by_paper: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in parsed_score_rows:
        if row["prediction"] is not None:
            aggregate_input_by_paper[row["paper_id"]].append(row["prediction"])

    serving_rows: list[dict[str, Any]] = []
    aggregate_gold_lookup = {row["paper_id"]: row for row in role_aggregate_records}
    for paper_id, criterion_outputs in aggregate_input_by_paper.items():
        if len(criterion_outputs) != len(CRITERIA):
            continue
        gold_record = aggregate_gold_lookup[paper_id]
        packet = load_json(ensure_workspace_relative(gold_record["packet_ref"], workspace_root))
        card = load_json(ensure_workspace_relative(gold_record["card_ref"], workspace_root))
        aggregate_request = build_aggregate_request(
            manifest_row=type(
                "ManifestShim",
                (),
                {
                    "paper_id": paper_id,
                    "packet_ref": gold_record["packet_ref"],
                    "card_ref": gold_record["card_ref"],
                    "corpus_role": "auxiliary_candidate",
                    "paper_packet_schema_version": "paper_packet_v1",
                    "evidence_card_schema_version": "evidence_card_v1",
                    "judge_output_schema_version": "judge_output_v1",
                },
            )(),
            packet=packet,
            card=card,
            model_role=args.model_role,
            score_outputs=sorted(
                criterion_outputs,
                key=lambda item: CRITERIA.index(item["criterion_name"]),
            ),
        )
        completion_text, parsed, error = render_generation(
            tokenizer=tokenizer,
            model=model,
            prompt_text=render_prompt(aggregate_request),
            max_new_tokens=args.max_new_tokens,
            expected_task_tag="AGGREGATE_FINAL",
        )
        write_json(
            raw_root / f"AGGREGATE-{paper_id}-{args.model_role}.json",
            {
                "paper_id": paper_id,
                "task_tag": "AGGREGATE_FINAL",
                "completion_text": completion_text,
                "parse_error": error,
            },
        )
        serving_rows.append(
            {
                "paper_id": paper_id,
                "request": aggregate_request,
                "prediction": parsed,
                "gold": gold_record["target_json"],
                "parse_error": error,
                "completion_text": completion_text,
            }
        )

    aggregate_stats = aggregate_summary(serving_rows)
    write_jsonl(parsed_root / "aggregate_serving_predictions.jsonl", serving_rows)
    if not numeric_claim_rows:
        numeric_claim_rows.append(
            {
                "paper_id": "",
                "criterion_name": "",
                "claim_id": "",
                "numeric_value": "",
                "unit": "",
                "claim_context": "",
                "verification_status": "",
            }
        )

    with (role_eval_root / "criterion_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "criterion_name",
                "count",
                "json_valid_rate",
                "score_status_agreement",
                "evidence_status_agreement",
                "missing_data_flag_agreement",
                "mae",
                "hallucinated_numeric_claim_rate",
            ],
        )
        writer.writeheader()
        writer.writerows(criterion_rows)

    with (role_eval_root / "numeric_claim_audit.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "paper_id",
                "criterion_name",
                "claim_id",
                "numeric_value",
                "unit",
                "claim_context",
                "verification_status",
            ],
        )
        writer.writeheader()
        writer.writerows(numeric_claim_rows)

    if len(error_lines) == 4:
        error_lines.append("- No invalid JSON or decision-field mismatches were observed on the dev set.")
    (role_eval_root / "error_slices.md").write_text(
        "\n".join(error_lines) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    summary_payload = {
        "run_id": args.run_id,
        "model_role": args.model_role,
        "base_model_id": ROLE_SPECS[args.model_role]["hf_id"],
        "score_criterion_count": len(role_score_records),
        "aggregate_gold_count": len(role_aggregate_records),
        "criterion_metrics": {
            criterion: {
                "count": stats["count"],
                "json_valid_rate": stats["json_valid"] / stats["count"] if stats["count"] else 0.0,
                "score_status_agreement": (
                    stats["score_status_match"] / stats["count"] if stats["count"] else 0.0
                ),
                "evidence_status_agreement": (
                    stats["evidence_status_match"] / stats["count"] if stats["count"] else 0.0
                ),
                "missing_data_flag_agreement": (
                    stats["missing_data_flag_match"] / stats["count"] if stats["count"] else 0.0
                ),
                "mae": stats["mae_total"] / stats["numeric_count"] if stats["numeric_count"] else None,
                "hallucinated_numeric_claim_rate": (
                    stats["hallucinated_numeric_claims"] / stats["total_numeric_claims"]
                    if stats["total_numeric_claims"]
                    else 0.0
                ),
            }
            for criterion, stats in criterion_stats.items()
        },
        "aggregate_serving_validation": aggregate_stats,
    }
    write_json(role_eval_root / "summary_metrics.json", summary_payload)


if __name__ == "__main__":
    main()
