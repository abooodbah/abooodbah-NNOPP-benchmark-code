from __future__ import annotations

import csv
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from build_focal_packets import (
    APPLICATION_RULES,
    CRITERIA,
    PacketBuilder,
    TASK_RULES,
    build_card,
    collect_lines,
    collect_matches,
    extract_abstract,
    extract_datasets,
    extract_hardware,
    extract_metric_points,
    extract_pages,
    extract_scale_mentions,
    extract_software,
    first_line_match,
    infer_deployment_scope,
    infer_labels,
    infer_parallelism,
    relpath,
    write_json,
    yes_no_unclear,
    ROOT,
)


MANIFEST_CSV = ROOT / "corpus" / "auxiliary" / "auxiliary_manifest.csv"
TRACK_A_CANDIDATES = ROOT / "corpus" / "auxiliary" / "track_a_candidates.md"
TRACK_B_CANDIDATES = ROOT / "corpus" / "auxiliary" / "track_b_candidates.md"
AUXILIARY_DIR = ROOT / "data" / "papers" / "auxiliary"
PACKET_DIR = ROOT / "artifacts" / "auxiliary" / "paper_packets"
CARD_DIR = ROOT / "artifacts" / "auxiliary" / "evidence_cards"
INDEX_PATH = ROOT / "artifacts" / "auxiliary" / "auxiliary_packet_build_index.md"
NOW = datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")

VENUE_PATTERNS = [
    ("arXiv", r"\barxiv\b", "preprint"),
    ("ICLR", r"\biclr\b", "conference"),
    ("ICML", r"\bicml\b", "conference"),
    ("NeurIPS", r"\bneurips\b|\bnips\b", "conference"),
    ("ICPP", r"\bicpp\b", "conference"),
    ("PPoPP", r"\bppopp\b", "conference"),
    ("SC", r"\bsc'?2\d\b|\bsupercomputing\b", "conference"),
    ("OSDI", r"\bosdi\b", "conference"),
    ("USENIX", r"\busenix\b", "conference"),
    ("VLDB", r"\bvldb\b", "conference"),
    ("ISCA", r"\bisca\b", "conference"),
    ("Proc. IEEE", r"proc(?:eedings)?\.?\s+ieee", "journal"),
    ("IEEE", r"\bieee\b", "conference"),
    ("ACM", r"\bacm\b", "conference"),
    ("Microsoft Research", r"microsoft research", "technical_report"),
]


def load_manifest() -> list[dict[str, str]]:
    with MANIFEST_CSV.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def infer_publication_type_from_venue(venue: str | None) -> str | None:
    if not venue:
        return None
    lowered = venue.lower()
    if "arxiv" in lowered:
        return "preprint"
    if any(token in lowered for token in ["journal", "proc. ieee"]):
        return "journal"
    if any(token in lowered for token in ["workshop", "conference", "symposium", "osdi", "vldb", "isca", "sc", "icpp", "ppopp"]):
        return "conference"
    if "microsoft research" in lowered:
        return "technical_report"
    return None


def parse_track_a_metadata() -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}
    for line in TRACK_A_CANDIDATES.read_text(encoding="utf-8").splitlines():
        if not (line.startswith("| C-") or line.startswith("| T-")):
            continue
        parts = [part.strip() for part in line.split("|")[1:-1]]
        if len(parts) < 8:
            continue
        title = parts[1]
        year = int(parts[3]) if parts[3].isdigit() else None
        venue = parts[4] or None
        metadata[title] = {
            "year": year,
            "venue": venue,
            "publication_type": infer_publication_type_from_venue(venue),
            "year_source": "track_a_candidates",
        }
    return metadata


def parse_track_b_metadata() -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}
    for line in TRACK_B_CANDIDATES.read_text(encoding="utf-8").splitlines():
        if not (line.startswith("| R-") or line.startswith("| T-")):
            continue
        parts = [part.strip() for part in line.split("|")[1:-1]]
        if len(parts) < 6:
            continue
        title = parts[1]
        source = parts[2]
        year = None
        venue = None
        publication_type = None
        arxiv_match = re.search(r"arXiv:(\d{2})(\d{2})\.\d+", source, flags=re.IGNORECASE)
        if arxiv_match:
            year = 2000 + int(arxiv_match.group(1))
            venue = "arXiv"
            publication_type = "preprint"
        elif re.search(r"osdi\s*20\d{2}", source, flags=re.IGNORECASE):
            year_match = re.search(r"(20\d{2})", source)
            year = int(year_match.group(1)) if year_match else None
            venue = "OSDI"
            publication_type = "conference"
        elif "Microsoft Research" in source:
            venue = "Microsoft Research"
            publication_type = "technical_report"
        metadata[title] = {
            "year": year,
            "venue": venue,
            "publication_type": publication_type,
            "year_source": "track_b_candidates" if year is not None else "track_b_candidates_needs_pdf_inference",
        }
    return metadata


def infer_year_from_text(pages: list[str]) -> tuple[int, str]:
    combined = "\n".join(pages[:2])
    arxiv_match = re.search(r"arXiv:(\d{2})(\d{2})\.\d+", combined, flags=re.IGNORECASE)
    if arxiv_match:
        return 2000 + int(arxiv_match.group(1)), "pdf_arxiv_id"

    years = re.findall(r"\b(19\d{2}|20[0-2]\d)\b", combined[:2200])
    filtered = [int(year) for year in years if 1990 <= int(year) <= 2026]
    if filtered:
        return filtered[0], "pdf_first_page_year"
    return 2026, "fallback_current_year"


def infer_venue_from_text(pages: list[str]) -> tuple[str | None, str | None]:
    combined = "\n".join(pages[:2])
    for venue, pattern, publication_type in VENUE_PATTERNS:
        if re.search(pattern, combined, flags=re.IGNORECASE):
            return venue, publication_type
    return None, None


def corpus_split_policy(split: str) -> dict[str, Any]:
    return {
        "exclude_from_model_training": split != "train",
        "exclude_from_model_dev": split != "dev",
        "exclude_from_calibration": split != "calibration",
        "exclude_from_judge_training": split != "train",
        "annotation_visibility_of_historical_scores": "hidden",
        "assigned_split": split,
    }


def provenance_notes(row: dict[str, str], pdf_path: Path, has_abstract: bool, evidence_count: int, year_source: str) -> list[str]:
    notes = [
        "Bootstrap auxiliary packet generated from the frozen auxiliary manifest and the local PDF text using heuristic extraction.",
        "Criterion evidence is literature-only and conservative; missing-data flags remain explicit instead of inferred.",
        f"Frozen manifest source group: {row['source_group']}.",
        f"Frozen manifest admission note: {row['admission_note']}.",
        f"Assigned auxiliary split: {row['split']}.",
        f"Local source PDF: {relpath(pdf_path)}",
        f"Bootstrap extraction captured {evidence_count} evidence spans.",
        f"Bibliography year source: {year_source}.",
    ]
    if not has_abstract:
        notes.append("Abstract extraction failed or was incomplete; packet relies more heavily on title and sparse in-text signals.")
    return notes


def build_packet(row: dict[str, str], track_a_meta: dict[str, dict[str, Any]], track_b_meta: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    paper_id = row["aux_id"]
    pdf_path = AUXILIARY_DIR / row["local_filename"]
    pages = extract_pages(pdf_path)
    full_text = "\n".join(pages)
    lines = collect_lines(pages)
    abstract, abstract_page = extract_abstract(pages)
    builder = PacketBuilder(paper_id)

    title = row["title"]
    title_evidence = builder.add_span(
        criterion_tags=["novelty", "complexity", "usefulness"],
        page=1,
        claim_type="title",
        excerpt=title,
        locator_extra={"section": "title"},
    )
    abstract_evidence = None
    if abstract:
        abstract_evidence = builder.add_span(
            criterion_tags=["novelty", "performance", "usefulness", "complexity"],
            page=abstract_page,
            claim_type="abstract",
            excerpt=abstract,
            locator_extra={"section": "abstract"},
        )

    label_text = " ".join(filter(None, [title, abstract or ""]))
    task_fallback = ["benchmarking"] if row["family_bucket"] == "benchmark_or_framework" else ["parallel_training_or_inference"]
    application_fallback = ["systems"] if row["family_bucket"] == "benchmark_or_framework" else [row["family_bucket"]]
    parallelism_types, parallelism_summary = infer_parallelism(title, abstract, full_text)
    task_family = infer_labels(label_text, TASK_RULES, task_fallback)
    application_domain = infer_labels(label_text, APPLICATION_RULES, application_fallback)

    dataset_entries = extract_datasets(lines, abstract)
    dataset_evidence_ids: dict[str, str] = {}
    for entry in dataset_entries:
        matched = first_line_match(lines, [rf"\b{re.escape(entry['dataset_name'])}\b"])
        page = matched["page"] if matched else abstract_page
        excerpt = matched["text"] if matched else f"Dataset mention inferred from abstract/title context: {entry['dataset_name']}"
        dataset_evidence_ids[entry["dataset_name"]] = builder.add_span(
            criterion_tags=["performance", "usefulness"],
            page=page,
            claim_type="dataset",
            excerpt=excerpt,
        )

    hardware_entries = extract_hardware(lines)
    hardware_evidence_ids: dict[str, str] = {}
    for entry in hardware_entries:
        hardware_evidence_ids[entry["platform_label"]] = builder.add_span(
            criterion_tags=["portability", "performance", "scalability"],
            page=entry["page"],
            claim_type="hardware",
            excerpt=entry["source_line"],
        )

    software_stack = extract_software(full_text)
    software_spans: list[str] = []
    for software in software_stack[:4]:
        matched = first_line_match(lines, [rf"\b{re.escape(software)}\b"])
        if matched:
            software_spans.append(
                builder.add_span(
                    criterion_tags=["complexity", "portability"],
                    page=matched["page"],
                    claim_type="software_stack",
                    excerpt=matched["text"],
                )
            )

    baseline_match = first_line_match(lines, [r"\bbaseline\b", r"\bcompared to\b", r"\bcompare with\b", r"\brelative to\b"])
    baseline_span_ids: list[str] = []
    baseline_label = "paper_reported_baseline"
    if baseline_match:
        baseline_label = baseline_match["text"][:180]
        baseline_span_ids.append(
            builder.add_span(
                criterion_tags=["performance", "scalability"],
                page=baseline_match["page"],
                claim_type="baseline",
                excerpt=baseline_match["text"],
            )
        )

    performance_matches = collect_matches(
        lines,
        [r"speedup", r"throughput", r"latency", r"runtime", r"time-to-accuracy", r"accelerate", r"efficiency"],
        limit=4,
    )
    performance_span_ids = [
        builder.add_span(
            criterion_tags=["performance", "scalability"],
            page=item["page"],
            claim_type="performance_metric",
            excerpt=item["text"],
        )
        for item in performance_matches
    ]

    scale_mentions = extract_scale_mentions(lines)
    scale_span_ids = {
        item["scale_label"]: builder.add_span(
            criterion_tags=["scalability", "performance"],
            page=item["page"],
            claim_type="scale_level",
            excerpt=item["source_line"],
        )
        for item in scale_mentions
    }

    sustainability_matches = collect_matches(
        lines,
        [r"\benergy\b", r"\benergy-efficient\b", r"\bpower\b", r"\bwatt(?:s)?\b", r"\bmemory bandwidth\b"],
        limit=4,
    )
    sustainability_span_ids = [
        builder.add_span(
            criterion_tags=["sustainability", "performance"],
            page=item["page"],
            claim_type="sustainability_signal",
            excerpt=item["text"],
        )
        for item in sustainability_matches
    ]

    novelty_text = " ".join(filter(None, [title, abstract or ""])).lower()
    novelty_yes = True if any(keyword in novelty_text for keyword in ["propose", "novel", "new ", "first "]) else None
    usefulness_yes = (
        True
        if any(keyword in novelty_text for keyword in ["application", "deploy", "service", "real-time", "efficiently", "scalable", "benchmark"])
        else None
    )

    runtime_points = extract_metric_points(performance_matches, "runtime")
    speedup_points = extract_metric_points(performance_matches, "speedup")
    efficiency_points = extract_metric_points(performance_matches, "efficiency")
    power_points = extract_metric_points(sustainability_matches, "power")

    datasets = [
        {
            "dataset_name": entry["dataset_name"],
            "dataset_role": None,
            "dataset_scale": None,
            "evidence_span_ids": [dataset_evidence_ids[entry["dataset_name"]]],
        }
        for entry in dataset_entries
    ]
    hardware_mentions = [
        {
            "platform_label": entry["platform_label"],
            "accelerator_type": entry["accelerator_type"],
            "accelerator_count": entry["accelerator_count"],
            "node_count": entry["node_count"],
            "interconnect": None,
            "support_quality": None,
            "evidence_span_ids": [hardware_evidence_ids[entry["platform_label"]]],
        }
        for entry in hardware_entries
    ]
    scale_measurements = [
        {
            "scale_label": item["scale_label"],
            "processor_or_device_count": item["count"],
            "node_count": item["count"] if item["unit"].startswith("node") else None,
            "execution_time_seconds": None,
            "throughput_value": None,
            "speedup_vs_baseline": None,
            "strong_scaling_efficiency": None,
            "system_power_watts": None,
            "avg_memory_bandwidth_gbps": None,
            "evidence_mode": "literature",
            "evidence_span_ids": [scale_span_ids[item["scale_label"]]],
        }
        for item in scale_mentions
    ]

    novelty_ids = [title_evidence] + ([abstract_evidence] if abstract_evidence else [])
    portability_ids = list(hardware_evidence_ids.values()) + software_spans[:2]
    complexity_ids = software_spans or novelty_ids[:1]
    usefulness_ids = novelty_ids + list(dataset_evidence_ids.values())[:2]

    criteria_evidence = {
        "novelty": {
            "criterion_name": "novelty",
            "evidence_status": "partial" if novelty_ids else "unavailable",
            "missing_data_flag": "not_missing" if novelty_ids else "not_reported_in_source",
            "evidence_span_ids": novelty_ids,
            "normalized_observations": [abstract[:280]] if abstract else [f"Bootstrap novelty view derived from title: {title}"],
            "literature_mode_allowed": True,
            "observed_mode_fields_needed": [],
            "algorithmic_novelty_claim": {"value": yes_no_unclear(novelty_yes), "evidence_span_ids": novelty_ids[:1]},
            "conceptual_innovation_claim": {"value": "unclear", "evidence_span_ids": novelty_ids[:1]},
            "design_originality_claim": {"value": "unclear", "evidence_span_ids": novelty_ids[:1]},
            "field_impact_claim": {"value": "unclear", "evidence_span_ids": novelty_ids[:1]},
            "unmet_need_claim": {"value": "unclear", "evidence_span_ids": novelty_ids[:1]},
        },
        "portability": {
            "criterion_name": "portability",
            "evidence_status": "partial" if portability_ids else "unavailable",
            "missing_data_flag": "not_missing" if portability_ids else "not_reported_in_source",
            "evidence_span_ids": portability_ids,
            "normalized_observations": [
                "Hardware or software platform mentions indicate deployment context, but cross-platform validation remains sparse in the bootstrap packet."
            ]
            if portability_ids
            else ["No explicit portability evidence was extracted from the PDF text in the bootstrap pass."],
            "literature_mode_allowed": True,
            "observed_mode_fields_needed": [],
            "target_platform_set": [entry["platform_label"] for entry in hardware_entries],
            "platform_support": [
                {"platform_label": entry["platform_label"], "support_quality": "native", "performance_value": None}
                for entry in hardware_entries
            ],
            "platform_coverage_score": None,
            "performance_consistency_score": None,
            "portability_index": None,
            "configuration_effort_notes": "Bootstrap packet captures reported platform mentions only; cross-platform setup effort requires deeper review.",
        },
        "performance": {
            "criterion_name": "performance",
            "evidence_status": "partial" if (performance_span_ids or baseline_span_ids) else "unavailable",
            "missing_data_flag": "not_missing" if (performance_span_ids or baseline_span_ids) else "not_reported_in_source",
            "evidence_span_ids": baseline_span_ids + performance_span_ids,
            "normalized_observations": [
                "Runtime, speedup, latency, or throughput claims were detected in the PDF text and retained as literature-only evidence."
            ]
            if performance_span_ids
            else ["No explicit runtime or speedup line was extracted in the bootstrap pass."],
            "literature_mode_allowed": True,
            "observed_mode_fields_needed": [],
            "baseline_ref": baseline_label if baseline_span_ids else None,
            "reported_runtimes": [{"scale_label": "reported_aggregate", "value": item["value"], "unit": item["unit"]} for item in runtime_points[:6]],
            "reported_speedup_values": [{"scale_label": "reported_aggregate", "value": item["value"]} for item in speedup_points[:6]],
            "reported_efficiency_values": [{"scale_label": "reported_aggregate", "value": item["value"]} for item in efficiency_points[:6]],
            "quality_target_or_accuracy_guardrail": "Use paper-reported accuracy or task quality statements only; bootstrap export does not infer hidden labels.",
        },
        "scalability": {
            "criterion_name": "scalability",
            "evidence_status": "partial" if scale_measurements else "unavailable",
            "missing_data_flag": "not_missing" if scale_measurements else "not_reported_in_source",
            "evidence_span_ids": list(scale_span_ids.values()),
            "normalized_observations": [
                f"Bootstrap extraction found {len(scale_measurements)} explicit scale-level mentions in the local PDF."
            ]
            if scale_measurements
            else ["No explicit multi-scale runtime table or scale-level line was extracted in the bootstrap pass."],
            "literature_mode_allowed": True,
            "observed_mode_fields_needed": [],
            "scale_levels_tested": [item["scale_label"] for item in scale_measurements],
            "strong_scaling_efficiency_by_scale": [],
            "efficiency_trend_slope": None,
            "scale_coverage_score": None,
            "scalability_index": None,
        },
        "complexity": {
            "criterion_name": "complexity",
            "evidence_status": "partial" if complexity_ids else "unavailable",
            "missing_data_flag": "not_missing" if complexity_ids else "not_reported_in_source",
            "evidence_span_ids": complexity_ids,
            "normalized_observations": [
                "Bootstrap complexity evidence is limited to implementation stack, parallelism style, and hardware deployment cues visible in the PDF text."
            ]
            if complexity_ids
            else ["No explicit implementation-complexity description was extracted in the bootstrap pass."],
            "literature_mode_allowed": True,
            "observed_mode_fields_needed": [],
            "algorithmic_complexity_points": None,
            "implementation_complexity_points": None,
            "operational_complexity_points": None,
            "code_intrusiveness_note": "Requires deeper manual extraction for reliable code-intrusiveness scoring.",
            "dependency_burden_note": ", ".join(software_stack[:4]) if software_stack else "No explicit software dependency list extracted.",
            "configuration_overhead_note": "Bootstrap packet does not infer configuration effort beyond explicit PDF mentions.",
            "debuggability_note": "Debuggability is not directly reported in the bootstrap extraction.",
        },
        "usefulness": {
            "criterion_name": "usefulness",
            "evidence_status": "partial" if usefulness_ids else "unavailable",
            "missing_data_flag": "not_missing" if usefulness_ids else "not_reported_in_source",
            "evidence_span_ids": usefulness_ids,
            "normalized_observations": [
                "Application framing, deployment motivation, benchmark context, or use-case cues were retained from the title, abstract, or dataset mentions."
            ]
            if usefulness_ids
            else ["No explicit use-case description was extracted in the bootstrap pass."],
            "literature_mode_allowed": True,
            "observed_mode_fields_needed": [],
            "applicability_breadth": {"value": yes_no_unclear(usefulness_yes), "evidence_span_ids": usefulness_ids[:1]},
            "generalizability": {"value": "unclear", "evidence_span_ids": usefulness_ids[:1]},
            "real_world_relevance": {"value": yes_no_unclear(usefulness_yes), "evidence_span_ids": usefulness_ids[:1]},
            "ease_of_adoption": {"value": "unclear", "evidence_span_ids": usefulness_ids[:1]},
            "community_impact": {"value": "unclear", "evidence_span_ids": usefulness_ids[:1]},
        },
        "sustainability": {
            "criterion_name": "sustainability",
            "evidence_status": "partial" if sustainability_span_ids else "unavailable",
            "missing_data_flag": "not_missing" if sustainability_span_ids else "not_reported_in_source",
            "evidence_span_ids": sustainability_span_ids,
            "normalized_observations": [
                "Explicit energy, power, or memory-bandwidth language was detected and retained without inferring missing sustainability metrics."
            ]
            if sustainability_span_ids
            else ["No explicit sustainability evidence was extracted, so the criterion remains unavailable by policy."],
            "literature_mode_allowed": True,
            "observed_mode_fields_needed": [
                "raw_extraction.scale_measurements[].system_power_watts",
                "raw_extraction.scale_measurements[].avg_memory_bandwidth_gbps",
            ],
            "official_application_profile": None,
            "compute_rue": None,
            "memory_rue": None,
            "ppse": [],
            "mbepr": [],
            "power_measurements": [{"scale_label": "reported_aggregate", "value": item["value"]} for item in power_points[:6]],
            "memory_bandwidth_measurements": [],
        },
    }

    track_metadata = track_a_meta.get(title) or track_b_meta.get(title) or {}
    if track_metadata.get("year") is not None:
        year = int(track_metadata["year"])
        year_source = str(track_metadata["year_source"])
        venue = track_metadata.get("venue")
        publication_type = track_metadata.get("publication_type")
    else:
        year, year_source = infer_year_from_text(pages)
        venue, publication_type = infer_venue_from_text(pages)

    doi_match = re.search(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+\b", "\n".join(pages[:2]), flags=re.IGNORECASE)
    doi = doi_match.group(0) if doi_match else None

    packet_path = PACKET_DIR / f"{paper_id}.json"
    card_path = CARD_DIR / f"{paper_id}.json"
    packet = {
        "packet_schema_version": "paper_packet_v1",
        "paper_id": paper_id,
        "packet_id": f"PACKET-{paper_id}",
        "corpus_role": "auxiliary_candidate",
        "corpus_split_policy": corpus_split_policy(row["split"]),
        "manifest_ref": {
            "manifest_path": relpath(MANIFEST_CSV),
            "manifest_row_id": paper_id,
        },
        "bibliography": {
            "title": title,
            "authors": [],
            "year": year,
            "venue": venue,
            "publication_type": publication_type,
            "doi": doi,
            "url": None,
            "reference_number_in_source": None,
        },
        "paper_profile": {
            "model_family": row["family_bucket"],
            "task_family": task_family,
            "application_domain": application_domain,
            "parallelism_type": parallelism_types,
            "parallelism_summary": parallelism_summary,
            "framework_stack": software_stack,
            "code_artifact_mentions": [],
            "open_source_status": "not_reported",
        },
        "raw_extraction": {
            "study_context": {
                "source_artifacts": [
                    {"source_kind": "paper_pdf", "path_or_citation": relpath(pdf_path), "evidence_mode": "literature"},
                    {"source_kind": "benchmark_report", "path_or_citation": relpath(MANIFEST_CSV), "evidence_mode": "literature"},
                ],
                "baseline_definition": {
                    "baseline_type": "paper_reported_baseline",
                    "baseline_label": baseline_label,
                    "baseline_runtime_seconds": None,
                    "baseline_hardware": None,
                    "evidence_span_ids": baseline_span_ids,
                    "missing_data_flag": "not_missing" if baseline_span_ids else "not_reported_in_source",
                },
                "comparison_systems": [],
                "datasets": datasets,
                "hardware_platform_mentions": hardware_mentions,
                "software_stack_mentions": software_stack,
                "deployment_scope": infer_deployment_scope(full_text),
                "mode_indicator": "literature",
            },
            "scale_measurements": scale_measurements,
            "criteria_evidence": criteria_evidence,
            "evidence_spans": [span.as_dict() for span in builder.spans],
        },
        "annotation_adjudication": {
            "annotation_status": "not_started",
            "human_annotations": [],
            "adjudication": {},
        },
        "quarantined_comparison_metadata": {
            "visibility": "hidden_from_annotators_and_models",
            "access_policy": "comparison_only_non_gold",
            "source_table": None,
            "historical_scores": {},
            "historical_rank": None,
            "missing_fields": ["not_applicable_auxiliary_corpus"],
        },
        "derived_views": {
            "evidence_card_ref": relpath(card_path),
            "last_card_exported_at": NOW,
            "export_rules_version": "evidence_card_v1",
        },
        "provenance": {
            "created_by": "project_release",
            "created_at": NOW,
            "updated_at": NOW,
            "source_of_truth_order": [
                "invited paper",
                "adjudicated human annotations",
                "deterministic metric code",
                "model outputs",
                "historical survey draft",
            ],
            "notes": provenance_notes(row, pdf_path, abstract is not None, len(builder.spans), year_source),
        },
    }
    card = build_card(packet)
    summary = {
        "paper_id": paper_id,
        "title": title,
        "split": row["split"],
        "family_bucket": row["family_bucket"],
        "source_group": row["source_group"],
        "page_count": len(pages),
        "evidence_span_count": len(packet["raw_extraction"]["evidence_spans"]),
        "datasets": len(packet["raw_extraction"]["study_context"]["datasets"]),
        "hardware_mentions": len(packet["raw_extraction"]["study_context"]["hardware_platform_mentions"]),
        "scale_measurements": len(packet["raw_extraction"]["scale_measurements"]),
        "status_counts": {
            "partial": sum(packet["raw_extraction"]["criteria_evidence"][criterion]["evidence_status"] == "partial" for criterion in CRITERIA),
            "unavailable": sum(packet["raw_extraction"]["criteria_evidence"][criterion]["evidence_status"] == "unavailable" for criterion in CRITERIA),
        },
        "packet_path": relpath(packet_path),
        "card_path": relpath(card_path),
    }
    return packet, card, summary


def write_index(summaries: list[dict[str, Any]]) -> None:
    total_spans = sum(item["evidence_span_count"] for item in summaries)
    total_partial = sum(item["status_counts"]["partial"] for item in summaries)
    total_unavailable = sum(item["status_counts"]["unavailable"] for item in summaries)
    split_totals = {
        "train": sum(item["split"] == "train" for item in summaries),
        "dev": sum(item["split"] == "dev" for item in summaries),
        "calibration": sum(item["split"] == "calibration" for item in summaries),
    }
    lines = [
        "# AUXILIARY_PACKET_BUILD_INDEX_v1",
        "",
        "**Version:** `v1`",
        f"**Date:** `{NOW}`",
        "**Prepared:** project release",
        "",
        "## Purpose",
        "Track the first-pass auxiliary packet and evidence-card build for the frozen 64-paper manifest.",
        "",
        "## Build Summary",
        "| Measure | Value |",
        "| --- | ---: |",
        f"| Auxiliary manifest rows processed | {len(summaries)} |",
        f"| Packet JSON files written | {len(summaries)} |",
        f"| Evidence-card JSON files written | {len(summaries)} |",
        f"| Total evidence spans | {total_spans} |",
        f"| Criterion states marked `partial` | {total_partial} |",
        f"| Criterion states marked `unavailable` | {total_unavailable} |",
        f"| Train packets | {split_totals['train']} |",
        f"| Dev packets | {split_totals['dev']} |",
        f"| Calibration packets | {split_totals['calibration']} |",
        "",
        "## Bootstrap Contract",
        "- Packets and cards are generated from the frozen auxiliary manifest only, not from the full 74-file auxiliary folder.",
        "- The ten excluded seed PDFs remain off-manifest and do not receive packet or evidence-card exports.",
        "- Historical focal scores and adjudication state remain hidden from every auxiliary evidence card.",
        "- Criterion evidence is literature-only and conservative; missing-data states stay explicit instead of inferred.",
        "",
        "## Per-Paper Export Index",
        "| Paper ID | Bucket | Split | Source | Pages | Spans | Partial | Unavailable | Packet | Card |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for item in summaries:
        lines.append(
            "| {paper_id} | {family_bucket} | {split} | {source_group} | {page_count} | {evidence_span_count} | {partial} | {unavailable} | `{packet_path}` | `{card_path}` |".format(
                paper_id=item["paper_id"],
                family_bucket=item["family_bucket"],
                split=item["split"],
                source_group=item["source_group"],
                page_count=item["page_count"],
                evidence_span_count=item["evidence_span_count"],
                partial=item["status_counts"]["partial"],
                unavailable=item["status_counts"]["unavailable"],
                packet_path=item["packet_path"],
                card_path=item["card_path"],
            )
        )
    lines.extend(
        [
            "",
            "## Residual Risks",
            "- Some PDFs expose limited machine-readable text, so several packets rely heavily on title and abstract evidence.",
            "- Bibliographic venue and year are partially inferred from Track A/B metadata or first-page text when the manifest did not carry that field directly.",
            "- The exports are stable and auditable now, but they remain a bootstrap literature pass rather than a fully adjudicated evidence extraction.",
        ]
    )
    INDEX_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    PACKET_DIR.mkdir(parents=True, exist_ok=True)
    CARD_DIR.mkdir(parents=True, exist_ok=True)

    track_a_meta = parse_track_a_metadata()
    track_b_meta = parse_track_b_metadata()
    summaries: list[dict[str, Any]] = []

    for row in load_manifest():
        packet, card, summary = build_packet(row, track_a_meta, track_b_meta)
        write_json(PACKET_DIR / f"{row['aux_id']}.json", packet)
        write_json(CARD_DIR / f"{row['aux_id']}.json", card)
        summaries.append(summary)

    write_index(summaries)
    print(f"Wrote {len(summaries)} auxiliary packets and {len(summaries)} evidence cards.")


if __name__ == "__main__":
    main()
