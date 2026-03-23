from __future__ import annotations

import csv
import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PyPDF2 import PdfReader


ROOT = Path(__file__).resolve().parents[1]
FOCAL_DIR = ROOT / "data" / "papers" / "focal"
MANIFEST_CSV = ROOT / "corpus" / "focal" / "focal_manifest.csv"
PACKET_DIR = ROOT / "artifacts" / "focal" / "paper_packets"
CARD_DIR = ROOT / "artifacts" / "focal" / "evidence_cards"
INDEX_PATH = ROOT / "artifacts" / "focal" / "focal_packet_build_index.md"
NOW = datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")

CRITERIA = [
    "novelty",
    "portability",
    "performance",
    "scalability",
    "complexity",
    "usefulness",
    "sustainability",
]

DATASET_PATTERNS = [
    ("ImageNet", r"\bimagenet\b"),
    ("CIFAR-10", r"\bcifar[- ]?10\b"),
    ("CIFAR-100", r"\bcifar[- ]?100\b"),
    ("MNIST", r"\bmnist\b"),
    ("Penn Treebank", r"\bpenn treebank\b|\bptb\b"),
    ("WikiText-103", r"\bwikitext[- ]?103\b"),
    ("WikiText-2", r"\bwikitext[- ]?2\b"),
    ("WMT", r"\bwmt(?:[- ]?\d+)?\b"),
    ("LibriSpeech", r"\blibrispeech\b"),
    ("Switchboard", r"\bswitchboard\b"),
    ("TIMIT", r"\btimit\b"),
    ("SQuAD", r"\bsquad\b"),
    ("MS COCO", r"\b(?:ms )?coco\b"),
    ("DeepBench", r"\bdeepbench\b"),
]

SOFTWARE_PATTERNS = [
    ("PyTorch", r"\bpytorch\b"),
    ("TensorFlow", r"\btensorflow\b"),
    ("Keras", r"\bkeras\b"),
    ("MXNet", r"\bmxnet\b"),
    ("Caffe", r"\bcaffe\b"),
    ("CUDA", r"\bcuda\b"),
    ("cuDNN", r"\bcudnn\b"),
    ("NCCL", r"\bnccl\b"),
    ("MPI", r"\bmpi\b"),
    ("OpenMP", r"\bopenmp\b"),
    ("OpenCL", r"\bopencl\b"),
    ("Horovod", r"\bhorovod\b"),
    ("TensorRT", r"\btensorrt\b"),
    ("Megatron-LM", r"\bmegatron(?:-lm)?\b"),
]

HARDWARE_RULES = [
    ("NVIDIA Tesla V100", r"\btesla v100\b|\bv100\b", "GPU"),
    ("NVIDIA A100", r"\ba100\b", "GPU"),
    ("GPU platform", r"\bgpu(?:s)?\b", "GPU"),
    ("TPU platform", r"\btpu(?:s)?\b", "TPU"),
    ("FPGA platform", r"\bfpga\b|\bstratix\b", "FPGA"),
    ("Intel Xeon Phi", r"\bxeon phi\b", "CPU"),
    ("Intel Xeon", r"\bxeon\b", "CPU"),
    ("ARM platform", r"\barm\b", "CPU"),
    ("many-core processor", r"\bmany-core\b", "CPU"),
    ("multi-core processor", r"\bmulti-core\b", "CPU"),
    ("CPU platform", r"\bcpu(?:s)?\b|\bprocessor(?:s)?\b", "CPU"),
    ("cluster", r"\bcluster(?:s)?\b|\bsupercomputer(?:s)?\b", None),
]

TASK_RULES = [
    ("image_classification", r"\bimage(?:net)? classif"),
    ("semantic_segmentation", r"\bsegmentation\b"),
    ("super_resolution", r"\bsuper[- ]resolution\b"),
    ("speech_recognition", r"\bspeech recognition\b"),
    ("language_modeling", r"\blanguage model(?:ing)?\b"),
    ("machine_translation", r"\btranslation\b"),
    ("time_series_prediction", r"\btime series\b|\bforecast"),
    ("handwriting_recognition", r"\bhandwriting recognition\b"),
    ("inference_serving", r"\binference\b|\bserving\b"),
    ("benchmarking", r"\bbenchmark\b"),
]

APPLICATION_RULES = [
    ("vision", r"\bimage\b|\bvision\b|\bvideo\b|\bcnn\b|\bsuper-resolution\b"),
    ("nlp", r"\blanguage\b|\btranslation\b|\btransformer\b|\bllm\b"),
    ("speech", r"\bspeech\b"),
    ("time_series", r"\btime series\b|\btemporal\b"),
    ("systems", r"\bcluster\b|\bdatacenter\b|\bsupercomputer\b"),
]


@dataclass
class EvidenceSpan:
    evidence_id: str
    criterion_tags: list[str]
    source_kind: str
    source_locator: dict[str, Any]
    evidence_mode: str
    claim_type: str
    normalized_excerpt: str
    verbatim_excerpt: str | None
    extractor_note: str | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "criterion_tags": self.criterion_tags,
            "source_kind": self.source_kind,
            "source_locator": self.source_locator,
            "evidence_mode": self.evidence_mode,
            "claim_type": self.claim_type,
            "normalized_excerpt": self.normalized_excerpt,
            "verbatim_excerpt": self.verbatim_excerpt,
            "extractor_note": self.extractor_note,
        }


def normalize_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("ﬀ", "ff")
    text = text.replace("’", "'").replace("“", '"').replace("”", '"')
    text = text.replace("–", "-").replace("—", "-").replace("×", "x")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_line(text: str) -> str:
    return re.sub(r"\s+", " ", normalize_text(text)).strip()


def relpath(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def load_manifest() -> list[dict[str, str]]:
    with MANIFEST_CSV.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def find_pdf(paper_id: str) -> Path:
    matches = sorted(FOCAL_DIR.glob(f"{paper_id}__*.pdf"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one PDF for {paper_id}, found {len(matches)}")
    return matches[0]


def extract_pages(pdf_path: Path) -> list[str]:
    reader = PdfReader(str(pdf_path))
    return [normalize_text(page.extract_text() or "") for page in reader.pages]


def collect_lines(pages: list[str]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for page_index, page_text in enumerate(pages, start=1):
        for raw_line in page_text.splitlines():
            line = normalize_line(raw_line)
            if len(line) >= 5:
                items.append({"page": page_index, "text": line})
    return items


def extract_abstract(pages: list[str]) -> tuple[str | None, int | None]:
    combined = "\n".join(pages[:2])
    match = re.search(
        r"\babstract\b[:\s-]*(.+?)(?:\bkeywords\b|\bindex terms\b|\b1 introduction\b|\bi\. introduction\b|\b1\. introduction\b|\bintroduction\b)",
        combined,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not match:
        return None, None
    abstract = normalize_line(match.group(1))
    if len(abstract) < 40:
        return None, None
    return abstract[:1600].rstrip(), 1


def first_line_match(lines: list[dict[str, Any]], patterns: list[str]) -> dict[str, Any] | None:
    compiled = [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
    for item in lines:
        if any(pattern.search(item["text"]) for pattern in compiled):
            return item
    return None


def collect_matches(lines: list[dict[str, Any]], patterns: list[str], limit: int = 5) -> list[dict[str, Any]]:
    compiled = [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in lines:
        text = item["text"]
        if any(pattern.search(text) for pattern in compiled):
            lowered = text.lower()
            if lowered not in seen:
                seen.add(lowered)
                results.append(item)
                if len(results) >= limit:
                    break
    return results


def dedupe_strings(items: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            output.append(item)
    return output


def infer_parallelism(title: str, abstract: str | None, full_text: str) -> tuple[list[str], str]:
    text = " ".join(part for part in [title, abstract or "", full_text[:3000]] if part).lower()
    types: list[str] = []
    if "data parallel" in text or "multi-gpu" in text or "serverless" in text:
        types.append("data_parallel")
    if "model parallel" in text or "partition" in text:
        types.append("model_parallel")
    if "pipeline parallel" in text or "pipedream" in text or "gpipe" in text:
        types.append("pipeline_parallel")
    if "hybrid parallel" in text or "hybrid-parallel" in text:
        types.append("hybrid")
    if "serverless" in text:
        types.append("serverless")
    if "wavefront" in text or "parallel scan" in text or "parallelizable recurrence" in text:
        types.append("algorithm_level_parallelism")
    if not types:
        types.append("unspecified_parallelism")

    if abstract:
        summary = abstract.split(". ")[0].strip()
    else:
        summary = f"Bootstrap packet generated from title and PDF text for {title}."
    return dedupe_strings(types), summary[:600]


def infer_labels(text: str, rules: list[tuple[str, str]], fallback: list[str]) -> list[str]:
    lowered = text.lower()
    labels = [label for label, pattern in rules if re.search(pattern, lowered)]
    return dedupe_strings(labels) or fallback


def extract_datasets(lines: list[dict[str, Any]], abstract: str | None) -> list[dict[str, Any]]:
    text = "\n".join(item["text"] for item in lines[:300])
    if abstract:
        text = f"{abstract}\n{text}"
    datasets = [label for label, pattern in DATASET_PATTERNS if re.search(pattern, text, flags=re.IGNORECASE)]
    return [{"dataset_name": name} for name in dedupe_strings(datasets)[:6]]


def extract_software(full_text: str) -> list[str]:
    items = [label for label, pattern in SOFTWARE_PATTERNS if re.search(pattern, full_text, flags=re.IGNORECASE)]
    return dedupe_strings(items)


def parse_count(text: str) -> int | None:
    match = re.search(r"\b(\d{1,4})\b", text)
    return int(match.group(1)) if match else None


def extract_hardware(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in lines:
        lowered = item["text"].lower()
        for label, pattern, accelerator_type in HARDWARE_RULES:
            if re.search(pattern, lowered):
                if label in seen:
                    break
                seen.add(label)
                count = parse_count(item["text"]) if accelerator_type in {"GPU", "TPU", "FPGA"} else None
                node_count = parse_count(item["text"]) if "node" in lowered else None
                results.append(
                    {
                        "platform_label": label,
                        "accelerator_type": accelerator_type,
                        "accelerator_count": count,
                        "node_count": node_count,
                        "interconnect": None,
                        "support_quality": None,
                        "source_line": item["text"],
                        "page": item["page"],
                    }
                )
                break
        if len(results) >= 6:
            break
    return results


def extract_scale_mentions(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    pattern = re.compile(
        r"\b(\d{1,4})\s*[- ]?(gpu|gpus|node|nodes|worker|workers|device|devices|core|cores|processor|processors)\b",
        re.IGNORECASE,
    )
    for item in lines:
        text = item["text"]
        if not re.search(r"speedup|runtime|throughput|latency|scal|parallel|cluster|training|inference", text, flags=re.IGNORECASE):
            continue
        for count, unit in pattern.findall(text):
            label = f"{count}_{unit.lower().rstrip('s')}"
            if label not in seen:
                seen.add(label)
                results.append(
                    {
                        "scale_label": label,
                        "count": int(count),
                        "unit": unit.lower(),
                        "page": item["page"],
                        "source_line": text,
                    }
                )
        if len(results) >= 8:
            break
    return results


def extract_metric_points(lines: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
    points: list[dict[str, Any]] = []
    seen: set[tuple[str, float]] = set()
    for item in lines:
        text = item["text"]
        page = item["page"]
        if mode == "speedup":
            matches = re.findall(r"(\d+(?:\.\d+)?)\s*[xX]\b", text)
        elif mode == "runtime":
            matches = re.findall(r"(\d+(?:\.\d+)?)\s*(ms|millisecond(?:s)?|s|sec(?:ond)?(?:s)?)\b", text, flags=re.IGNORECASE)
        elif mode == "efficiency":
            matches = re.findall(r"(\d+(?:\.\d+)?)\s*%", text)
        elif mode == "power":
            matches = re.findall(r"(\d+(?:\.\d+)?)\s*(?:w|watt(?:s)?)\b", text, flags=re.IGNORECASE)
        else:
            matches = []
        if not matches:
            continue

        if mode == "runtime":
            for value, unit in matches:
                numeric = float(value)
                key = (mode, numeric)
                if key not in seen:
                    seen.add(key)
                    points.append({"value": numeric, "unit": unit.lower(), "page": page, "source_line": text})
        else:
            for raw in matches:
                numeric = float(raw if isinstance(raw, str) else raw[0])
                key = (mode, numeric)
                if key not in seen:
                    seen.add(key)
                    points.append({"value": numeric, "page": page, "source_line": text})
        if len(points) >= 8:
            break
    return points


def yes_no_unclear(value: bool | None) -> str:
    if value is True:
        return "yes"
    if value is False:
        return "no"
    return "unclear"


def infer_deployment_scope(full_text: str) -> list[str]:
    lowered = full_text.lower()
    scopes: list[str] = []
    if "edge" in lowered or "iot" in lowered or "mobile device" in lowered or "end-user device" in lowered:
        scopes.append("edge")
    if "cluster" in lowered or "gpu cluster" in lowered:
        scopes.append("cluster")
    if "cloud" in lowered:
        scopes.append("cloud")
    if "supercomputer" in lowered:
        scopes.append("supercomputer")
    if "datacenter" in lowered:
        scopes.append("datacenter")
    return dedupe_strings(scopes) or ["unspecified"]


def build_provenance_notes(paper_id: str, pdf_path: Path, has_abstract: bool, evidence_count: int) -> list[str]:
    notes = [
        "Bootstrap focal packet generated from the locked focal manifest and the local PDF text using heuristic extraction.",
        "Criterion evidence is literature-only and intentionally conservative; missing-data flags remain explicit instead of inferred.",
        f"Local source PDF: {relpath(pdf_path)}",
        f"Bootstrap extraction captured {evidence_count} evidence spans.",
    ]
    if not has_abstract:
        notes.append("Abstract extraction failed or was incomplete; packet relies more heavily on title and sparse in-text signals.")
    if paper_id == "FOCAL-012":
        notes.append("Exact-title matching uses the corrected 'Bucketing' spelling from the focal manifest.")
    return notes


class PacketBuilder:
    def __init__(self, paper_id: str) -> None:
        self.paper_id = paper_id
        self.counter = 0
        self.spans: list[EvidenceSpan] = []

    def add_span(
        self,
        criterion_tags: list[str],
        page: int | None,
        claim_type: str,
        excerpt: str,
        source_kind: str = "paper_pdf",
        locator_extra: dict[str, Any] | None = None,
        extractor_note: str | None = None,
    ) -> str:
        self.counter += 1
        locator: dict[str, Any] = {"page": page} if page else {"page": None}
        if locator_extra:
            locator.update(locator_extra)
        evidence_id = f"EVID-{self.paper_id}-{self.counter:03d}"
        self.spans.append(
            EvidenceSpan(
                evidence_id=evidence_id,
                criterion_tags=criterion_tags,
                source_kind=source_kind,
                source_locator=locator,
                evidence_mode="literature",
                claim_type=claim_type,
                normalized_excerpt=excerpt[:500],
                verbatim_excerpt=None,
                extractor_note=extractor_note,
            )
        )
        return evidence_id


def build_packet(row: dict[str, str]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    paper_id = row["focal_id"]
    pdf_path = find_pdf(paper_id)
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

    parallelism_types, parallelism_summary = infer_parallelism(title, abstract, full_text)
    label_text = " ".join(filter(None, [title, abstract or ""]))
    task_family = infer_labels(label_text, TASK_RULES, ["parallel_training_or_inference"])
    application_domain = infer_labels(label_text, APPLICATION_RULES, [row["family_bucket"]])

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
        if any(keyword in novelty_text for keyword in ["application", "deploy", "service", "real-time", "efficiently", "scalable"])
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
    missing_fields = [item.strip() for item in (row.get("missing_historical_fields") or "").split(",") if item.strip()]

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
            "quality_target_or_accuracy_guardrail": "Use paper-reported accuracy or task quality statements only; no historical labels leaked into the evidence card.",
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
                "Application framing, deployment motivation, or benchmark use cases were retained from the title, abstract, or dataset mentions."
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
                "Explicit energy, power, or efficiency language was detected and retained without inferring missing sustainability metrics."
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

    packet_path = PACKET_DIR / f"PACKET-{paper_id}.json"
    card_path = CARD_DIR / f"CARD-{paper_id}.json"
    packet = {
        "packet_schema_version": "paper_packet_v1",
        "paper_id": paper_id,
        "packet_id": f"PACKET-{paper_id}",
        "corpus_role": "focal_holdout",
        "corpus_split_policy": {
            "exclude_from_model_training": True,
            "exclude_from_model_dev": True,
            "exclude_from_calibration": True,
            "exclude_from_judge_training": True,
            "annotation_visibility_of_historical_scores": "hidden",
        },
        "manifest_ref": {
            "manifest_path": relpath(MANIFEST_CSV),
            "manifest_row_id": paper_id,
        },
        "bibliography": {
            "title": title,
            "authors": [],
            "year": int(row["year"]),
            "venue": None,
            "publication_type": None,
            "doi": None,
            "url": None,
            "reference_number_in_source": int(row["reference_number"]) if row["reference_number"] else None,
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
                "source_artifacts": [{"source_kind": "paper_pdf", "path_or_citation": relpath(pdf_path), "evidence_mode": "literature"}],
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
            "source_table": row["source_table"],
            "historical_scores": {
                "complexity": row["historical_complexity"] or None,
                "novelty": row["historical_novelty"] or None,
                "performance": row["historical_performance"] or None,
                "scalability": row["historical_scalability"] or None,
                "usefulness": row["historical_usefulness"] or None,
                "portability": row["historical_portability"] or None,
            },
            "historical_rank": row["historical_rank"] or None,
            "missing_fields": missing_fields,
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
            "notes": build_provenance_notes(paper_id, pdf_path, abstract is not None, len(builder.spans)),
        },
    }
    card = build_card(packet)
    return packet, card, build_summary(packet, pdf_path, len(pages))


def build_card(packet: dict[str, Any]) -> dict[str, Any]:
    study_context = packet["raw_extraction"]["study_context"]
    criteria = packet["raw_extraction"]["criteria_evidence"]
    scale_measurements = packet["raw_extraction"]["scale_measurements"]
    evidence_spans = [
        {
            "evidence_id": span["evidence_id"],
            "criterion_tags": span["criterion_tags"],
            "source_kind": span["source_kind"],
            "source_locator": span["source_locator"],
            "evidence_mode": span["evidence_mode"],
            "claim_type": span["claim_type"],
            "normalized_excerpt": span["normalized_excerpt"],
        }
        for span in packet["raw_extraction"]["evidence_spans"]
    ]
    criteria_cards = {
        "novelty": {
            "criterion_name": "novelty",
            "evidence_status": criteria["novelty"]["evidence_status"],
            "missing_data_flag": criteria["novelty"]["missing_data_flag"],
            "evidence_span_ids": criteria["novelty"]["evidence_span_ids"],
            "evidence_summary_points": criteria["novelty"]["normalized_observations"],
            "structured_slots": {
                "algorithmic_novelty": criteria["novelty"]["algorithmic_novelty_claim"],
                "conceptual_innovation": criteria["novelty"]["conceptual_innovation_claim"],
                "design_originality": criteria["novelty"]["design_originality_claim"],
                "field_impact": criteria["novelty"]["field_impact_claim"],
                "unmet_need_or_new_capability": criteria["novelty"]["unmet_need_claim"],
            },
        },
        "portability": {
            "criterion_name": "portability",
            "evidence_status": criteria["portability"]["evidence_status"],
            "missing_data_flag": criteria["portability"]["missing_data_flag"],
            "evidence_span_ids": criteria["portability"]["evidence_span_ids"],
            "evidence_summary_points": criteria["portability"]["normalized_observations"],
            "structured_slots": {
                "platform_support_overview": criteria["portability"]["platform_support"],
                "platform_coverage_score": criteria["portability"]["platform_coverage_score"],
                "performance_consistency_score": criteria["portability"]["performance_consistency_score"],
                "portability_index": criteria["portability"]["portability_index"],
                "configuration_effort_summary": criteria["portability"]["configuration_effort_notes"],
            },
        },
        "performance": {
            "criterion_name": "performance",
            "evidence_status": criteria["performance"]["evidence_status"],
            "missing_data_flag": criteria["performance"]["missing_data_flag"],
            "evidence_span_ids": criteria["performance"]["evidence_span_ids"],
            "evidence_summary_points": criteria["performance"]["normalized_observations"],
            "structured_slots": {
                "baseline_label": criteria["performance"]["baseline_ref"],
                "reported_runtime_points": criteria["performance"]["reported_runtimes"],
                "reported_speedup_points": criteria["performance"]["reported_speedup_values"],
                "reported_efficiency_points": criteria["performance"]["reported_efficiency_values"],
                "quality_guardrail_summary": criteria["performance"]["quality_target_or_accuracy_guardrail"],
            },
        },
        "scalability": {
            "criterion_name": "scalability",
            "evidence_status": criteria["scalability"]["evidence_status"],
            "missing_data_flag": criteria["scalability"]["missing_data_flag"],
            "evidence_span_ids": criteria["scalability"]["evidence_span_ids"],
            "evidence_summary_points": criteria["scalability"]["normalized_observations"],
            "structured_slots": {
                "scale_levels_tested": criteria["scalability"]["scale_levels_tested"],
                "reported_efficiency_by_scale": criteria["scalability"]["strong_scaling_efficiency_by_scale"],
                "efficiency_trend_summary": None,
                "scale_coverage_score": criteria["scalability"]["scale_coverage_score"],
                "scalability_index": criteria["scalability"]["scalability_index"],
            },
        },
        "complexity": {
            "criterion_name": "complexity",
            "evidence_status": criteria["complexity"]["evidence_status"],
            "missing_data_flag": criteria["complexity"]["missing_data_flag"],
            "evidence_span_ids": criteria["complexity"]["evidence_span_ids"],
            "evidence_summary_points": criteria["complexity"]["normalized_observations"],
            "structured_slots": {
                "algorithmic_complexity_signal": criteria["complexity"]["algorithmic_complexity_points"],
                "code_intrusiveness_signal": criteria["complexity"]["code_intrusiveness_note"],
                "dependency_burden_signal": criteria["complexity"]["dependency_burden_note"],
                "configuration_overhead_signal": criteria["complexity"]["configuration_overhead_note"],
                "debuggability_signal": criteria["complexity"]["debuggability_note"],
            },
        },
        "usefulness": {
            "criterion_name": "usefulness",
            "evidence_status": criteria["usefulness"]["evidence_status"],
            "missing_data_flag": criteria["usefulness"]["missing_data_flag"],
            "evidence_span_ids": criteria["usefulness"]["evidence_span_ids"],
            "evidence_summary_points": criteria["usefulness"]["normalized_observations"],
            "structured_slots": {
                "applicability_breadth": criteria["usefulness"]["applicability_breadth"],
                "generalizability": criteria["usefulness"]["generalizability"],
                "real_world_relevance": criteria["usefulness"]["real_world_relevance"],
                "ease_of_adoption": criteria["usefulness"]["ease_of_adoption"],
                "community_impact": criteria["usefulness"]["community_impact"],
            },
        },
        "sustainability": {
            "criterion_name": "sustainability",
            "evidence_status": criteria["sustainability"]["evidence_status"],
            "missing_data_flag": criteria["sustainability"]["missing_data_flag"],
            "evidence_span_ids": criteria["sustainability"]["evidence_span_ids"],
            "evidence_summary_points": criteria["sustainability"]["normalized_observations"],
            "structured_slots": {
                "official_application_profile_summary": criteria["sustainability"]["official_application_profile"],
                "compute_rue": criteria["sustainability"]["compute_rue"],
                "memory_rue": criteria["sustainability"]["memory_rue"],
                "ppse": criteria["sustainability"]["ppse"],
                "mbepr": criteria["sustainability"]["mbepr"],
                "power_summary_points": criteria["sustainability"]["power_measurements"],
                "memory_bandwidth_summary_points": criteria["sustainability"]["memory_bandwidth_measurements"],
            },
        },
    }
    return {
        "evidence_card_version": "evidence_card_v1",
        "card_id": f"CARD-{packet['paper_id']}",
        "paper_id": packet["paper_id"],
        "packet_ref": packet["packet_id"],
        "corpus_role": packet["corpus_role"],
        "blinding_flags": {
            "historical_scores_visible": False,
            "human_labels_visible": False,
            "model_outputs_visible": False,
        },
        "bibliographic_stub": {
            "title": packet["bibliography"]["title"],
            "year": packet["bibliography"]["year"],
            "venue": packet["bibliography"]["venue"],
            "reference_number_in_source": packet["bibliography"]["reference_number_in_source"],
        },
        "study_stub": {
            "model_family": packet["paper_profile"]["model_family"],
            "task_family": packet["paper_profile"]["task_family"],
            "parallelism_type": packet["paper_profile"]["parallelism_type"],
            "parallelism_summary": packet["paper_profile"]["parallelism_summary"],
            "datasets": [item["dataset_name"] for item in study_context["datasets"]],
            "hardware_platform_mentions": [item["platform_label"] for item in study_context["hardware_platform_mentions"]],
            "baseline_definition_summary": study_context["baseline_definition"]["baseline_label"],
            "scale_levels_tested": [item["scale_label"] for item in scale_measurements],
        },
        "criteria_cards": criteria_cards,
        "evidence_spans": evidence_spans,
        "consumer_rules": {
            "annotation_use_allowed": True,
            "model_grader_use_allowed": True,
            "historical_scores_hidden": True,
            "writeback_target": "annotation_adjudication",
            "note": "Read-only evidence view. Do not add labels or historical scores here.",
        },
    }


def build_summary(packet: dict[str, Any], pdf_path: Path, page_count: int) -> dict[str, Any]:
    criteria = packet["raw_extraction"]["criteria_evidence"]
    status_counts = {status: 0 for status in ["observed", "partial", "unavailable"]}
    for criterion in CRITERIA:
        status_counts[criteria[criterion]["evidence_status"]] += 1
    return {
        "paper_id": packet["paper_id"],
        "title": packet["bibliography"]["title"],
        "family_bucket": packet["paper_profile"]["model_family"],
        "pdf_path": relpath(pdf_path),
        "page_count": page_count,
        "evidence_span_count": len(packet["raw_extraction"]["evidence_spans"]),
        "datasets": len(packet["raw_extraction"]["study_context"]["datasets"]),
        "hardware_mentions": len(packet["raw_extraction"]["study_context"]["hardware_platform_mentions"]),
        "scale_measurements": len(packet["raw_extraction"]["scale_measurements"]),
        "status_counts": status_counts,
        "packet_path": relpath(PACKET_DIR / f"PACKET-{packet['paper_id']}.json"),
        "card_path": relpath(CARD_DIR / f"CARD-{packet['paper_id']}.json"),
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def write_index(summaries: list[dict[str, Any]]) -> None:
    total_spans = sum(item["evidence_span_count"] for item in summaries)
    total_partial = sum(item["status_counts"]["partial"] for item in summaries)
    total_unavailable = sum(item["status_counts"]["unavailable"] for item in summaries)
    lines = [
        "# FOCAL_PACKET_BUILD_INDEX_v1",
        "",
        "**Version:** `v1`",
        f"**Date:** `{NOW}`",
        "**Prepared:** project release",
        "",
        "## Purpose",
        "Track the first-pass focal packet and evidence-card build for the 28-paper focal holdout.",
        "",
        "## Build Summary",
        "| Measure | Value |",
        "| --- | ---: |",
        f"| Focal papers processed | {len(summaries)} |",
        f"| Packet JSON files written | {len(summaries)} |",
        f"| Evidence-card JSON files written | {len(summaries)} |",
        f"| Total evidence spans | {total_spans} |",
        f"| Criterion states marked `partial` | {total_partial} |",
        f"| Criterion states marked `unavailable` | {total_unavailable} |",
        "",
        "## Bootstrap Contract",
        "- Packets and cards are generated from the locked focal manifest plus the local PDF corpus.",
        "- Historical focal scores remain quarantined in packet metadata only and are excluded from every evidence card.",
        "- Criterion evidence is literature-only and conservative; the build does not infer sustainability without explicit source text.",
        "- Any sparse or missing extraction remains explicit through missing-data flags instead of being silently filled.",
        "",
        "## Per-Paper Export Index",
        "| Paper ID | Family | Pages | Spans | Partial | Unavailable | Datasets | Hardware | Scale Entries | Packet | Card |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for item in summaries:
        lines.append(
            "| {paper_id} | {family_bucket} | {page_count} | {evidence_span_count} | {partial} | {unavailable} | {datasets} | {hardware_mentions} | {scale_measurements} | `{packet_path}` | `{card_path}` |".format(
                paper_id=item["paper_id"],
                family_bucket=item["family_bucket"],
                page_count=item["page_count"],
                evidence_span_count=item["evidence_span_count"],
                partial=item["status_counts"]["partial"],
                unavailable=item["status_counts"]["unavailable"],
                datasets=item["datasets"],
                hardware_mentions=item["hardware_mentions"],
                scale_measurements=item["scale_measurements"],
                packet_path=item["packet_path"],
                card_path=item["card_path"],
            )
        )
    lines.extend(
        [
            "",
            "## Residual Risks",
            "- Some PDFs expose limited machine-readable text, so a few packets rely heavily on title and abstract evidence.",
            "- Scale, runtime, and baseline details are intentionally conservative in this bootstrap pass and may be enriched later by deterministic or human review.",
            "- The exported packets are stable and auditable now, but they do not claim full criterion completeness for every focal paper.",
        ]
    )
    INDEX_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    PACKET_DIR.mkdir(parents=True, exist_ok=True)
    CARD_DIR.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    for row in load_manifest():
        packet, card, summary = build_packet(row)
        write_json(PACKET_DIR / f"PACKET-{row['focal_id']}.json", packet)
        write_json(CARD_DIR / f"CARD-{row['focal_id']}.json", card)
        summaries.append(summary)
    write_index(summaries)
    print(f"Wrote {len(summaries)} focal packets and {len(summaries)} evidence cards.")


if __name__ == "__main__":
    main()
