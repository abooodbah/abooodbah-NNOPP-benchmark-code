# -*- coding: utf-8 -*-
"""E-V-C v2 core: typed record schemas, extraction prompt, deterministic verifier.

The extractor (an LLM) reads a blinded evidence card and emits typed records
for the four reporting primitives. The verifier is code: it checks schema
shape, evidence-ID existence, numeric quote-grounding against the cited
spans' normalized excerpts, and arithmetic consistency. Nothing an LLM says
becomes benchmark evidence unless the verifier passes it, and rejected
records are preserved with their rejection reasons.
"""

import json
import math
import re

RECORD_TYPES = ("perf_comparator", "scal_series", "port_support", "sust_telemetry")

JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "records": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "record_type": {"enum": list(RECORD_TYPES)},
                    "criterion": {"enum": ["performance", "scalability", "portability", "sustainability"]},
                    "baseline_label": {"type": ["string", "null"]},
                    "treatment_label": {"type": ["string", "null"]},
                    "metric": {"type": ["string", "null"]},
                    "baseline_value": {"type": ["number", "null"]},
                    "treatment_value": {"type": ["number", "null"]},
                    "speedup": {"type": ["number", "null"]},
                    "scale_label": {"type": ["string", "null"]},
                    "hardware_label": {"type": ["string", "null"]},
                    "quality_guardrail": {"type": ["string", "null"]},
                    "series": {"type": ["array", "null"],
                               "items": {"type": "object",
                                         "properties": {"scale": {"type": "number"},
                                                        "value": {"type": "number"},
                                                        "metric": {"type": "string"}},
                                         "required": ["scale", "value", "metric"]}},
                    "platforms": {"type": ["array", "null"],
                                  "items": {"type": "object",
                                            "properties": {"platform_label": {"type": "string"},
                                                           "support_quality": {"enum": ["native", "partial", "none"]}},
                                            "required": ["platform_label", "support_quality"]}},
                    "power_w": {"type": ["number", "null"]},
                    "bandwidth_value": {"type": ["number", "null"]},
                    "bandwidth_unit": {"type": ["string", "null"]},
                    "paired_condition": {"type": ["string", "null"]},
                    "evidence_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["record_type", "criterion", "evidence_ids"],
            },
        }
    },
    "required": ["records"],
}

SYSTEM_PROMPT = """You extract typed benchmark evidence records from a blinded evidence card describing one published paper about parallel or distributed machine learning.

Emit ONLY facts the card's evidence spans support. Every record must cite the evidence_ids of the spans that contain its numbers or claims. Never invent numbers, never average, never convert units, never fill gaps from background knowledge. If a primitive is not supported by the spans, emit no record for it.

Record types:
- perf_comparator (criterion "performance"): one baseline-vs-treatment comparison. Fields: baseline_label (a stable name of the comparison baseline, e.g. "single V100 GPU, PyTorch eager", never a sentence fragment), treatment_label, metric ("runtime_s", "throughput", or "speedup"), baseline_value / treatment_value (absolute numbers if the spans give them, else null), speedup (if the spans state it), scale_label (e.g. "8 GPUs"), hardware_label, quality_guardrail (accuracy/quality condition stated for the comparison, else null).
- scal_series (criterion "scalability"): a per-scale series with at least two points, series = [{scale, value, metric}] where scale is the numeric device count.
- port_support (criterion "portability"): platforms = [{platform_label, support_quality}] where support_quality is "native" (works with standard stack), "partial" (needs custom builds/changes), or "none" (stated unsupported).
- sust_telemetry (criterion "sustainability"): power_w plus bandwidth_value/bandwidth_unit measured under the same stated run condition (paired_condition names it). Only emit when BOTH power and a bandwidth/memory-traffic value exist for the same condition.

Output JSON only, matching the provided schema: {"records": [...]}."""


def build_user_prompt(card):
    spans = card.get("evidence_spans", [])
    lines = [
        "Paper: " + json.dumps(card.get("bibliographic_stub", {}), ensure_ascii=False),
        "Study context: " + json.dumps(card.get("study_stub", {}), ensure_ascii=False),
        "",
        "Evidence spans (cite by evidence_id):",
    ]
    for s in spans:
        lines.append(json.dumps({
            "evidence_id": s.get("evidence_id"),
            "criterion_tags": s.get("criterion_tags"),
            "claim_type": s.get("claim_type"),
            "excerpt": s.get("normalized_excerpt", ""),
        }, ensure_ascii=False))
    lines.append("")
    lines.append("Extract the supported typed records now.")
    return "\n".join(lines)


_NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")


def _numbers_in(text):
    out = set()
    for m in _NUM_RE.finditer(text or ""):
        tok = m.group(0).replace(",", "")
        try:
            v = float(tok)
        except ValueError:
            continue
        out.add(round(v, 6))
        # percentages sometimes cited as fraction and vice versa
        out.add(round(v / 100.0, 6))
        out.add(round(v * 100.0, 6))
    return out


def _grounded(value, span_texts):
    if value is None:
        return True
    pool = set()
    for t in span_texts:
        pool |= _numbers_in(t)
    v = round(float(value), 6)
    if v in pool:
        return True
    return any(p != 0 and abs(v - p) / max(abs(p), 1e-9) < 1e-3 for p in pool)


def verify_records(card, records):
    """Return (accepted, rejected) with per-record verdicts."""
    span_by_id = {s.get("evidence_id"): s for s in card.get("evidence_spans", [])}
    accepted, rejected = [], []
    for rec in records:
        reasons = []
        rtype = rec.get("record_type")
        if rtype not in RECORD_TYPES:
            reasons.append("unknown_record_type")
        ids = rec.get("evidence_ids") or []
        if not ids:
            reasons.append("no_evidence_ids")
        missing = [i for i in ids if i not in span_by_id]
        if missing:
            reasons.append("unknown_evidence_ids:" + ",".join(missing))
        span_texts = [span_by_id[i].get("normalized_excerpt", "") for i in ids if i in span_by_id]

        if rtype == "perf_comparator":
            if not rec.get("baseline_label"):
                reasons.append("missing_baseline_label")
            elif len(rec["baseline_label"].split()) > 14 or rec["baseline_label"].rstrip().endswith((",", "the")):
                reasons.append("baseline_label_not_stable")
            if rec.get("metric") not in ("runtime_s", "throughput", "speedup"):
                reasons.append("bad_metric")
            has_pair = rec.get("baseline_value") is not None and rec.get("treatment_value") is not None
            if not has_pair and rec.get("speedup") is None:
                reasons.append("no_numeric_content")
            for f in ("baseline_value", "treatment_value", "speedup"):
                if not _grounded(rec.get(f), span_texts):
                    reasons.append(f"ungrounded:{f}={rec.get(f)}")
            if has_pair and rec.get("speedup") is not None:
                b, t, s = rec["baseline_value"], rec["treatment_value"], rec["speedup"]
                if rec.get("metric") == "runtime_s" and t:
                    derived = b / t
                elif b:
                    derived = t / b
                else:
                    derived = None
                if derived is not None and not math.isclose(derived, s, rel_tol=0.05):
                    reasons.append(f"arithmetic_mismatch:derived={derived:.3f},stated={s}")
        elif rtype == "scal_series":
            series = rec.get("series") or []
            if len(series) < 2:
                reasons.append("series_too_short")
            scales = [p.get("scale") for p in series]
            if len(set(scales)) != len(scales):
                reasons.append("duplicate_scales")
            for p in series:
                if not _grounded(p.get("value"), span_texts):
                    reasons.append(f"ungrounded:series_value={p.get('value')}")
                if not _grounded(p.get("scale"), span_texts):
                    reasons.append(f"ungrounded:series_scale={p.get('scale')}")
        elif rtype == "port_support":
            plats = rec.get("platforms") or []
            if not plats:
                reasons.append("no_platforms")
            joined = " ".join(span_texts).lower()
            for p in plats:
                label = (p.get("platform_label") or "").lower()
                probe = [w for w in re.split(r"[^a-z0-9]+", label) if len(w) > 2]
                if probe and not any(w in joined for w in probe):
                    reasons.append(f"platform_not_in_spans:{p.get('platform_label')}")
        elif rtype == "sust_telemetry":
            if rec.get("power_w") is None or rec.get("bandwidth_value") is None:
                reasons.append("unpaired_telemetry")
            if not rec.get("paired_condition"):
                reasons.append("missing_paired_condition")
            for f in ("power_w", "bandwidth_value"):
                if not _grounded(rec.get(f), span_texts):
                    reasons.append(f"ungrounded:{f}={rec.get(f)}")

        out = dict(rec)
        out["verify_reasons"] = reasons
        (accepted if not reasons else rejected).append(out)
    return accepted, rejected


def summarize(paper_id, accepted, rejected):
    by = lambda rows, t: sum(1 for r in rows if r.get("record_type") == t)
    return {
        "paper_id": paper_id,
        "accepted_total": len(accepted),
        "rejected_total": len(rejected),
        "accepted_by_type": {t: by(accepted, t) for t in RECORD_TYPES},
        "rejected_by_type": {t: by(rejected, t) for t in RECORD_TYPES},
        "rejection_reasons": sorted({r for rec in rejected for r in rec["verify_reasons"]}),
    }
