#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ground-truth results cards for the E-V-C fidelity experiment.

Takes measured anchor telemetry (H100 runtime-stack aggregates; PVC/5090 can
be added the same way), renders each paradigm/lane as short paper-style prose
in three writing styles, and emits evidence-card-shaped JSON whose spans are
those sentences. Because the prose is generated from known telemetry, the
true typed records are known exactly (written to truth_labels.jsonl).

Variants:
  clean            — internally consistent prose
  err_ratio        — stated speedup contradicts the two stated throughputs
  err_inverted     — speedup direction flipped (baseline/treatment swapped)
  err_dup_scale    — scaling series repeats a scale with a second value

Every planted error is internally detectable (ratio-vs-components or series
shape), which is exactly what the deterministic verifier claims to catch.
"""

import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AGG = ROOT / "coordination" / "outputs" / "agent3_engine" / "telemetry" / \
    "task208_tpds_observed_wave_v1" / "aggregate_runs"
OUT = Path(__file__).resolve().parent / "truth_cards"
LANES = {
    ("ddp", "single_node"): ["ddp_single_node_scale_%d" % s for s in (1, 2, 4, 8)],
    ("ddp", "multi_node"): ["ddp_multi_node_scale_%d" % s for s in (4, 8, 16)],
    ("tp", "single_node"): ["tp_single_node_scale_%d" % s for s in (1, 2, 4, 8)],
    ("tp", "multi_node"): ["tp_multi_node_scale_%d" % s for s in (4, 8, 16)],
    ("pp", "single_node"): ["pp_single_node_scale_%d" % s for s in (2, 4, 8)],
    ("pp", "multi_node"): ["pp_multi_node_scale_%d" % s for s in (4, 8, 16)],
}
PARADIGM_NAME = {"ddp": "data-parallel", "tp": "tensor-parallel", "pp": "pipeline-parallel"}


def load_lane(configs):
    rows = []
    for cid in configs:
        p = AGG / cid / "summary_metrics.json"
        if not p.exists():
            continue
        j = json.load(open(p, encoding="utf-8"))
        scale = int(cid.rsplit("_", 1)[1])
        rows.append({
            "config_id": cid,
            "scale": scale,
            "runtime_ms": round(j["runtime_aggregate_ms"]["mean"], 2),
            "mtoks": round(j["throughput_aggregate_tokens_per_s"]["mean"] / 1e6, 3),
            "power_w": round(j["power_aggregate_watts"]["mean"], 1) if j.get("power_aggregate_watts") else None,
            "mem_gb": round(j["memory_aggregate"]["peak_gpu_memory_bytes"] / 2**30, 2)
            if j.get("memory_aggregate", {}).get("peak_gpu_memory_bytes") else None,
        })
    return sorted(rows, key=lambda r: r["scale"])


def styles(paradigm, lane, rows, speedup, base, top):
    name = PARADIGM_NAME[paradigm]
    lane_txt = "a single H100 node" if lane == "single_node" else "two H100 nodes"
    series_plain = "; ".join(f"at {r['scale']} GPUs we measure {r['mtoks']} million tokens per second"
                             for r in rows)
    series_narr = ", then ".join(f"{r['mtoks']} Mtok/s on {r['scale']} GPUs" for r in rows)
    s1 = (f"We evaluate {name} training on {lane_txt}. {series_plain}. "
          f"Relative to the {base['scale']}-GPU configuration at {base['mtoks']} million tokens "
          f"per second, the {top['scale']}-GPU configuration at {top['mtoks']} million tokens per "
          f"second corresponds to a {speedup}x throughput gain. Mean step time at "
          f"{top['scale']} GPUs is {top['runtime_ms']} ms.")
    s2 = (f"Scaling the {name} configuration across {lane_txt} raises throughput from "
          f"{series_narr}. The end-to-end gain over the {base['scale']}-GPU baseline "
          f"({base['mtoks']} Mtok/s) reaches {speedup}x at {top['scale']} GPUs, where a "
          f"training step takes {top['runtime_ms']} ms on average.")
    s3 = (f"Our {name} implementation delivers a {speedup}x speedup on {lane_txt}, "
          f"reaching {top['mtoks']} million tokens per second at scale {top['scale']} versus "
          f"{base['mtoks']} at scale {base['scale']}. Step latency stays at {top['runtime_ms']} ms. "
          f"{series_plain}.")
    return {"plain": s1, "narrative": s2, "headline": s3}


def make_card(card_id, paradigm, lane, prose, power_row):
    sentences = [s.strip() + "." for s in prose.split(". ") if s.strip()]
    spans = []
    for i, s in enumerate(sentences):
        spans.append({"evidence_id": f"EVID-{card_id}-{i+1:03d}",
                      "criterion_tags": ["performance", "scalability"],
                      "source_kind": "results_card",
                      "evidence_mode": "ground_truth_probe",
                      "claim_type": "benchmark",
                      "normalized_excerpt": s})
    if power_row and power_row.get("power_w"):
        spans.append({"evidence_id": f"EVID-{card_id}-PWR",
                      "criterion_tags": ["sustainability"],
                      "source_kind": "results_card",
                      "evidence_mode": "ground_truth_probe",
                      "claim_type": "telemetry",
                      "normalized_excerpt":
                          f"Mean device power during the {power_row['scale']}-GPU run was "
                          f"{power_row['power_w']} W with peak GPU memory {power_row['mem_gb']} GB."})
    return {
        "evidence_card_version": "evidence_card_v1",
        "card_id": f"CARD-{card_id}",
        "paper_id": card_id,
        "corpus_role": "ground_truth_probe",
        "bibliographic_stub": {"title": f"Synthetic results card {card_id}",
                               "year": 2026, "venue": "ground-truth probe"},
        "study_stub": {"model_family": "transformer_or_llm",
                       "parallelism_type": [PARADIGM_NAME[paradigm]],
                       "hardware_platform_mentions": ["H100 SXM"]},
        "evidence_spans": spans,
    }


def truth_records(card_id, rows, base, top, speedup):
    recs = [{
        "record_type": "perf_comparator", "criterion": "performance",
        "baseline_label": f"{base['scale']}-GPU configuration",
        "treatment_label": f"{top['scale']}-GPU configuration",
        "metric": "throughput", "baseline_value": base["mtoks"],
        "treatment_value": top["mtoks"], "speedup": speedup,
        "scale_label": f"{top['scale']} GPUs", "hardware_label": "H100 SXM",
    }, {
        "record_type": "scal_series", "criterion": "scalability",
        "series": [{"scale": r["scale"], "value": r["mtoks"], "metric": "throughput"} for r in rows],
    }]
    return recs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    labels = []
    n = 0
    for (paradigm, lane), configs in LANES.items():
        rows = load_lane(configs)
        if len(rows) < 2:
            print("skip lane", paradigm, lane, "rows", len(rows))
            continue
        base, top = rows[0], rows[-1]
        true_speedup = round(top["mtoks"] / base["mtoks"], 2)
        for style_name in ("plain", "narrative", "headline"):
            for variant in ("clean", "err_ratio", "err_inverted", "err_dup_scale"):
                vrows = [dict(r) for r in rows]
                speedup = true_speedup
                planted = None
                if variant == "err_ratio":
                    speedup = round(true_speedup * 1.6 + 0.7, 2)
                    planted = "arithmetic:ratio_vs_components"
                elif variant == "err_inverted":
                    speedup = round(base["mtoks"] / top["mtoks"], 2)
                    planted = "arithmetic:direction_flip"
                elif variant == "err_dup_scale":
                    vrows.append(dict(vrows[-1], mtoks=round(vrows[-1]["mtoks"] * 1.18, 3)))
                    planted = "series:duplicate_scale"
                card_id = f"GT-{paradigm.upper()}-{lane[:5]}-{style_name[:4]}-{variant}".upper()
                prose = styles(paradigm, lane, vrows, speedup, base, vrows[-1])[style_name]
                card = make_card(card_id, paradigm, lane, prose, top)
                json.dump(card, open(OUT / f"{card_id}.json", "w", encoding="utf-8"),
                          ensure_ascii=False, indent=1)
                labels.append({
                    "paper_id": card_id, "paradigm": paradigm, "lane": lane,
                    "style": style_name, "variant": variant, "planted_error": planted,
                    "truth": truth_records(card_id, rows, base, top, true_speedup),
                    "stated_speedup": speedup,
                })
                n += 1
    with open(OUT / "truth_labels.jsonl", "w", encoding="utf-8") as f:
        for row in labels:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("cards:", n, "->", OUT)


if __name__ == "__main__":
    main()
