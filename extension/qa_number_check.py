#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cross-check manuscript numbers against their source artifacts.

Every claim-bearing number that the rebuild introduced must appear in (and
match) the artifact JSON it derives from. Checks fail loudly; run before
every ship. Extend CHECKS as sections gain numbers.
"""

import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
TV = json.loads((ROOT / "rebuild/pvc/results/three_vendor.json").read_text(encoding="utf-8"))
FID = json.loads((ROOT / "rebuild/evc/evc_fidelity.json").read_text(encoding="utf-8"))

PVC = TV["pvc_max1550_native"]
H100 = TV["h100_sxm"]
R5090 = TV["rtx5090_seq1024"]
GLOO = TV["pvc_max1550_gloo_fallback"]


def eff(block, tpl, s, base=1):
    b = block[tpl % base]["throughput_tokens_per_s"]["mean"]
    t = block[tpl % s]["throughput_tokens_per_s"]["mean"]
    return t / b / (s / base)


DERIVED = {
    "pvc_w1_ms": PVC["pvc_ddp_single_node_scale_1"]["runtime_ms"]["mean"],
    "pvc_w8_ms": PVC["pvc_ddp_single_node_scale_8"]["runtime_ms"]["mean"],
    "pvc_w1_mtoks": PVC["pvc_ddp_single_node_scale_1"]["throughput_tokens_per_s"]["mean"] / 1e6,
    "pvc_w8_mtoks": PVC["pvc_ddp_single_node_scale_8"]["throughput_tokens_per_s"]["mean"] / 1e6,
    "h100_w8_mtoks": H100["ddp_single_node_scale_8"]["throughput_tokens_per_s"]["mean"] / 1e6,
    "pvc_gain": PVC["pvc_ddp_single_node_scale_8"]["throughput_tokens_per_s"]["mean"]
    / PVC["pvc_ddp_single_node_scale_1"]["throughput_tokens_per_s"]["mean"],
    "pvc_inflation_pct": 100 * (PVC["pvc_ddp_single_node_scale_8"]["runtime_ms"]["mean"]
                                / PVC["pvc_ddp_single_node_scale_1"]["runtime_ms"]["mean"] - 1),
    "h100_inflation_pct": 100 * (H100["ddp_single_node_scale_8"]["runtime_ms"]["mean"]
                                 / H100["ddp_single_node_scale_1"]["runtime_ms"]["mean"] - 1),
    "single_rank_gap_pct": 100 * (PVC["pvc_ddp_single_node_scale_1"]["runtime_ms"]["mean"]
                                  / H100["ddp_single_node_scale_1"]["runtime_ms"]["mean"] - 1),
    "eff_pvc8": eff(PVC, "pvc_ddp_single_node_scale_%d", 8),
    "eff_h1008": eff(H100, "ddp_single_node_scale_%d", 8),
    "eff_50908": eff(R5090, "ddp_single_node_scale_%d", 8),
    "eff_gloo8": eff(GLOO, "pvc_ddp_single_node_scale_%d", 8),
    "gloo_w2_ms": GLOO["pvc_ddp_single_node_scale_2"]["runtime_ms"]["mean"],
    "gloo_w8_ms": GLOO["pvc_ddp_single_node_scale_8"]["runtime_ms"]["mean"],
}

S = FID["summary"]
C = FID["clean"]
P = FID["planted"]

# (claimed value, derived value, absolute tolerance, description)
CHECKS = [
    (34.44, DERIVED["pvc_w1_ms"], 0.01, "09: PVC w1 step ms"),
    (44.80, DERIVED["pvc_w8_ms"], 0.01, "09: PVC w8 step ms"),
    (0.238, DERIVED["pvc_w1_mtoks"], 0.001, "09: PVC w1 Mtok/s"),
    (1.463, DERIVED["pvc_w8_mtoks"], 0.001, "09: PVC w8 Mtok/s"),
    (1.339, DERIVED["h100_w8_mtoks"], 0.001, "09: H100 w8 Mtok/s"),
    (6.15, DERIVED["pvc_gain"], 0.01, "09: PVC 1->8 gain"),
    (30.0, DERIVED["pvc_inflation_pct"], 1.0, "09: PVC inflation %"),
    (78.0, DERIVED["h100_inflation_pct"], 1.0, "09: H100 inflation %"),
    (23.0, DERIVED["single_rank_gap_pct"], 1.0, "09: single-rank gap %"),
    (0.77, DERIVED["eff_pvc8"], 0.005, "09/fig: PVC eff@8"),
    (0.57, DERIVED["eff_h1008"], 0.005, "09/fig: H100 eff@8"),
    (0.94, DERIVED["eff_50908"], 0.005, "09/fig: 5090 eff@8"),
    (0.13, DERIVED["eff_gloo8"], 0.005, "09/fig: gloo eff@8"),
    (136.63, DERIVED["gloo_w2_ms"], 0.01, "09: gloo w2 ms"),
    (265.44, DERIVED["gloo_w8_ms"], 0.01, "09: gloo w8 ms"),
    (0.941, S["perf_recall"], 0.001, "tab: perf recall"),
    (1.0, S["perf_precision"], 0.001, "tab: perf precision"),
    (0.941, S["series_recall"], 0.001, "tab: series recall"),
    (1.0, S["series_precision"], 0.001, "tab: series precision"),
    (1.0, S["catch_rates"]["arithmetic:ratio_vs_components"], 0.001, "tab: ratio catch"),
    (1.0, S["catch_rates"]["series:duplicate_scale"], 0.001, "tab: dup catch"),
    (0.833, S["catch_rates"]["arithmetic:direction_flip"], 0.001, "tab: flip catch"),
    (16, C["perf_tp"], 0, "tab: perf tp 16"),
    (16, C["series_tp"], 0, "tab: series tp 16"),
    (18, P["arithmetic:ratio_vs_components"]["n"], 0, "tab: ratio n 18"),
    (16, P["series:duplicate_scale"]["n"], 0, "tab: dup n 16"),
    (15, P["arithmetic:direction_flip"]["caught"], 0, "tab/10: flips caught 15"),
    (3, P["arithmetic:direction_flip"]["survived"], 0, "10: flips survived 3"),
    (49, sum(v["caught"] for v in P.values()), 0, "tab: total caught 49"),
    (52, sum(v["n"] for v in P.values()), 0, "tab: planted total 52"),
    (3, FID["llm_errors"], 0, "tab: llm errors 3"),
]

CA = json.loads((ROOT / "rebuild/evc/corpus_audit.json").read_text(encoding="utf-8"))
CM = {w: json.loads((ROOT / f"rebuild/pvc/results/comm_w{w}.json").read_text(encoding="utf-8"))
      for w in (2, 4, 8)}
_rej = CA["rejection_reason_distribution"]
CHECKS += [
    (20, CA["accepted_records_by_type"].get("perf_comparator", 0), 0, "08: perf records 20"),
    (14, CA["papers_with_verified_counts"]["perf_comparator"], 0, "08: perf papers 14"),
    (3, CA["accepted_records_by_type"].get("scal_series", 0), 0, "08: series records 3"),
    (2, CA["papers_with_verified_counts"]["scal_series"], 0, "08: series papers 2"),
    (5, CA["papers_with_verified_counts"]["port_support"], 0, "08: port papers 5"),
    (0, CA["papers_with_verified_counts"]["sust_telemetry"], 0, "08: sust papers 0"),
    (29, sum(_rej.values()), 0, "08: rejections 29"),
    (14, _rej.get("ungrounded", 0), 0, "08: ungrounded 14"),
    (6, _rej.get("unknown_evidence_ids", 0), 0, "08: bad ids 6"),
    (6.19, CM[2]["decomposition_ms"]["comm_mean"], 0.01, "09: comm w2"),
    (17.41, CM[8]["decomposition_ms"]["comm_mean"], 0.01, "09: comm w8"),
    (14.0, 100 * CM[2]["comm_share_unoverlapped"], 0.6, "09: share w2 14%"),
    (31.0, 100 * CM[8]["comm_share_unoverlapped"], 0.6, "09: share w8 31%"),
    (11.2, (CM[8]["decomposition_ms"]["compute_mean"] + CM[8]["decomposition_ms"]["comm_mean"]
            + CM[8]["decomposition_ms"]["opt_mean"]) - DERIVED["pvc_w8_ms"], 0.15,
     "09: overlap benefit 11.2ms"),
    (23.0, 100 * (1 - DERIVED["pvc_w1_ms"] / DERIVED["pvc_w8_ms"]), 1.0, "09: pvc exposure 23%"),
    (44.0, 100 * (1 - H100["ddp_single_node_scale_1"]["runtime_ms"]["mean"]
                  / H100["ddp_single_node_scale_8"]["runtime_ms"]["mean"]), 1.0, "09: h100 exposure 44%"),
    (169.8, CM[2]["peak_bus_bandwidth_gbps"], 0.1, "09: peak BW w2"),
    (73.8, CM[4]["peak_bus_bandwidth_gbps"], 0.1, "09: BW w4"),
    (130.6, CM[8]["peak_bus_bandwidth_gbps"], 0.1, "09: BW w8"),
]


def main():
    failures = 0
    for claimed, derived, tol, desc in CHECKS:
        ok = abs(claimed - derived) <= tol + 1e-12
        if not ok:
            failures += 1
            print(f"FAIL {desc}: claimed {claimed} vs derived {round(derived, 4)}")
    print(f"{len(CHECKS) - failures}/{len(CHECKS)} checks passed")
    if failures:
        sys.exit(1)
    # existence checks: figure + tables referenced by the new sections
    for rel in ("figures/three_vendor_scaling.pdf", "tables/table_evc_fidelity.tex",
                "figures/figure_three_vendor_scaling.tex"):
        assert (PAPER / rel).exists(), rel
    print("artifact existence OK")


if __name__ == "__main__":
    main()
