#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Three-vendor observed-mode scaling figure (single column, two panels).

Reads rebuild/pvc/results/three_vendor.json and renders DDP throughput and
scaling efficiency across NVIDIA H100 SXM, Intel Max 1550 (native xccl and
the gloo host-staged fallback), and RTX 5090 under the shared seq-1024
contract. Output: paper/figures/three_vendor_scaling.{pdf,png}.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "rebuild" / "pvc" / "results" / "three_vendor.json"
OUTDIR = ROOT / "paper" / "figures"

SERIES = [
    ("h100_sxm", "ddp_single_node_scale_%d", "H100 SXM (NCCL)", "#1f77b4", "o", "-"),
    ("pvc_max1550_native", "pvc_ddp_single_node_scale_%d", "Max 1550 (native xccl)", "#2ca02c", "s", "-"),
    ("rtx5090_seq1024", "ddp_single_node_scale_%d", "RTX 5090 (NCCL)", "#9467bd", "^", "-"),
    ("pvc_max1550_gloo_fallback", "pvc_ddp_single_node_scale_%d",
     "Max 1550 (host-staged fallback)", "#d62728", "x", "--"),
]
SCALES = [1, 2, 4, 8]


def get(vendor_block, key_tpl, scale, field):
    cfg = vendor_block.get(key_tpl % scale)
    if not cfg or cfg.get("status", "completed") == "failed":
        return None
    node = cfg[field]
    return node["mean"], node.get("ci95_low", node["mean"]), node.get("ci95_high", node["mean"])


def main():
    data = json.loads(DATA.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(nrows=2, figsize=(3.48, 4.6), dpi=300)

    ax = axes[0]
    for block_key, tpl, label, color, marker, ls in SERIES:
        xs, ys, lo, hi = [], [], [], []
        for s in SCALES:
            v = get(data[block_key], tpl, s, "throughput_tokens_per_s")
            if v is None:
                continue
            xs.append(s)
            ys.append(v[0] / 1e6)
            lo.append(v[1] / 1e6)
            hi.append(v[2] / 1e6)
        err = [[y - l for y, l in zip(ys, lo)], [h - y for y, h in zip(ys, hi)]]
        ax.errorbar(xs, ys, yerr=err, label=label, color=color, marker=marker,
                    ls=ls, ms=4, lw=1.4, capsize=2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(SCALES)
    ax.set_xticklabels([str(s) for s in SCALES])
    ax.set_yscale("log")
    ax.set_xlabel("Ranks (one node)")
    ax.set_ylabel("Throughput (Mtok/s)")
    ax.set_title("(a) DDP throughput, shared contract", fontsize=9.5)
    handles, labels = ax.get_legend_handles_labels()
    ax.grid(alpha=0.3, which="both")

    ax = axes[1]
    for block_key, tpl, label, color, marker, ls in SERIES:
        base = get(data[block_key], tpl, 1, "throughput_tokens_per_s")
        if base is None:
            base = get(data[block_key], tpl, 2, "throughput_tokens_per_s")
            base_scale = 2
        else:
            base_scale = 1
        xs, ys = [], []
        for s in SCALES:
            v = get(data[block_key], tpl, s, "throughput_tokens_per_s")
            if v is None or s < base_scale:
                continue
            xs.append(s)
            ys.append(v[0] / base[0] / (s / base_scale))
        ax.plot(xs, ys, label=label, color=color, marker=marker, ls=ls, ms=4, lw=1.4)
    ax.axhline(1.0, color="black", ls=":", lw=1.0)
    ax.set_xscale("log", base=2)
    ax.set_xticks(SCALES)
    ax.set_xticklabels([str(s) for s in SCALES])
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("Ranks (one node)")
    ax.set_ylabel("Scaling efficiency")
    ax.set_title("(b) Efficiency relative to linear", fontsize=9.5)
    ax.grid(alpha=0.3)

    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=5.8,
               columnspacing=0.9, handletextpad=0.5, bbox_to_anchor=(0.55, 1.0))
    fig.tight_layout(pad=1.0, rect=[0, 0, 1, 0.93])
    OUTDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTDIR / "three_vendor_scaling.pdf")
    fig.savefig(OUTDIR / "three_vendor_scaling.png")
    print("written:", OUTDIR / "three_vendor_scaling.png")


if __name__ == "__main__":
    main()
