#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate PVC ladder repeats and build the three-vendor comparison JSON.

Reads rebuild/pvc/results/ladder1/<config>/<repeat>/summary_metrics.json
(pulled from Stampede3), computes per-config mean and t-based 95% CIs over
repeat means (matching the H100 study's statistics), and joins the local
H100 aggregate_runs and RTX 5090 canonical branch into one comparison file
consumed by the figure scripts and the manuscript tables.
"""

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PVC_RES = Path(__file__).resolve().parent / "results" / "ladder_native"
PVC_GLOO = Path(__file__).resolve().parent / "results" / "ladder1_gloo"
H100 = ROOT / "coordination" / "outputs" / "agent3_engine" / "telemetry" / \
    "task208_tpds_observed_wave_v1" / "aggregate_runs"
RTX5090 = Path(__file__).resolve().parent / "results" / "rtx5090_seq1024"
OUT = Path(__file__).resolve().parent / "results" / "three_vendor.json"

T975 = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}  # df = n-1


def ci95(vals):
    n = len(vals)
    m = sum(vals) / n
    if n < 2:
        return m, m, m
    s = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1))
    t = T975.get(n - 1, 2.0)
    h = t * s / math.sqrt(n)
    return m, m - h, m + h


def collect_pvc(base=None):
    out = {}
    PVC = base or PVC_RES
    if not PVC.exists():
        return out
    for cfg_dir in sorted(PVC.iterdir()):
        if not cfg_dir.is_dir() or cfg_dir.name.startswith("gate"):
            continue
        runt, thr, mem, meta = [], [], [], None
        for rep in sorted(cfg_dir.iterdir()):
            s = rep / "summary_metrics.json"
            if not s.exists():
                continue
            j = json.loads(s.read_text(encoding="utf-8"))
            runt.append(j["step_time_ms_mean"])
            thr.append(j["throughput_tokens_per_s_mean"])
            mem.append(j["max_memory_bytes"])
            meta = j
        if not runt:
            man = None
            for rep in sorted(cfg_dir.iterdir()):
                f = rep / "failure_report.json"
                if f.exists():
                    man = json.loads(f.read_text(encoding="utf-8")).get("failure_class")
            out[cfg_dir.name] = {"status": "failed", "failure_class": man,
                                 "repeats": 0}
            continue
        rm, rlo, rhi = ci95(runt)
        tm, tlo, thi = ci95(thr)
        out[cfg_dir.name] = {
            "status": "completed", "repeats": len(runt),
            "paradigm": meta["paradigm"], "world_size": meta["world_size"],
            "runtime_ms": {"mean": round(rm, 2), "ci95_low": round(rlo, 2), "ci95_high": round(rhi, 2)},
            "throughput_tokens_per_s": {"mean": round(tm, 1), "ci95_low": round(tlo, 1), "ci95_high": round(thi, 1)},
            "max_memory_bytes": max(mem),
            "power": {"status": "tooling_unavailable"},
        }
    return out


def collect_h100(base=None):
    out = {}
    for cfg_dir in sorted((base or H100).iterdir()):
        s = cfg_dir / "summary_metrics.json"
        if not s.exists():
            continue
        j = json.loads(s.read_text(encoding="utf-8"))
        out[cfg_dir.name] = {
            "runtime_ms": {k: round(v, 2) for k, v in j["runtime_aggregate_ms"].items()
                           if k in ("mean", "ci95_low", "ci95_high")},
            "throughput_tokens_per_s": {k: round(v, 1) for k, v in
                                        j["throughput_aggregate_tokens_per_s"].items()
                                        if k in ("mean", "ci95_low", "ci95_high")},
            "power_w_mean": round(j["power_aggregate_watts"]["mean"], 1)
            if j.get("power_aggregate_watts") else None,
        }
    return out


def main():
    data = {"pvc_max1550_native": collect_pvc(),
            "pvc_max1550_gloo_fallback": collect_pvc(PVC_GLOO),
            "h100_sxm": collect_h100(),
            "rtx5090_seq1024": collect_h100(RTX5090)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=1), encoding="utf-8")
    for lane in ("pvc_max1550_native", "pvc_max1550_gloo_fallback"):
        done = sum(1 for v in data[lane].values() if v.get("status") == "completed")
        fail = sum(1 for v in data[lane].values() if v.get("status") == "failed")
        print(f"{lane}: {done} completed, {fail} failed")
    print(f"h100 configs: {len(data['h100_sxm'])}")
    print("->", OUT)


if __name__ == "__main__":
    main()
