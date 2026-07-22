#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Score the ground-truth fidelity experiment.

Joins gt_results.jsonl (extraction + verification output) with
truth_cards/truth_labels.jsonl and reports:
  - record recovery on clean cards: precision / recall for perf_comparator
    (matched on speedup within 2% and treatment value) and scal_series
    (matched on series length + values within 2%)
  - planted-error catch rate by class: an error is CAUGHT when the faulty
    record is rejected by the verifier (or never extracted); it SURVIVES
    when an accepted record carries the planted wrong value
  - wrong-number survival rate: accepted records on planted cards whose
    speedup matches the planted (wrong) value
Writes evc_fidelity.json for the paper tables.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def close(a, b, tol=0.02):
    if a is None or b is None:
        return False
    return abs(a - b) <= tol * max(abs(b), 1e-9)


def main():
    labels = {}
    for line in open(HERE / "truth_cards" / "truth_labels.jsonl", encoding="utf-8"):
        row = json.loads(line)
        labels[row["paper_id"]] = row
    results = {}
    for line in open(HERE / "gt_results.jsonl", encoding="utf-8"):
        row = json.loads(line)
        results[row["paper_id"]] = row

    clean_stats = {"perf_tp": 0, "perf_fn": 0, "perf_fp": 0,
                   "series_tp": 0, "series_fn": 0, "series_fp": 0}
    catch = {}
    survive = {}
    llm_errors = 0
    for pid, lab in labels.items():
        res = results.get(pid)
        if res is None:
            continue
        if res.get("status") != "ok":
            llm_errors += 1
            continue
        accepted = res.get("accepted", [])
        rejected = res.get("rejected", [])
        truth = {r["record_type"]: r for r in lab["truth"]}
        if lab["variant"] == "clean":
            t = truth["perf_comparator"]
            hit = [a for a in accepted if a.get("record_type") == "perf_comparator"
                   and close(a.get("speedup"), t["speedup"])
                   and close(a.get("treatment_value"), t["treatment_value"])]
            clean_stats["perf_tp" if hit else "perf_fn"] += 1
            extra = [a for a in accepted if a.get("record_type") == "perf_comparator"]
            clean_stats["perf_fp"] += max(0, len(extra) - len(hit))
            ts = truth["scal_series"]["series"]
            shit = []
            for a in accepted:
                if a.get("record_type") != "scal_series":
                    continue
                got = a.get("series") or []
                if len(got) == len(ts) and all(
                        close(g.get("value"), t2["value"]) and g.get("scale") == t2["scale"]
                        for g, t2 in zip(sorted(got, key=lambda x: x["scale"]), ts)):
                    shit.append(a)
            clean_stats["series_tp" if shit else "series_fn"] += 1
            sextra = [a for a in accepted if a.get("record_type") == "scal_series"]
            clean_stats["series_fp"] += max(0, len(sextra) - len(shit))
        else:
            cls = lab["planted_error"]
            catch.setdefault(cls, {"caught": 0, "survived": 0, "n": 0})
            catch[cls]["n"] += 1
            planted = lab["stated_speedup"]
            bad_accepted = [a for a in accepted
                            if a.get("record_type") == "perf_comparator"
                            and close(a.get("speedup"), planted)]
            if lab["variant"] == "err_dup_scale":
                bad_accepted = [a for a in accepted
                                if a.get("record_type") == "scal_series"
                                and len({p["scale"] for p in (a.get("series") or [])})
                                != len(a.get("series") or [])]
                bad_accepted += [a for a in accepted
                                 if a.get("record_type") == "scal_series"
                                 and len(a.get("series") or []) > len(truth["scal_series"]["series"])]
            if bad_accepted:
                catch[cls]["survived"] += 1
            else:
                catch[cls]["caught"] += 1

    out = {"clean": clean_stats, "planted": catch, "llm_errors": llm_errors,
           "n_results": len(results), "n_labels": len(labels)}
    ptp, pfn, pfp = clean_stats["perf_tp"], clean_stats["perf_fn"], clean_stats["perf_fp"]
    stp, sfn, sfp = clean_stats["series_tp"], clean_stats["series_fn"], clean_stats["series_fp"]
    out["summary"] = {
        "perf_recall": round(ptp / max(1, ptp + pfn), 3),
        "perf_precision": round(ptp / max(1, ptp + pfp), 3),
        "series_recall": round(stp / max(1, stp + sfn), 3),
        "series_precision": round(stp / max(1, stp + sfp), 3),
        "catch_rates": {k: round(v["caught"] / max(1, v["n"]), 3) for k, v in catch.items()},
    }
    (HERE / "evc_fidelity.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
