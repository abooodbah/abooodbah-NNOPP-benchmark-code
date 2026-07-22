#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E-V-C v2 extraction driver.

Reads evidence-card JSON files, queries an OpenAI-compatible chat endpoint
(llama-server, vLLM, etc.) with a strict JSON schema, verifies every record
with the deterministic verifier, and writes one JSONL row per paper with
accepted records, rejected records (reasons preserved), and timing.

Usage:
  python run_extract.py --cards DIR [DIR ...] --out results.jsonl \
      [--base-url http://127.0.0.1:8080/v1] [--model local] [--limit N]

Offline check (verifier only, no LLM): --selftest
"""

import argparse
import glob
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evc_core import JSON_SCHEMA, SYSTEM_PROMPT, build_user_prompt, summarize, verify_records


def chat(base_url, model, card, timeout=600, retries=2):
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 3000,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(card)},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "evc_records", "schema": JSON_SCHEMA, "strict": True},
        },
    }
    last_err = None
    for attempt in range(retries + 1):
        if attempt == retries:  # last try: relax to json_object for servers whose
            payload["response_format"] = {"type": "json_object"}  # grammar path fights the chat template
        body = json.dumps(payload).encode("utf-8")
        try:
            req = urllib.request.Request(
                base_url.rstrip("/") + "/chat/completions", data=body,
                headers={"Content-Type": "application/json",
                         "Authorization": "Bearer " + os.environ.get("EVC_API_KEY", "none")})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                out = json.load(resp)
            content = out["choices"][0]["message"]["content"]
            return json.loads(content), None
        except Exception as exc:  # noqa: BLE001 - preserved as data
            last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(2 * (attempt + 1))
    return None, last_err


def selftest():
    card = {
        "evidence_spans": [
            {"evidence_id": "E1", "normalized_excerpt": "training takes 94.7 seconds on one V100 and 24.9 seconds on 4 V100 GPUs, a 3.8x speedup"},
            {"evidence_id": "E2", "normalized_excerpt": "power draw was 264 W"},
        ]
    }
    records = [
        {"record_type": "perf_comparator", "criterion": "performance",
         "baseline_label": "single V100 GPU", "treatment_label": "4x V100 DDP",
         "metric": "runtime_s", "baseline_value": 94.7, "treatment_value": 24.9,
         "speedup": 3.8, "scale_label": "4 GPUs", "hardware_label": "V100",
         "evidence_ids": ["E1"]},
        {"record_type": "perf_comparator", "criterion": "performance",
         "baseline_label": "single V100 GPU", "treatment_label": "4x V100 DDP",
         "metric": "runtime_s", "baseline_value": 94.7, "treatment_value": 24.9,
         "speedup": 9.9, "scale_label": "4 GPUs", "evidence_ids": ["E1"]},  # bad arithmetic + ungrounded
        {"record_type": "sust_telemetry", "criterion": "sustainability",
         "power_w": 264.0, "bandwidth_value": 103.0, "bandwidth_unit": "GB/s",
         "paired_condition": "4-GPU run", "evidence_ids": ["E2"]},  # bandwidth ungrounded
    ]
    accepted, rejected = verify_records(card, records)
    assert len(accepted) == 1, accepted
    assert any("arithmetic_mismatch" in r or "ungrounded" in r
               for rec in rejected for r in rec["verify_reasons"]), rejected
    print("selftest OK:", json.dumps(summarize("SELF", accepted, rejected)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", nargs="+", default=[])
    ap.add_argument("--out", default="evc_results.jsonl")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="local")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return

    paths = []
    for d in args.cards:
        paths.extend(sorted(glob.glob(os.path.join(d, "*.json"))))
    if args.limit:
        paths = paths[: args.limit]
    done = set()
    if os.path.exists(args.out):
        for line in open(args.out, encoding="utf-8"):
            try:
                done.add(json.loads(line)["paper_id"])
            except (KeyError, json.JSONDecodeError):
                pass
    with open(args.out, "a", encoding="utf-8") as sink:
        for i, path in enumerate(paths):
            card = json.load(open(path, encoding="utf-8"))
            pid = card.get("paper_id") or os.path.basename(path).replace(".json", "")
            if pid in done:
                continue
            t0 = time.time()
            parsed, err = chat(args.base_url, args.model, card)
            row = {"paper_id": pid, "card_path": path, "elapsed_s": round(time.time() - t0, 1)}
            if err:
                row.update({"status": "llm_error", "error": err})
            else:
                accepted, rejected = verify_records(card, parsed.get("records", []))
                row.update({"status": "ok", "accepted": accepted, "rejected": rejected,
                            "summary": summarize(pid, accepted, rejected)})
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()
            print(f"[{i+1}/{len(paths)}] {pid} {row.get('status')} "
                  f"acc={len(row.get('accepted', []))} rej={len(row.get('rejected', []))} "
                  f"{row['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
