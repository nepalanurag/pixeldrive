#!/usr/bin/env python3
"""Merge Gemma 4 E4B teacher outputs into train_final.jsonl, dpo_final.jsonl, and teacher_report.json.

Strictly leaves valid.jsonl untouched. Uses train.jsonl's exact chat system prompt and schema.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent / "data" / "distill_v2"
TRAIN_IN = BASE / "train.jsonl"
VALID_IN = BASE / "valid.jsonl"
DPO_IN = BASE / "dpo_pairs.jsonl"
MM_IN = BASE / "gemma4_e4b_multimodal.jsonl"
TEXT_IN = BASE / "gemma4_e4b_text_verified.jsonl"
TEXT_SUMMARY_IN = BASE / "gemma4_e4b_text_summary.json"

TRAIN_OUT = BASE / "train_final.jsonl"
DPO_OUT = BASE / "dpo_final.jsonl"
REPORT_OUT = BASE / "teacher_report.json"


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> None:
    train_rows = load_jsonl(TRAIN_IN)
    valid_rows = load_jsonl(VALID_IN)
    dpo_rows = load_jsonl(DPO_IN)
    mm_rows = load_jsonl(MM_IN)
    text_rows = load_jsonl(TEXT_IN)
    text_summary = json.loads(TEXT_SUMMARY_IN.read_text(encoding="utf-8")) if TEXT_SUMMARY_IN.is_file() else {}

    sys_prompt = train_rows[0]["messages"][0]["content"]

    def make_chat_row(rid: str, source: str, app: str, prompt: str, chosen: str) -> dict:
        return {
            "id": rid,
            "source": source,
            "app": app or "unknown",
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": prompt.strip()},
                {"role": "assistant", "content": chosen.strip()},
            ],
        }

    # --- Build train_final.jsonl ---
    train_final: list[dict] = list(train_rows)

    # 3x upsampled multimodal teacher SFT rows
    mm_added = 0
    for idx, r in enumerate(mm_rows):
        prompt = r.get("prompt", "")
        chosen = r.get("chosen", "")
        if not prompt or not chosen:
            continue
        app = r.get("app_name") or r.get("app_pkg") or "unknown"
        cat = r.get("category") or "tap"
        for rep in range(3):
            train_final.append(
                make_chat_row(
                    rid=f"{r.get('screen_id', 'mm')}_{idx}_r{rep}",
                    source=f"gemma4_e4b_mm_{cat}",
                    app=app,
                    prompt=prompt,
                    chosen=chosen,
                )
            )
            mm_added += 1

    # 5x upsampled teacher-verified pixel11_hard_trace corrections
    hard_added = 0
    hard_unique = 0
    for r in text_rows:
        if r.get("bucket") == "pixel11_hard_trace" and r.get("valid") and r.get("chosen"):
            hard_unique += 1
            for rep in range(5):
                train_final.append(
                    make_chat_row(
                        rid=f"{r['id']}_tchr_r{rep}",
                        source="gemma4_e4b_p11_hard_trace",
                        app=str(r.get("app") or "unknown"),
                        prompt=r["prompt"],
                        chosen=r["chosen"],
                    )
                )
                hard_added += 1

    # 1x teacher-agreed dynamic_state rows
    dyn_added = 0
    for r in text_rows:
        if r.get("bucket") == "dynamic_state" and r.get("valid") and r.get("agrees") and r.get("chosen"):
            train_final.append(
                make_chat_row(
                    rid=f"{r['id']}_tchr_ok",
                    source=f"gemma4_e4b_dyn_{r.get('family') or 'state'}",
                    app=str(r.get("app") or "unknown"),
                    prompt=r["prompt"],
                    chosen=r["chosen"],
                )
            )
            dyn_added += 1

    with TRAIN_OUT.open("w", encoding="utf-8") as f:
        for row in train_final:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # --- Build dpo_final.jsonl ---
    dpo_final: list[dict] = list(dpo_rows)
    seen_dpo = {(r.get("prompt", "").strip(), r.get("chosen", "").strip(), r.get("rejected", "").strip()) for r in dpo_final}

    mm_dpo_added = 0
    for idx, r in enumerate(mm_rows):
        p = str(r.get("prompt") or "").strip()
        c = str(r.get("chosen") or "").strip()
        rej = str(r.get("rejected") or "").strip()
        if not (p and c and rej) or c == rej:
            continue
        key = (p, c, rej)
        if key in seen_dpo:
            continue
        seen_dpo.add(key)
        dpo_final.append(
            {
                "id": f"mm_{r.get('screen_id', 's')}_{idx}",
                "family": "pixel11_multimodal",
                "stateTag": str(r.get("category") or "tap"),
                "prompt": p,
                "chosen": c,
                "rejected": rej,
            }
        )
        mm_dpo_added += 1

    text_dpo_added = 0
    text_dpo_by_bucket = Counter()
    for r in text_rows:
        if not r.get("valid"):
            continue
        p = str(r.get("prompt") or "").strip()
        c = str(r.get("chosen") or "").strip()
        rej = str(r.get("rejected") or "").strip()
        if not (p and c and rej) or c == rej:
            continue
        key = (p, c, rej)
        if key in seen_dpo:
            continue
        seen_dpo.add(key)
        dpo_final.append(
            {
                "id": f"tchr_{r['id']}",
                "family": str(r.get("family") or r.get("bucket")),
                "stateTag": str(r.get("stateTag") or r.get("bucket")),
                "prompt": p,
                "chosen": c,
                "rejected": rej,
            }
        )
        text_dpo_added += 1
        text_dpo_by_bucket[r.get("bucket", "unknown")] += 1

    with DPO_OUT.open("w", encoding="utf-8") as f:
        for row in dpo_final:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # --- Compute report ---
    bt = Counter()
    bv = Counter()
    ba = Counter()
    be = Counter()
    for r in text_rows:
        b = r.get("bucket", "unknown")
        bt[b] += 1
        if r.get("valid"):
            bv[b] += 1
            if r.get("agrees"):
                ba[b] += 1
            if r.get("exact_agrees"):
                be[b] += 1

    unique_apps = {str(r.get("app", "")).strip() for r in train_final if str(r.get("app", "")).strip()}

    report = {
        "teacher_model": text_summary.get("model", "mlx-community/gemma-4-e4b-it-4bit"),
        "multimodal": {
            "screens": 29,
            "valid_rows": len(mm_rows),
            "valid_rate": round(len(mm_rows) / (29 * 5), 4),
            "dpo_pairs_raw": sum(1 for r in mm_rows if r.get("rejected")),
            "dpo_pairs_added": mm_dpo_added,
        },
        "text_teacher": {
            "total": sum(bt.values()),
            "valid": sum(bv.values()),
            "valid_json_rate": round(sum(bv.values()) / max(1, sum(bt.values())), 4),
            "buckets": {
                b: {
                    "total": bt[b],
                    "valid": bv[b],
                    "valid_rate": round(bv[b] / max(1, bt[b]), 4),
                    "agree": ba[b],
                    "agree_pct_of_valid": round(100.0 * ba[b] / max(1, bv[b]), 2),
                    "agree_pct_of_total": round(100.0 * ba[b] / max(1, bt[b]), 2),
                    "exact_agree": be[b],
                }
                for b in sorted(bt)
            },
            "dpo_pairs_added_by_bucket": dict(text_dpo_by_bucket),
            "elapsed_s": text_summary.get("elapsed_s"),
            "avg_tok_per_s": text_summary.get("avg_tok_per_s"),
            "peak_mlx_gb": text_summary.get("peak_mlx_gb"),
            "peak_rss_gb": text_summary.get("peak_rss_gb"),
        },
        "final_datasets": {
            "train_base": len(train_rows),
            "mm_sft_added_3x": mm_added,
            "pixel11_hard_unique": hard_unique,
            "pixel11_hard_added_5x": hard_added,
            "dynamic_agreed_added_1x": dyn_added,
            "train_final_total": len(train_final),
            "unique_apps_train_final": len(unique_apps),
            "valid_untouched_count": len(valid_rows),
            "dpo_base": len(dpo_rows),
            "dpo_mm_added": mm_dpo_added,
            "dpo_text_added": text_dpo_added,
            "dpo_final_total": len(dpo_final),
        },
        "pixel11_hard_trace_corrections": [
            {
                "id": r["id"],
                "goal": r.get("goal"),
                "failed_on_device": r.get("ref_action"),
                "teacher_chosen": r.get("teacher_action"),
                "dpo_rejected": r.get("rejected"),
                "valid": r.get("valid"),
            }
            for r in text_rows
            if r.get("bucket") == "pixel11_hard_trace"
        ],
    }

    REPORT_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
