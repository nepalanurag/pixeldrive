#!/usr/bin/env python3
"""Resumable Gemma 4 E4B thinking teacher for distill_v3 (reuses distill_gemma4_e4b_text helpers).

Runs mlx-community/gemma-4-e4b-it-4bit with enable_thinking=True passed directly, max_tokens=640,
brief 2-3 sentence thinking guidance, mx.clear_cache() every 25 rows, and strict element/label +
expected_rule verification.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from distill_gemma4_e4b_text import (
    actions_agree,
    compact_json,
    extract_json_object,
    parse_valid_elements,
    strip_thinking,
    validate_action,
)

DEFAULT_MODEL = "mlx-community/gemma-4-e4b-it-4bit"
DEFAULT_QUEUE = SCRIPT_DIR / "data" / "distill_v3" / "teacher_queue_v3.jsonl"
DEFAULT_OUT = SCRIPT_DIR / "data" / "distill_v3" / "gemma4_e4b_v3_verified.jsonl"
DEFAULT_SUMMARY = SCRIPT_DIR / "data" / "distill_v3" / "teacher_v3_summary.json"

TEACHER_SYSTEM_V3 = (
    "You are an expert Android UI-control teacher deciding the single best next action for an "
    "on-device mobile agent. Read Goal, App, Screen, Text, Keyboard, Focused, Elements, and History.\n"
    "Rules:\n"
    "1. Never repeat an unchanged action or tap a disabled button. After 2+ repeated unchanged steps, "
    "output {\"action\":\"ask\",\"text\":\"...\"} or {\"action\":\"back\"}.\n"
    "2. If on a wrong sub-page or dead-end/disabled form, output {\"action\":\"back\"}.\n"
    "3. If a switch already matches the requested state (on/off) or search shows 'No results found', "
    "output {\"action\":\"done\",\"text\":\"...\"}.\n"
    "4. If a search control is an unfocused [tap] icon (Keyboard: hidden), TAP it — NEVER type into it. "
    "If the field is [edit, focused] (Keyboard: visible), TYPE with \"submit\":true.\n"
    "5. For permission/promo popups, tap the dismiss/deny option ('Don't allow', 'Deny', 'Not now', 'Close', 'Skip').\n"
    "6. Every tap/long_press/type index MUST exist in Elements with matching label.\n"
    "7. Think in 2-3 very short sentences, then output ONLY ONE compact single-line JSON object."
)


def check_expected_rule(pred: dict[str, Any], rule: dict[str, Any]) -> bool:
    if not rule:
        return True
    act = str(pred.get("action", "")).lower()
    if rule.get("valid_actions") and act not in {a.lower() for a in rule["valid_actions"]}:
        return False
    if rule.get("forbidden_actions") and act in {a.lower() for a in rule["forbidden_actions"]}:
        return False
    if rule.get("forbidden_indices") and pred.get("index") in set(rule["forbidden_indices"]):
        return False
    if act in ("tap", "long_press", "type"):
        if rule.get("valid_indices") and pred.get("index") not in set(rule["valid_indices"]):
            return False
    if act == "type" and rule.get("require_submit") and pred.get("submit") is not True:
        return False
    return True


def run(args: argparse.Namespace) -> int:
    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    queue = [json.loads(ln) for ln in args.queue.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.max_rows > 0:
        queue = queue[: args.max_rows]

    done_ids: set[str] = set()
    if args.resume and args.out.is_file():
        for ln in args.out.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    done_ids.add(str(json.loads(ln)["id"]))
                except Exception:
                    pass
        print(f"[v3_teacher] Resuming: skipping {len(done_ids)} already-done rows", flush=True)

    print(f"[v3_teacher] Loading {args.model} (queue={len(queue)}, max_tokens={args.max_tokens})...", flush=True)
    t_load = time.monotonic()
    model, processor = load(args.model)
    config = load_config(args.model)
    print(f"[v3_teacher] Loaded in {time.monotonic() - t_load:.1f}s", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if (args.resume and args.out.is_file()) else "w"

    stats = Counter()
    b_total = Counter()
    b_valid = Counter()
    b_agree = Counter()
    b_rule_ok = Counter()
    gen_tokens = 0
    gen_sec = 0.0
    t_start = time.monotonic()

    with args.out.open(mode, encoding="utf-8") as fout:
        for i, item in enumerate(queue, start=1):
            rid = str(item["id"])
            if rid in done_ids:
                continue
            bucket = str(item["bucket"])
            prompt = str(item["prompt"]).strip()
            valid_els = parse_valid_elements(prompt, {})
            ref_action = item.get("expected_action")
            rej_action = item.get("rejected_action")
            rule = item.get("expected_rule") or {}

            formatted = apply_chat_template(
                processor,
                config,
                f"{TEACHER_SYSTEM_V3}\n\n{prompt}",
                num_images=0,
                enable_thinking=True,
            )

            ts = time.monotonic()
            try:
                gen = generate(
                    model,
                    processor,
                    formatted,
                    image=None,
                    max_tokens=args.max_tokens,
                    temperature=0.0,
                    verbose=False,
                )
                raw = gen.text if hasattr(gen, "text") else str(gen)
                gtok = getattr(gen, "generation_tokens", 0) or max(1, len(raw) // 4)
            except Exception as exc:
                raw = f"ERROR: {exc}"
                gtok = 0
                stats["errors"] += 1
            dt = time.monotonic() - ts
            gen_sec += dt
            gen_tokens += gtok

            pred_raw = extract_json_object(raw)
            pred_valid = validate_action(pred_raw, valid_els, require_label_match=True) if pred_raw else None

            b_total[bucket] += 1
            stats["total"] += 1

            is_ac = bucket.startswith("ac_")
            agree = False
            exact_agree = False
            rule_ok = False
            if pred_valid is not None:
                b_valid[bucket] += 1
                stats["valid"] += 1
                agree, exact_agree = actions_agree(pred_valid, ref_action)
                if agree:
                    b_agree[bucket] += 1
                    stats["agree"] += 1
                rule_ok = True if is_ac else check_expected_rule(pred_valid, rule)
                if rule_ok:
                    b_rule_ok[bucket] += 1
                    stats["rule_ok"] += 1
            else:
                stats["invalid"] += 1

            rec = {
                "id": rid,
                "bucket": bucket,
                "app": item.get("app"),
                "goal": item.get("goal"),
                "prompt": prompt,
                "valid": pred_valid is not None,
                "rule_ok": rule_ok,
                "agrees": agree,
                "exact_agrees": exact_agree,
                "teacher_action": compact_json(pred_valid) if pred_valid else None,
                "ref_action": compact_json(ref_action) if ref_action else None,
                "rejected_action": compact_json(rej_action) if (rej_action and pred_valid and rule_ok) else None,
                "raw_tail": "" if pred_valid else strip_thinking(raw)[:160],
                "latency_s": round(dt, 2),
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

            if i % 25 == 0 or i == len(queue):
                fout.flush()
                mx.clear_cache()
                el = time.monotonic() - t_start
                tps = gen_tokens / gen_sec if gen_sec > 0 else 0.0
                print(
                    f"  [{i}/{len(queue)}] {bucket}:{rid} | valid={stats['valid']}/{stats['total']} "
                    f"rule_ok={stats['rule_ok']}/{stats['valid']} agree={stats['agree']} | "
                    f"elapsed={el:.0f}s tps={tps:.1f}",
                    flush=True,
                )

        fout.flush()

    elapsed = time.monotonic() - t_start
    summary = {
        "model": args.model,
        "elapsed_s": round(elapsed, 1),
        "total_gen_tokens": gen_tokens,
        "avg_tok_per_s": round(gen_tokens / gen_sec if gen_sec > 0 else 0.0, 2),
        "peak_mlx_gb": round(mx.get_peak_memory() / 1e9, 2),
        "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2),
        "totals": dict(stats),
        "buckets": {
            b: {
                "total": b_total[b],
                "valid": b_valid[b],
                "valid_rate": round(b_valid[b] / max(1, b_total[b]), 4),
                "rule_ok": b_rule_ok[b],
                "rule_ok_rate_of_valid": round(b_rule_ok[b] / max(1, b_valid[b]), 4),
                "agree": b_agree[b],
                "agree_rate_of_valid": round(b_agree[b] / max(1, b_valid[b]), 4),
            }
            for b in sorted(b_total)
        },
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nSUMMARY:", json.dumps(summary, indent=2), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--summary-out", type=Path, default=DEFAULT_SUMMARY)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=640)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
