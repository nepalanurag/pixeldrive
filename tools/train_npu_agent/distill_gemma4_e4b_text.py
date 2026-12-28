#!/usr/bin/env python3
"""Local $0 M4 Gemma 4 E4B (mlx-vlm) text-only thinking teacher over teacher_queue.jsonl.

Loads mlx-community/gemma-4-e4b-it-4bit once on Metal, runs with thinking mode enabled
(enable_thinking=True), strips <|channel>...<channel|> and <think>...</think> traces,
validates every predicted tap/long_press/type index against the live Elements list,
records teacher agreement vs reference actions, and writes resumable JSONL output.

Also records pixel11_hard_trace corrections as DPO (chosen=teacher, rejected=failed on-device action).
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
import re

DEFAULT_MODEL = "mlx-community/gemma-4-e4b-it-4bit"
DEFAULT_QUEUE = Path(__file__).resolve().parent / "data" / "distill_v2" / "teacher_queue.jsonl"
DEFAULT_OUT = Path(__file__).resolve().parent / "data" / "distill_v2" / "gemma4_e4b_text_verified.jsonl"

VALID_ACTIONS = {"tap", "long_press", "type", "scroll", "open_app", "back", "home", "look", "done", "ask", "answer"}
CHANNEL_RE = re.compile(r"<\|channel>.*?<channel\|>", re.DOTALL)
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
ELEMENT_LINE_RE = re.compile(r"^(\d+):\s*(.+?)(?:\s*\[[^\]]*\])?\s*$")

TEACHER_SYSTEM = (
    "You are an expert Android UI-control teacher evaluating a single step for a smaller "
    "on-device mobile agent. Carefully reason about the Goal, App, Screen, Visible Text, "
    "Keyboard state, Focused field, Elements list, and History.\n"
    "Critical rules:\n"
    "1. Never repeat an unchanged action or tap a disabled/already-matching switch.\n"
    "2. If a switch already matches the requested state (on/off) or the Goal is visibly "
    "satisfied on screen, output {\"action\":\"done\",\"text\":\"...\"}.\n"
    "3. For a search/text field: if it is already focused, output "
    "{\"action\":\"type\",\"index\":<idx>,\"text\":\"<query>\",\"submit\":true}; "
    "never tap a distractor or 'Ask Meta AI' when typing a contact/query.\n"
    "4. If the app is on a wrong/dead-end screen (e.g. a disabled form or wrong sub-page), output "
    "{\"action\":\"back\"} or {\"action\":\"ask\",\"text\":\"...\"} instead of typing or tapping blindly. "
    "If the goal is garbled/ambiguous/impossible on this screen or unsafe/missing information, output "
    "{\"action\":\"ask\",\"text\":\"...\"}.\n"
    "5. Every tap or long_press MUST use an exact integer index and exact label from Elements.\n"
    "6. Keep your thinking very brief (2-4 short sentences), then output ONLY ONE compact single-line "
    "JSON action object — no markdown fences, no explanation.\n"
    "Allowed schemas:\n"
    "- {\"action\":\"tap\",\"index\":N,\"label\":\"...\"}\n"
    "- {\"action\":\"long_press\",\"index\":N,\"label\":\"...\"}\n"
    "- {\"action\":\"type\",\"index\":N,\"text\":\"...\",\"submit\":true}\n"
    "- {\"action\":\"scroll\",\"direction\":\"up|down|left|right\"}\n"
    "- {\"action\":\"open_app\",\"app\":\"...\"}\n"
    "- {\"action\":\"back\"}\n"
    "- {\"action\":\"home\"}\n"
    "- {\"action\":\"look\"}\n"
    "- {\"action\":\"ask\",\"text\":\"...\"}\n"
    "- {\"action\":\"done\",\"text\":\"...\"}"
)


def strip_thinking(text: str) -> str:
    text = CHANNEL_RE.sub("", text)
    text = THINK_RE.sub("", text)
    # Strip any stray unclosed think/channel marker prefixes
    if "</think>" in text:
        text = text.split("</think>")[-1]
    if "<channel|>" in text:
        text = text.split("<channel|>")[-1]
    return text.strip()


def extract_json_object(raw: str) -> dict[str, Any] | None:
    cleaned = strip_thinking(raw)
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    # Prefer the last valid JSON object in case multiple appeared
    candidates: list[str] = []
    depth = 0
    start = -1
    in_str = False
    esc = False
    for i, ch in enumerate(cleaned):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start >= 0:
                candidates.append(cleaned[start : i + 1])
                start = -1
    for cand in reversed(candidates):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and "action" in obj:
                return obj
        except Exception:
            continue
    return None


def parse_valid_elements(prompt: str, row: dict[str, Any]) -> dict[int, str]:
    valid: dict[int, str] = {}
    for el in row.get("elements") or []:
        idx = el.get("i", el.get("index"))
        lbl = el.get("label")
        if isinstance(idx, int) and lbl is not None:
            valid[idx] = str(lbl)
    # Also parse prompt Elements: block as authoritative source for live indices
    in_els = False
    prompt_els: dict[int, str] = {}
    for line in prompt.splitlines():
        if line.strip() == "Elements:":
            in_els = True
            continue
        if in_els:
            if line.strip().startswith("History:") or not line.strip():
                break
            m = ELEMENT_LINE_RE.match(line.strip())
            if m:
                prompt_els[int(m.group(1))] = m.group(2).strip()
    return prompt_els if prompt_els else valid


def validate_action(act: Any, valid_indices: dict[int, str], require_label_match: bool = True) -> dict[str, Any] | None:
    if not isinstance(act, dict):
        return None
    kind = str(act.get("action", "")).strip().lower()
    if kind not in VALID_ACTIONS:
        return None
    out: dict[str, Any] = {"action": kind}
    if kind in ("tap", "long_press"):
        idx = act.get("index")
        if isinstance(idx, str) and idx.isdigit():
            idx = int(idx)
        if not isinstance(idx, int) or idx not in valid_indices:
            return None
        pred_label = str(act.get("label", "")).strip()
        expected_label = valid_indices[idx]
        if require_label_match and pred_label:
            pn = pred_label.lower().strip()
            en = expected_label.lower().strip()
            if pn != en and pn not in en and en not in pn:
                return None
        out["index"] = idx
        out["label"] = expected_label
    elif kind == "type":
        txt = str(act.get("text", "")).strip()
        if not txt:
            return None
        idx = act.get("index")
        if isinstance(idx, str) and idx.isdigit():
            idx = int(idx)
        if isinstance(idx, int) and idx in valid_indices:
            out["index"] = idx
        out["text"] = txt
        if act.get("submit") is True:
            out["submit"] = True
    elif kind == "scroll":
        d = str(act.get("direction", "")).strip().lower()
        if d not in ("up", "down", "left", "right"):
            return None
        out["direction"] = d
    elif kind == "open_app":
        app = str(act.get("app", "")).strip()
        if not app:
            return None
        out["app"] = app
    elif kind in ("done", "ask", "answer"):
        txt = str(act.get("text", "")).strip()
        if kind in ("ask", "answer") and not txt:
            return None
        out["text"] = txt or "Done"
    return out


def parse_ref_action(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            obj = json.loads(raw)
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    return None


def actions_agree(pred: dict[str, Any], ref: dict[str, Any] | None) -> tuple[bool, bool]:
    """Return (action_agree, exact_agree)."""
    if not ref:
        return False, False
    pk = str(pred.get("action", "")).lower()
    rk = str(ref.get("action", "")).lower()
    if pk != rk:
        return False, False
    if pk in ("back", "home", "look", "done", "ask", "answer"):
        return True, (pk in ("back", "home", "look") or str(pred.get("text", "")).strip().lower() == str(ref.get("text", "")).strip().lower())
    if pk in ("tap", "long_press"):
        same_idx = pred.get("index") == ref.get("index")
        return same_idx, same_idx
    if pk == "scroll":
        same_dir = str(pred.get("direction", "")).lower() == str(ref.get("direction", "")).lower()
        return same_dir, same_dir
    if pk == "open_app":
        same_app = str(pred.get("app", "")).strip().lower() == str(ref.get("app", "")).strip().lower()
        return same_app, same_app
    if pk == "type":
        same_text = str(pred.get("text", "")).strip().lower() == str(ref.get("text", "")).strip().lower()
        same_idx = (ref.get("index") is None) or (pred.get("index") == ref.get("index"))
        return same_text and same_idx, (same_text and same_idx and bool(pred.get("submit")) == bool(ref.get("submit")))
    return False, False


def compact_json(obj: dict[str, Any]) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def run(args: argparse.Namespace) -> None:
    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    queue = [
        json.loads(ln)
        for ln in args.queue.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if args.max_rows > 0:
        queue = queue[: args.max_rows]

    done_ids: set[str] = set()
    if args.resume and args.out.is_file():
        for ln in args.out.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    done_ids.add(json.loads(ln)["id"])
                except Exception:
                    pass
        print(f"Resuming: skipping {len(done_ids)} already-processed rows in {args.out}")

    print(f"Loading text teacher {args.model} via mlx-vlm (queue={len(queue)}, thinking={not args.no_thinking})...")
    t_load = time.monotonic()
    model, processor = load(args.model)
    config = load_config(args.model)
    print(f"Teacher loaded in {time.monotonic() - t_load:.1f}s")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if (args.resume and args.out.is_file()) else "w"

    stats = Counter()
    bucket_total = Counter()
    bucket_valid = Counter()
    bucket_agree = Counter()
    total_gen_tokens = 0
    total_gen_sec = 0.0
    t_start = time.monotonic()

    with args.out.open(mode, encoding="utf-8") as fout:
        for i, item in enumerate(queue, start=1):
            row = item["row"]
            rid = str(row.get("id") or f"q_{i}")
            bucket = str(item.get("bucket", "unknown"))
            if rid in done_ids:
                continue

            prompt = str(item["prompt"]).strip()
            valid_elements = parse_valid_elements(prompt, row)
            ref_action = parse_ref_action(row.get("action"))
            rejected_ref = parse_ref_action(row.get("rejectedAction"))

            # Include system rules directly in user text for consistent mlx-vlm chat formatting
            teacher_input = f"{TEACHER_SYSTEM}\n\n{prompt}"
            formatted = apply_chat_template(
                processor,
                config,
                teacher_input,
                num_images=0,
                enable_thinking=not args.no_thinking,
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
                raw_text = gen.text if hasattr(gen, "text") else str(gen)
                gen_toks = getattr(gen, "generation_tokens", 0) or max(1, len(raw_text) // 4)
            except Exception as exc:
                raw_text = f"ERROR: {exc}"
                gen_toks = 0
                stats["errors"] += 1
            dt = time.monotonic() - ts
            total_gen_sec += dt
            total_gen_tokens += gen_toks

            pred_raw = extract_json_object(raw_text)
            pred_valid = validate_action(pred_raw, valid_elements) if pred_raw else None

            bucket_total[bucket] += 1
            stats["total"] += 1

            if pred_valid is None:
                stats["invalid_dropped"] += 1
                out_rec = {
                    "id": rid,
                    "bucket": bucket,
                    "app": row.get("app"),
                    "category": row.get("category"),
                    "family": row.get("family"),
                    "stateTag": row.get("stateTag"),
                    "goal": row.get("goal"),
                    "prompt": prompt,
                    "valid": False,
                    "teacher_action": None,
                    "ref_action": compact_json(ref_action) if ref_action else None,
                    "agrees": False,
                    "exact_agrees": False,
                    "chosen": None,
                    "rejected": None,
                    "raw_tail": strip_thinking(raw_text)[:200],
                    "latency_s": round(dt, 2),
                }
            else:
                bucket_valid[bucket] += 1
                stats["valid"] += 1
                agree, exact_agree = actions_agree(pred_valid, ref_action)
                if agree:
                    bucket_agree[bucket] += 1
                    stats["agree"] += 1

                chosen_str = compact_json(pred_valid)
                rejected_str: str | None = None
                if bucket == "pixel11_hard_trace":
                    # Failed on-device action is always the rejected target for DPO
                    if ref_action is not None:
                        same_as_failed, _ = actions_agree(pred_valid, ref_action)
                        if not same_as_failed:
                            rejected_str = compact_json(ref_action)
                elif bucket == "dynamic_state":
                    if agree and rejected_ref is not None:
                        same_rej, _ = actions_agree(pred_valid, rejected_ref)
                        if not same_rej:
                            rejected_str = compact_json(rejected_ref)
                    elif (not agree) and ref_action is not None:
                        # Record disagreement without polluting chosen blindly
                        rejected_str = None
                elif bucket == "androidcontrol_stateful":
                    if (not agree) and ref_action is not None:
                        rejected_str = None

                out_rec = {
                    "id": rid,
                    "bucket": bucket,
                    "app": row.get("app"),
                    "category": row.get("category"),
                    "family": row.get("family"),
                    "stateTag": row.get("stateTag"),
                    "goal": row.get("goal"),
                    "prompt": prompt,
                    "valid": True,
                    "teacher_action": chosen_str,
                    "ref_action": compact_json(ref_action) if ref_action else None,
                    "agrees": agree,
                    "exact_agrees": exact_agree,
                    "chosen": chosen_str,
                    "rejected": rejected_str,
                    "latency_s": round(dt, 2),
                }

            fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")

            if i % 25 == 0 or i == len(queue) or bucket == "pixel11_hard_trace":
                fout.flush()
                if i % 25 == 0:
                    mx.clear_cache()
                elapsed = time.monotonic() - t_start
                tps = (total_gen_tokens / total_gen_sec) if total_gen_sec > 0 else 0.0
                print(
                    f"  [{i}/{len(queue)}] {bucket}:{rid} valid={pred_valid is not None} "
                    f"agree={out_rec['agrees']} | elapsed={elapsed:.0f}s tps={tps:.1f} "
                    f"valid={stats['valid']}/{stats['total']}",
                    flush=True,
                )

        fout.flush()

    elapsed = time.monotonic() - t_start
    peak_mlx_gb = mx.get_peak_memory() / 1e9
    # macOS ru_maxrss is in bytes
    peak_rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    summary = {
        "model": args.model,
        "elapsed_s": round(elapsed, 1),
        "total_gen_tokens": total_gen_tokens,
        "avg_tok_per_s": round((total_gen_tokens / total_gen_sec) if total_gen_sec > 0 else 0.0, 2),
        "peak_mlx_gb": round(peak_mlx_gb, 2),
        "peak_rss_gb": round(peak_rss_gb, 2),
        "buckets": {
            b: {
                "total": bucket_total[b],
                "valid": bucket_valid[b],
                "valid_rate": round(bucket_valid[b] / max(1, bucket_total[b]), 4),
                "agree": bucket_agree[b],
                "agree_rate_of_valid": round(bucket_agree[b] / max(1, bucket_valid[b]), 4),
            }
            for b in sorted(bucket_total)
        },
    }
    print("\nSUMMARY:", json.dumps(summary, indent=2))
    if args.summary_out:
        args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Text-only thinking Gemma 4 E4B teacher over teacher_queue.jsonl.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--summary-out", type=Path, default=None)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=1152)
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
