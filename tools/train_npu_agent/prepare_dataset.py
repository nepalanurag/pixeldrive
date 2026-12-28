#!/usr/bin/env python3
"""Prepare PixelDrive SFT, Offline GRPO, and Apple Silicon MLX LoRA datasets.

Ingests:
  1. Live PixelDrive `train_step` JSONL traces (from `tools/pd_offline_eval.py --pull-traces`).
  2. Curated golden fixtures (`eval_suite/golden_tasks.jsonl`).
  3. Streamed public AndroidControl / edge-case JSONL exports (`import_android_control.py`).

Outputs under `<out_dir>`:
  - `sft_train.jsonl`        (chat-format messages for Stage 1 bf16 LoRA SFT)
  - `grpo_hard.jsonl`        (curated hard steps + confusable siblings for Stage 2 GRPO)
  - `val.jsonl`              (held-out evaluation split, leak-free before upsampling)
  - `mlx/train.jsonl`        (pure `{"messages": [...]}` for `mlx_lm.lora`)
  - `mlx/valid.jsonl`        (pure `{"messages": [...]}` held-out split for `mlx_lm.lora`)
  - `mlx/test.jsonl`         (copy of `valid.jsonl` for `mlx_lm.lora --test`)
  - `mlx/eval_manifest.jsonl`(held-out rows with full `expected` reward rubric for `train_mlx_local.py`)
"""

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

SYSTEM_PROMPT = (
    "Android screen agent. Reply with one JSON object only.\n"
    "Given Goal, ActiveContext, Tip, App, Screen, Text, Incident, Keyboard, Focused, Elements, and History, "
    "pick ONE minimal zero-whitespace JSON action with \"action\" first."
)

# Deliberately exclude `done` from upsampling to prevent premature termination bias.
SPARSE_ACTIONS = {"type", "back", "home", "scroll", "ask", "answer"}
GRPO_HARD_CATEGORIES = {"hard_negative", "termination", "ui_drift", "loop_recovery", "safety_ask", "pre_done_tap"}


def format_user_prompt(row: Dict[str, Any]) -> str:
    lines = [f"Goal: {row['goal']}"]
    if row.get("activeContext"):
        lines.append(f"ActiveContext: {row['activeContext']}")
    if row.get("appTip"):
        lines.append(f"Tip: {row['appTip']}")
    app = row.get("app") or row.get("foregroundPkg") or "none"
    lines.append(f"App: {app}")
    if row.get("screenTitle"):
        lines.append(f"Screen: {row['screenTitle']}")
    if row.get("visibleText"):
        lines.append(f"Text: {row['visibleText']}")
    if row.get("incident"):
        lines.append(f"Incident: {row['incident']}")
    lines.append(f"Keyboard: {'visible' if row.get('keyboardVisible') else 'hidden'}")
    lines.append(f"Focused: {row.get('focusedElement') or 'none'}")
    lines.append("Elements:")
    elems = row.get("elements") or []
    if not elems:
        lines.append("none")
    else:
        for el in elems:
            tags = [el.get("kind", "tap")]
            if el.get("kind") == "switch" and el.get("checked") is not None:
                tags.append(f"checked={str(el['checked']).lower()}")
            if el.get("selected") is not None:
                tags.append(f"selected={str(el['selected']).lower()}")
            if el.get("zone"):
                tags.append(str(el["zone"]))
            lines.append(f"{el['i']}: {el['label']} [{', '.join(tags)}]")
    lines.append("History:")
    hist = row.get("history") or []
    if not hist:
        lines.append("none")
    else:
        lines.extend(hist[-3:])
    return "\n".join(lines)


def canonical_action_str(raw_action: Any) -> str:
    if isinstance(raw_action, str):
        obj = json.loads(raw_action)
    elif isinstance(raw_action, dict):
        obj = raw_action
    else:
        raise ValueError("Unsupported action type")
    # Minimal zero-whitespace JSON with "action" key first.
    ordered = {"action": obj["action"]}
    for k, v in obj.items():
        if k == "action" or v is None or v == "" or (k == "submit" and v is False):
            continue
        ordered[k] = v
    return json.dumps(ordered, separators=(",", ":"), ensure_ascii=False)


def build_expected_rubric(row: Dict[str, Any], act_obj: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(row.get("expected"), dict):
        return row["expected"]
    return {
        "action": act_obj["action"],
        "valid_indices": [act_obj["index"]] if "index" in act_obj else [],
        "text": act_obj.get("text", ""),
        "submit": act_obj.get("submit"),
        "direction": act_obj.get("direction", ""),
    }


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            out.append(json.loads(ln))
        except Exception:
            continue
    return out


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows):5d} rows -> {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", type=Path, required=True, help="Primary input JSONL files")
    ap.add_argument(
        "--personal-inputs",
        nargs="*",
        type=Path,
        default=[],
        help="Optional high-priority Pixel 11 / edge-case JSONL files upsampled in train split",
    )
    ap.add_argument("--pixeldrive-eval-inputs", nargs="*", type=Path, default=[], help="Dedicated PixelDrive-only held-out eval files (never placed in train, written to mlx/eval_pixeldrive.jsonl)")
    ap.add_argument("--personal-upsample", type=int, default=4, help="Upsample factor for --personal-inputs in train")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    ap.add_argument(
        "--mlx-out-dir",
        type=Path,
        default=None,
        help="Optional MLX chat dataset output directory (defaults to <out-dir>/mlx)",
    )
    ap.add_argument("--sparse-upsample", type=int, default=2, help="Upsample factor for rare actions (type/back/scroll/ask)")
    ap.add_argument("--val-ratio", type=float, default=0.15, help="Validation split fraction (applied before upsampling)")
    ap.add_argument("--max-val", type=int, default=64, help="Cap held-out validation size for fast M4 eval")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    unique_records: List[Dict[str, Any]] = []
    grpo_hard: List[Dict[str, Any]] = []
    seen_keys: set[Tuple[str, str]] = set()

    pd_eval_manifest: List[Dict[str, Any]] = []
    for src in args.pixeldrive_eval_inputs:
        for idx, row in enumerate(load_jsonl(src)):
            raw_act = row.get("action") or row.get("reference_action")
            if not raw_act or not row.get("goal"):
                continue
            try:
                act_str = canonical_action_str(raw_act)
                act_obj = json.loads(act_str)
            except Exception:
                continue
            user_prompt = format_user_prompt(row)
            dedup_key = (user_prompt, act_str)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            pd_eval_manifest.append({
                "id": str(row.get("id") or f"{src.stem}_{idx}"),
                "category": str(row.get("category") or row.get("event") or "pixeldrive"),
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "reference_action": act_str,
                "expected": build_expected_rubric(row, act_obj),
            })

    source_specs: List[Tuple[Path, bool]] = [(p, False) for p in args.inputs] + [(p, True) for p in args.personal_inputs]

    for src, is_personal in source_specs:
        for idx, row in enumerate(load_jsonl(src)):
            raw_act = row.get("action") or row.get("reference_action")
            if not raw_act or not row.get("goal"):
                continue
            if row.get("event") == "train_step" and not row.get("ok", True):
                continue
            try:
                act_str = canonical_action_str(raw_act)
                act_obj = json.loads(act_str)
            except Exception:
                continue

            user_prompt = format_user_prompt(row)
            dedup_key = (user_prompt, act_str)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            expected = build_expected_rubric(row, act_obj)
            prompt_messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
            sft_item = {
                "messages": prompt_messages + [{"role": "assistant", "content": act_str}],
                "action_type": act_obj["action"],
                "source": src.name,
            }
            unique_records.append({
                "id": str(row.get("id") or f"{src.stem}_{idx}"),
                "category": str(row.get("category") or row.get("event") or "general"),
                "is_personal": is_personal,
                "sft": sft_item,
                "prompt": prompt_messages,
                "reference_action": act_str,
                "expected": expected,
            })

            if row.get("category") in GRPO_HARD_CATEGORIES or len(row.get("elements") or []) >= 4:
                grpo_hard.append({
                    "prompt": prompt_messages,
                    "expected": expected,
                })

    # Split BEFORE any upsampling so validation has zero leakage from train.
    rng.shuffle(unique_records)
    val_n = max(1, int(round(len(unique_records) * args.val_ratio))) if len(unique_records) >= 5 else 0
    val_n = min(val_n, args.max_val)
    val_records = unique_records[:val_n]
    train_records = unique_records[val_n:]

    train_sft: List[Dict[str, Any]] = []
    for rec in train_records:
        repeat = args.personal_upsample if rec["is_personal"] else 1
        if rec["sft"]["action_type"] in SPARSE_ACTIONS:
            repeat = max(repeat, args.sparse_upsample)
        for _ in range(max(1, repeat)):
            train_sft.append(rec["sft"])
    rng.shuffle(train_sft)

    val_sft = [rec["sft"] for rec in val_records]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_dir / "sft_train.jsonl", train_sft)
    write_jsonl(args.out_dir / "val.jsonl", val_sft)
    write_jsonl(args.out_dir / "grpo_hard.jsonl", grpo_hard)

    mlx_dir = args.mlx_out_dir or (args.out_dir / "mlx")
    mlx_train = [{"messages": r["messages"]} for r in train_sft]
    mlx_valid = [{"messages": r["messages"]} for r in val_sft]
    eval_manifest = [
        {
            "id": rec["id"],
            "category": rec["category"],
            "prompt": rec["prompt"],
            "reference_action": rec["reference_action"],
            "expected": rec["expected"],
        }
        for rec in (val_records if val_records else unique_records)
    ]
    write_jsonl(mlx_dir / "train.jsonl", mlx_train)
    write_jsonl(mlx_dir / "valid.jsonl", mlx_valid)
    write_jsonl(mlx_dir / "test.jsonl", mlx_valid)
    write_jsonl(mlx_dir / "eval_manifest.jsonl", eval_manifest)
    if pd_eval_manifest:
        write_jsonl(mlx_dir / "eval_pixeldrive.jsonl", pd_eval_manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
