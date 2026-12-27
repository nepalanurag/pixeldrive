#!/usr/bin/env python3
"""Prepare PixelDrive SFT + Offline GRPO datasets in exact NpuAgentPrompt JSON format.

Ingests:
  1. Live PixelDrive `train_step` JSONL traces (from `tools/pd_offline_eval.py --pull-traces`).
  2. Curated golden fixtures (`eval_suite/golden_tasks.jsonl`).
  3. Optional AndroidControl / GUI-Odyssey JSONL exports (normalized to PixelDrive schema).

Outputs:
  - `<out_dir>/sft_train.jsonl`  (chat-format messages for Stage 1 bf16 LoRA SFT)
  - `<out_dir>/grpo_hard.jsonl`  (curated hard steps + confusable siblings for Stage 2 GRPO)
  - `<out_dir>/val.jsonl`        (held-out evaluation split)
"""

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List

SYSTEM_PROMPT = (
    "Android screen agent. Reply with one JSON object only.\n"
    "Given Goal, ActiveContext, Tip, App, Screen, Text, Incident, Keyboard, Focused, Elements, and History, "
    "pick ONE minimal zero-whitespace JSON action with \"action\" first."
)

SPARSE_ACTIONS = {"done", "back", "home", "scroll", "ask", "answer"}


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", type=Path, required=True, help="Input JSONL files")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    ap.add_argument("--sparse-upsample", type=int, default=2, help="Upsample factor for rare actions (done/back/scroll)")
    ap.add_argument("--val-ratio", type=float, default=0.1, help="Validation split fraction")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    examples: List[Dict[str, Any]] = []
    grpo_hard: List[Dict[str, Any]] = []

    for src in args.inputs:
        for row in load_jsonl(src):
            raw_act = row.get("action") or row.get("reference_action")
            if not raw_act or not row.get("goal"):
                continue
            # Skip failed steps from SFT unless explicitly labeled with reference_action.
            if row.get("event") == "train_step" and not row.get("ok", True):
                continue
            try:
                act_str = canonical_action_str(raw_act)
                act_obj = json.loads(act_str)
            except Exception:
                continue

            user_prompt = format_user_prompt(row)
            sft_item = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": act_str},
                ],
                "action_type": act_obj["action"],
                "source": src.name,
            }
            examples.append(sft_item)
            if act_obj["action"] in SPARSE_ACTIONS:
                for _ in range(max(0, args.sparse_upsample - 1)):
                    examples.append(sft_item)

            # Include hard negatives / termination / ui_drift / multi-element screens in GRPO pool.
            if row.get("category") in {"hard_negative", "termination", "ui_drift"} or len(row.get("elements") or []) >= 4:
                grpo_hard.append({
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    "expected": row.get("expected") or {
                        "action": act_obj["action"],
                        "valid_indices": [act_obj["index"]] if "index" in act_obj else [],
                        "text": act_obj.get("text", ""),
                        "submit": act_obj.get("submit"),
                        "direction": act_obj.get("direction", ""),
                    },
                })

    rng.shuffle(examples)
    val_n = max(1, int(len(examples) * args.val_ratio)) if len(examples) >= 5 else 0
    val_set = examples[:val_n]
    train_set = examples[val_n:]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in [("sft_train.jsonl", train_set), ("val.jsonl", val_set), ("grpo_hard.jsonl", grpo_hard)]:
        out_path = args.out_dir / name
        with out_path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {len(rows):5d} rows -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
