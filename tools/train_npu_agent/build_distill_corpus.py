#!/usr/bin/env python3
"""Assemble the unified TpuRouter.kt-exact v2 distillation corpus (SFT + DPO + teacher queue).

Combines:
- 20,000 real multi-app AndroidControl steps (`android_control_20k_tpu.jsonl`, 1,333 apps)
- 127 contrastive dynamic-state rows (`dynamic_states_sft.jsonl`, upsampled 4x in SFT + DPO pairs)
- 329 PixelDrive synthetic rows (`pixeldrive_synth.jsonl`, normalized to `bot` zone)
- 54 PixelDrive edge-case rows (`pixeldrive_edge_cases.jsonl`, upsampled 3x)
- 16 real verified Pixel 11 device trace steps (`device_traces_sft.jsonl`, upsampled 5x)
- 5 real Pixel 11 hard/loop failure traces (`device_traces_hard_review.jsonl`) -> teacher review queue

Writes chat-formatted (`messages`) JSONL files ready for MLX LoRA / Gemma 4 E4B distillation:
  tools/train_npu_agent/data/distill_v2/
    - train.jsonl       (chat SFT train split)
    - valid.jsonl       (chat SFT validation split, stratified across real apps + dynamic states)
    - dpo_pairs.jsonl   (contrastive chosen/rejected pairs for dynamic states + loops)
    - teacher_queue.jsonl (hard/dynamic/failure rows for Gemma 4 E4B --enable-thinking verification)
    - stats.json
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List


SYSTEM_PROMPT = (
    "You are PixelDrive, an offline Android screen-control agent. "
    "Given the current Goal, App, Screen, Visible Text, Keyboard state, Elements list, and History, "
    "output ONLY one compact JSON object for the single best next action: "
    "tap (with index and label), long_press (with index and label), type (with index, text, submit), "
    "scroll (direction), back, home, open_app (app), ask (text), or done (text). "
    "Never repeat an unchanged action, never toggle an already-matching switch, and emit done once the goal is visibly satisfied."
)


def _norm_zone(z: str) -> str:
    return "bot" if z == "bottom" else z


def format_tpu_user_prompt(row: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append(f"Goal: {row.get('goal', '').strip()}")
    lines.append(f"App: {row.get('app') or 'none'}")
    if row.get("screenTitle"):
        lines.append(f"Screen: {row['screenTitle']}")
    if row.get("visibleText"):
        lines.append(f"Text: {str(row['visibleText'])[:260]}")
    if row.get("incident"):
        lines.append(f"Incident: {row['incident']}")
    kb = "visible" if row.get("keyboardVisible") else "hidden"
    lines.append(f"Keyboard: {kb}")
    if row.get("focusedElement"):
        lines.append(f"Focused: {row['focusedElement']}")

    lines.append("Elements:")
    for el in (row.get("elements") or [])[:35]:
        idx = el.get("i")
        lbl = str(el.get("label") or "").strip()
        kind = el.get("kind") or "tap"
        zone = _norm_zone(str(el.get("zone") or "mid"))
        meta = [kind]
        if "checked" in el and el["checked"] is not None:
            meta.append(f"checked={str(bool(el['checked'])).lower()}")
        if el.get("selected"):
            meta.append("selected=true")
        meta.append(zone)
        lines.append(f"{idx}: {lbl} [{', '.join(meta)}]")

    hist = row.get("history") or []
    if hist:
        lines.append("History:")
        for h in hist[-4:]:
            lines.append(str(h))

    return "\n".join(lines)


def to_chat_record(row: Dict[str, Any]) -> Dict[str, Any]:
    prompt = format_tpu_user_prompt(row)
    action_json = json.dumps(row["action"], separators=(",", ":"), ensure_ascii=False)
    return {
        "id": row.get("id", ""),
        "source": row.get("category", "unknown"),
        "app": row.get("app") or "none",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": action_json},
        ],
    }


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out: List[Dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("tools/train_npu_agent/data"))
    ap.add_argument("--out-dir", type=Path, default=Path("tools/train_npu_agent/data/distill_v2"))
    ap.add_argument("--val-size", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    d = args.data_dir

    ac_rows = _load_jsonl(d / "android_control_20k_tpu.jsonl")
    dyn_rows = _load_jsonl(d / "dynamic_states_sft.jsonl")
    synth_rows = _load_jsonl(d / "pixeldrive_synth.jsonl")
    edge_rows = _load_jsonl(d / "pixeldrive_edge_cases.jsonl")
    p11_sft_rows = _load_jsonl(d / "pixel11_captures/device_traces_sft.jsonl")
    p11_hard_rows = _load_jsonl(d / "pixel11_captures/device_traces_hard_review.jsonl")

    # Split a clean stratified validation set BEFORE upsampling so there is zero leakage.
    rng.shuffle(ac_rows)
    rng.shuffle(dyn_rows)
    rng.shuffle(synth_rows)
    rng.shuffle(edge_rows)

    val_ac = ac_rows[: min(340, len(ac_rows) // 20)]
    train_ac = ac_rows[len(val_ac):]

    val_dyn = dyn_rows[: min(25, len(dyn_rows) // 5)]
    train_dyn = dyn_rows[len(val_dyn):]

    val_synth = synth_rows[: min(25, len(synth_rows) // 10)]
    train_synth = synth_rows[len(val_synth):]

    val_edge = edge_rows[: min(10, len(edge_rows) // 5)]
    train_edge = edge_rows[len(val_edge):]

    val_raw = val_ac + val_dyn + val_synth + val_edge
    train_raw = (
        train_ac
        + train_dyn * 4
        + train_synth * 2
        + train_edge * 3
        + p11_sft_rows * 5
    )
    rng.shuffle(train_raw)
    rng.shuffle(val_raw)

    train_chat = [to_chat_record(r) for r in train_raw]
    val_chat = [to_chat_record(r) for r in val_raw]

    # Build DPO contrastive pairs from all dynamic_states rows with rejectedAction
    dpo_pairs: List[Dict[str, Any]] = []
    for r in dyn_rows:
        rej = r.get("rejectedAction")
        if not rej:
            continue
        prompt = format_tpu_user_prompt(r)
        dpo_pairs.append({
            "id": r["id"],
            "family": r.get("family", ""),
            "stateTag": r.get("stateTag", ""),
            "prompt": prompt,
            "chosen": json.dumps(r["action"], separators=(",", ":"), ensure_ascii=False),
            "rejected": json.dumps(rej, separators=(",", ":"), ensure_ascii=False),
        })

    # Teacher verification queue for Gemma 4 E4B (--enable-thinking):
    # All 5 Pixel 11 hard/loop traces + all 127 dynamic state rows + 500 diverse hard AndroidControl rows
    teacher_queue: List[Dict[str, Any]] = []
    for r in p11_hard_rows:
        teacher_queue.append({"bucket": "pixel11_hard_trace", "prompt": format_tpu_user_prompt(r), "row": r})
    for r in dyn_rows:
        teacher_queue.append({"bucket": "dynamic_state", "prompt": format_tpu_user_prompt(r), "row": r})
    # Pick 500 multi-step AndroidControl rows with history (harder stateful steps)
    ac_stateful = [r for r in train_ac if len(r.get("history") or []) >= 2]
    rng.shuffle(ac_stateful)
    for r in ac_stateful[:500]:
        teacher_queue.append({"bucket": "androidcontrol_stateful", "prompt": format_tpu_user_prompt(r), "row": r})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, items in [
        ("train.jsonl", train_chat),
        ("valid.jsonl", val_chat),
        ("dpo_pairs.jsonl", dpo_pairs),
        ("teacher_queue.jsonl", teacher_queue),
    ]:
        with (args.out_dir / name).open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")

    unique_apps = len({r.get("app") or "none" for r in (train_raw + val_raw)})
    action_dist = Counter(r["action"]["action"] for r in train_raw)
    stats = {
        "train_rows": len(train_chat),
        "valid_rows": len(val_chat),
        "dpo_pairs": len(dpo_pairs),
        "teacher_queue_rows": len(teacher_queue),
        "unique_apps": unique_apps,
        "sources": {
            "android_control_20k_tpu": len(ac_rows),
            "dynamic_states_sft": len(dyn_rows),
            "pixeldrive_synth": len(synth_rows),
            "pixeldrive_edge_cases": len(edge_rows),
            "pixel11_device_traces_sft": len(p11_sft_rows),
            "pixel11_hard_review": len(p11_hard_rows),
        },
        "train_action_distribution": dict(action_dist),
    }
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
