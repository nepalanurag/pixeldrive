#!/usr/bin/env python3
"""Local $0 M4 Gemma 4 E4B (mlx-vlm) privileged VLM-to-Text distillation teacher.

Reads captured Pixel 11 screens (screenshot PNG + TpuRouter.kt-exact Elements/Text)
from tools/train_npu_agent/data/pixel11_captures/manifest.jsonl, feeds BOTH the
screenshot and the accessibility tree to mlx-community/gemma-4-e4b-it-4bit with
thinking mode enabled, and emits clean, leak-free TpuRouter.kt-exact SFT + DPO
distillation rows (with <thought>/channel traces stripped from the student target).

Run inside .venv_mlx:
  tools/train_npu_agent/.venv_mlx/bin/python tools/train_npu_agent/distill_gemma4_e4b.py \
      --manifest tools/train_npu_agent/data/pixel11_captures/manifest.jsonl \
      --out tools/train_npu_agent/data/gemma4_e4b_distilled.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "mlx-community/gemma-4-e4b-it-4bit"
DEFAULT_MANIFEST = Path(__file__).resolve().parent / "data" / "pixel11_captures" / "manifest.jsonl"
DEFAULT_OUT = Path(__file__).resolve().parent / "data" / "gemma4_e4b_distilled.jsonl"

VALID_ACTIONS = {"tap", "type", "scroll", "open_app", "back", "home", "look", "done", "ask", "answer"}
CHANNEL_RE = re.compile(r"<\|channel>.*?<channel\|>", re.DOTALL)
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

TEACHER_PROMPT = """You are creating high-precision Android screen-agent training examples for a smaller text-only student model.
You can see BOTH the real Pixel 11 screenshot AND the exact accessibility-tree prompt the student will receive at runtime.

Runtime screen context:
App: {app_name}
Screen: {screen_title}
Text: {visible_text}
Keyboard: {keyboard}
Focused: {focused}
Elements:
{elements_block}

Generate exactly {n_tasks} diverse, realistic user goals for THIS EXACT screen and the exact next JSON action the student should output.
Include a mix of:
1. Direct navigation or control taps using an exact index and exact label from Elements.
2. When a switch is already ON or OFF or a sub-page is already open, an "already satisfied" goal whose correct action is {{"action":"done","text":"Done"}}.
3. If the screen has visual content (images, thumbnails, map pins, unlabeled icons) that is missing or ambiguous in Elements, include 1 goal whose correct action is {{"action":"look"}}.
4. If the screen has an editable search/input field, include 1 realistic search/type goal (either tapping the field if unfocused, or {{"action":"type","index":...,"text":"...","submit":true}} if focused).
5. If a question can be answered directly from Text/Elements (e.g. battery %, status, time), include 1 {{"action":"answer","text":"..."}} goal.

Rules:
- Every tap MUST use an exact integer index and exact label present in Elements above.
- Never invent an index that is not in Elements.
- Also provide a plausible "rejected" mistake action (e.g., wrong distractor element, tapping a switch that is already satisfied, or guessing instead of look) for DPO preference training.
- Reply with ONLY a valid JSON array of objects, no markdown fences:
[
  {{
    "goal": "<natural spoken user command>",
    "history": [],
    "chosen": {{"action": "..."}},
    "rejected": {{"action": "..."}},
    "category": "<tap|switch_done|type|scroll|look|answer|back>"
  }}
]
"""


def build_tpu_router_prompt(rec: dict[str, Any], goal: str, history: list[str]) -> str:
    lines = [
        f"Goal: {goal.strip()}",
        f"App: {rec.get('app_name', 'none')}",
    ]
    if rec.get("screen_title"):
        lines.append(f"Screen: {rec['screen_title']}")
    if rec.get("visible_text"):
        lines.append(f"Text: {rec['visible_text']}")
    lines.append(f"Keyboard: {rec.get('keyboard', 'hidden')}")
    lines.append(f"Focused: {rec.get('focused', 'none')}")
    lines.append("Elements:")
    lines.append(rec.get("elements_block", "none"))
    lines.append("History:")
    if history:
        lines.extend(history)
    else:
        lines.append("none")
    return "\n".join(lines) + "\n"


def strip_thinking(text: str) -> str:
    text = CHANNEL_RE.sub("", text)
    text = THINK_RE.sub("", text)
    return text.strip()


def extract_json_array(raw: str) -> list[dict[str, Any]]:
    cleaned = strip_thinking(raw)
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    s = cleaned.find("[")
    e = cleaned.rfind("]")
    if s < 0 or e <= s:
        return []
    try:
        arr = json.loads(cleaned[s : e + 1])
        return arr if isinstance(arr, list) else []
    except Exception:
        return []


def validate_action(act: Any, valid_indices: dict[int, str]) -> dict[str, Any] | None:
    if not isinstance(act, dict):
        return None
    kind = str(act.get("action", "")).strip().lower()
    if kind not in VALID_ACTIONS:
        return None
    out: dict[str, Any] = {"action": kind}
    if kind == "tap":
        idx = act.get("index")
        if not isinstance(idx, int) or idx not in valid_indices:
            return None
        out["index"] = idx
        out["label"] = valid_indices[idx]
    elif kind == "type":
        txt = str(act.get("text", "")).strip()
        if not txt:
            return None
        idx = act.get("index")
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


def run_distillation(
    model_id: str,
    manifest_path: Path,
    out_path: Path,
    tasks_per_screen: int,
    max_screens: int,
    enable_thinking: bool,
) -> None:
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    if not manifest_path.is_file():
        print(f"Manifest not found: {manifest_path}", file=sys.stderr)
        sys.exit(1)

    records = [
        json.loads(ln)
        for ln in manifest_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if max_screens > 0:
        records = records[:max_screens]

    print(f"Loading teacher {model_id} via mlx-vlm (screens={len(records)}, thinking={enable_thinking})...")
    t0 = time.monotonic()
    model, processor = load(model_id)
    config = load_config(model_id)
    print(f"Teacher loaded in {time.monotonic() - t0:.1f}s")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    rejected_invalid = 0
    base_dir = manifest_path.parent

    with out_path.open("w", encoding="utf-8") as fout:
        for i, rec in enumerate(records, start=1):
            img_path = base_dir / rec["screenshot"]
            if not img_path.is_file():
                continue

            valid_indices = {int(el["index"]): str(el["label"]) for el in rec.get("elements", [])}
            prompt_text = TEACHER_PROMPT.format(
                app_name=rec.get("app_name", "none"),
                screen_title=rec.get("screen_title") or "none",
                visible_text=rec.get("visible_text") or "none",
                keyboard=rec.get("keyboard", "hidden"),
                focused=rec.get("focused", "none"),
                elements_block=rec.get("elements_block", "none"),
                n_tasks=tasks_per_screen,
            )

            chat_kwargs = {"enable_thinking": enable_thinking}
            formatted = apply_chat_template(
                processor,
                config,
                prompt_text,
                num_images=1,
                chat_template_kwargs=chat_kwargs,
            )
            ts = time.monotonic()
            gen = generate(
                model,
                processor,
                formatted,
                [str(img_path)],
                max_tokens=1200 if enable_thinking else 700,
                temperature=0.3,
                verbose=False,
            )
            raw_text = gen.text if hasattr(gen, "text") else str(gen)
            items = extract_json_array(raw_text)

            ok_here = 0
            for item in items:
                goal = str(item.get("goal", "")).strip()
                if not goal:
                    rejected_invalid += 1
                    continue
                chosen = validate_action(item.get("chosen"), valid_indices)
                if not chosen:
                    rejected_invalid += 1
                    continue
                rejected = validate_action(item.get("rejected"), valid_indices)
                if rejected == chosen:
                    rejected = None
                history = [str(h) for h in (item.get("history") or []) if str(h).strip()]
                row = {
                    "source": "pixel11_gemma4_e4b_teacher",
                    "screen_id": rec["id"],
                    "app_name": rec.get("app_name"),
                    "app_pkg": rec.get("app_pkg"),
                    "category": str(item.get("category", "tap")),
                    "goal": goal,
                    "prompt": build_tpu_router_prompt(rec, goal, history),
                    "chosen": json.dumps(chosen, separators=(",", ":"), ensure_ascii=False),
                    "rejected": (
                        json.dumps(rejected, separators=(",", ":"), ensure_ascii=False)
                        if rejected
                        else None
                    ),
                    "screenshot": str(img_path),
                }
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1
                ok_here += 1

            print(
                f"  [{i}/{len(records)}] {rec['id']} ({rec.get('app_name')}) -> "
                f"{ok_here}/{len(items)} valid rows in {time.monotonic() - ts:.1f}s"
            )

    print(f"\nDone: wrote {written} verified distillation rows ({rejected_invalid} dropped) -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill Pixel 11 screens using local Gemma 4 E4B (mlx-vlm).")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--tasks-per-screen", type=int, default=4)
    parser.add_argument("--max-screens", type=int, default=0, help="0 = all screens in manifest")
    parser.add_argument("--no-thinking", action="store_true", help="Disable Gemma 4 thinking channel")
    args = parser.parse_args()

    run_distillation(
        model_id=args.model,
        manifest_path=args.manifest,
        out_path=args.out,
        tasks_per_screen=args.tasks_per_screen,
        max_screens=args.max_screens,
        enable_thinking=not args.no_thinking,
    )


if __name__ == "__main__":
    main()
