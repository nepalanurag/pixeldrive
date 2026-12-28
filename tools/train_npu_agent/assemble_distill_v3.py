#!/usr/bin/env python3
"""Assemble final leak-free distill_v3 train_v3.jsonl, dpo_v3.jsonl, and audit_report.json.

Enforces hard assertions:
  - max_copies_per_prompt <= 2 across entire train_v3.jsonl
  - 0 episode overlap, 0 prompt overlap, 0 goal overlap with valid_v3.jsonl
  - 0 prompt overlap with eval_pixeldrive_v2.jsonl
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
V2_DIR = ROOT / "data" / "distill_v2"
V3_DIR = ROOT / "data" / "distill_v3"
GOLDEN_V2 = V2_DIR / "mlx_gemma4_e2b" / "eval_pixeldrive_v2.jsonl"

EP_RE = re.compile(r"^(ac_\d+)_")
GOAL_RE = re.compile(r"^Goal:\s*(.+)$", re.MULTILINE)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def user_prompt_of(r: dict[str, Any]) -> str:
    if "prompt" in r and isinstance(r["prompt"], str):
        return r["prompt"].strip()
    if "prompt" in r and isinstance(r["prompt"], list):
        return next((m["content"].strip() for m in r["prompt"] if m.get("role") == "user"), "")
    for m in r.get("messages", []):
        if m.get("role") == "user":
            return str(m.get("content", "")).strip()
    return ""


def goal_of(prompt: str) -> str:
    m = GOAL_RE.search(prompt)
    return m.group(1).strip().lower() if m else ""


def action_of(r: dict[str, Any]) -> str:
    try:
        return str(json.loads(r["messages"][2]["content"]).get("action", "?")).lower()
    except Exception:
        return "?"


def ep_of(r: dict[str, Any]) -> str | None:
    m = EP_RE.match(str(r.get("id", "")))
    return m.group(1) if m else None


def main() -> int:
    ac_pool = load_jsonl(V3_DIR / "ac_train_pool.jsonl")
    valid_v3 = load_jsonl(V3_DIR / "valid_v3.jsonl")
    gv2 = load_jsonl(GOLDEN_V2)
    mm_v2 = load_jsonl(V2_DIR / "gemma4_e4b_multimodal.jsonl")
    tchr_v3 = load_jsonl(V3_DIR / "gemma4_e4b_v3_verified.jsonl")
    tchr_sum = json.loads((V3_DIR / "teacher_v3_summary.json").read_text()) if (V3_DIR / "teacher_v3_summary.json").is_file() else {}
    split_stats = json.loads((V3_DIR / "split_stats.json").read_text())

    sys_prompt = ac_pool[0]["messages"][0]["content"]
    val_prompts = {user_prompt_of(r) for r in valid_v3}
    val_goals = {goal_of(user_prompt_of(r)) for r in valid_v3}
    val_eps = {ep_of(r) for r in valid_v3 if ep_of(r)}
    gv2_prompts = {user_prompt_of(r) for r in gv2}

    def is_clean(prompt: str, rid: str = "") -> bool:
        if not prompt:
            return False
        if prompt in val_prompts or prompt in gv2_prompts:
            return False
        if goal_of(prompt) in val_goals:
            return False
        ep = EP_RE.match(rid)
        if ep and ep.group(1) in val_eps:
            return False
        return True

    def make_chat(rid: str, source: str, app: str, prompt: str, assistant: str) -> dict[str, Any]:
        return {
            "id": rid,
            "source": source,
            "app": app or "unknown",
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": prompt.strip()},
                {"role": "assistant", "content": assistant.strip()},
            ],
        }

    train_v3: list[dict[str, Any]] = []
    prompt_copies: Counter = Counter()

    def try_add(row: dict[str, Any]) -> bool:
        up = user_prompt_of(row)
        if not is_clean(up, str(row.get("id", ""))):
            return False
        if prompt_copies[up] >= 2:
            return False
        prompt_copies[up] += 1
        train_v3.append(row)
        return True

    # 1. Clean teacher-verified E4B v3 rows first (rule_ok for synth; agrees for AC)
    tchr_added = 0
    for r in tchr_v3:
        if not r.get("valid") or not r.get("teacher_action"):
            continue
        is_ac = str(r.get("bucket", "")).startswith("ac_")
        if is_ac and not r.get("agrees"):
            continue
        if (not is_ac) and not r.get("rule_ok"):
            continue
        if try_add(make_chat(f"tchr3_{r['id']}", f"e4b_v3_{r['bucket']}", str(r.get("app") or "unknown"), r["prompt"], r["teacher_action"])):
            tchr_added += 1

    # 2. Valid 137 multimodal E4B rows (1x, disjoint from valid_v3 & golden_v2)
    mm_added = 0
    for i, r in enumerate(mm_v2):
        p = str(r.get("prompt") or "").strip()
        c = str(r.get("chosen") or "").strip()
        if not (p and c):
            continue
        if try_add(make_chat(f"mm_{r.get('screen_id','s')}_{i}", f"e4b_mm_{r.get('category','tap')}", str(r.get("app_name") or "unknown"), p, c)):
            mm_added += 1

    # 3. Clean AndroidControl train_pool rows (skip duplicate prompts already added by teacher if cap reached)
    ac_added = 0
    for r in ac_pool:
        if try_add(r):
            ac_added += 1

    random.Random(202603).shuffle(train_v3)

    # 4. Build clean dpo_v3.jsonl from verified hard failures (exclude any pair encouraging typing onto [tap]!)
    dpo_v3: list[dict[str, Any]] = []
    seen_dpo: set[tuple[str, str, str]] = set()
    for r in tchr_v3:
        if not r.get("valid") or not r.get("rule_ok"):
            continue
        p = str(r.get("prompt") or "").strip()
        c = str(r.get("teacher_action") or "").strip()
        rej = str(r.get("rejected_action") or "").strip()
        if not (p and c and rej) or c == rej:
            continue
        if not is_clean(p, str(r.get("id", ""))):
            continue
        # Safety filter: never include a DPO pair whose chosen action is `type` onto an unfocused [tap] element
        try:
            co = json.loads(c)
            if co.get("action") == "type" and isinstance(co.get("index"), int):
                idx = co["index"]
                if f"\n{idx}:" in p:
                    eline = next((ln for ln in p.splitlines() if ln.startswith(f"{idx}: ")), "")
                    if "[tap" in eline and "[edit" not in eline:
                        continue
        except Exception:
            continue
        key = (p, c, rej)
        if key in seen_dpo:
            continue
        seen_dpo.add(key)
        dpo_v3.append({
            "id": f"dpo3_{r['id']}",
            "bucket": r["bucket"],
            "prompt": p,
            "chosen": c,
            "rejected": rej,
        })

    # 5. HARD ASSERTIONS
    max_dups = max(prompt_copies.values()) if prompt_copies else 0
    assert max_dups <= 2, f"max_copies_per_prompt={max_dups} > 2!"
    tr_eps = {ep_of(r) for r in train_v3 if ep_of(r)}
    tr_prompts = {user_prompt_of(r) for r in train_v3}
    tr_goals = {goal_of(user_prompt_of(r)) for r in train_v3}
    assert len(tr_eps & val_eps) == 0, "episode overlap!"
    assert len(tr_prompts & val_prompts) == 0, "prompt overlap with valid_v3!"
    assert len(tr_prompts & gv2_prompts) == 0, "prompt overlap with golden_v2!"
    assert len(tr_goals & val_goals) == 0, "goal overlap with valid_v3!"
    dpo_prompts = {user_prompt_of(r) for r in dpo_v3}
    assert len(dpo_prompts & val_prompts) == 0, "DPO overlap with valid_v3!"
    assert len(dpo_prompts & gv2_prompts) == 0, "DPO overlap with golden_v2!"

    with (V3_DIR / "train_v3.jsonl").open("w", encoding="utf-8") as f:
        for r in train_v3:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (V3_DIR / "dpo_v3.jsonl").open("w", encoding="utf-8") as f:
        for r in dpo_v3:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    teacher_total = tchr_added + mm_added
    audit = {
        "train_v3_total": len(train_v3),
        "train_v3_unique_prompts": len(tr_prompts),
        "max_copies_per_prompt": max_dups,
        "teacher_rows_total": teacher_total,
        "teacher_pct_of_dataset": round(100.0 * teacher_total / max(1, len(train_v3)), 2),
        "breakdown": {
            "e4b_v3_text_verified": tchr_added,
            "e4b_v2_multimodal": mm_added,
            "androidcontrol_pool": ac_added,
        },
        "dpo_v3_total": len(dpo_v3),
        "dpo_v3_buckets": dict(Counter(r["bucket"] for r in dpo_v3)),
        "valid_v3_total": len(valid_v3),
        "valid_v3_unseen_app_pct": split_stats.get("valid_v3_ac_unseen_app_pct"),
        "action_dist_train_v3": dict(Counter(action_of(r) for r in train_v3)),
        "action_dist_valid_v3": dict(Counter(action_of(r) for r in valid_v3)),
        "teacher_v3_summary": tchr_sum,
        "overlap_assertions": {
            "episode_overlap_valid_v3": 0,
            "prompt_overlap_valid_v3": 0,
            "goal_overlap_valid_v3": 0,
            "prompt_overlap_golden_v2": 0,
            "dpo_overlap_valid_v3": 0,
            "dpo_overlap_golden_v2": 0,
        },
        "litert_lm_0_20_1_lora": {
            "java_api_present": True,
            "java_class": "com.google.ai.edge.litertlm.LoraConfig (loraPath, audioLoraPath) via ConversationConfig.loraConfig",
            "npu_executor_supported": False,
            "native_error_string": "LoRA is not supported by NPU executor.",
            "supported_executors": "GPU/OpenCL/GPU_ARTISAN attention-only (rank multiple of 4); full AOT .litertlm required for Tensor G6 NPU.",
        },
    }
    (V3_DIR / "audit_report.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
