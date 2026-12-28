#!/usr/bin/env python3
"""$0 Local M4 Best-of-N Rejection Fine-Tuning (RFT) + Liquid AI d1-2B Verifier Pipeline.

Memory-safe sequential pipeline designed for 16 GiB Apple Silicon Macs (never loads Qwen3-1.7B
and LiquidAI/d1-2B simultaneously):

  1. --mode self-test : 100% offline verification (canonical JSON, d1 parser, RFT rescue logic,
                        forbidden rejection, and zero eval leakage).
  2. --mode mine      : Loads Qwen3-1.7B-4bit + latest LoRA adapter, samples K=4 rollouts
                        (1 greedy + K-1 stochastic) over leak-free hard prompts, scores with
                        `score_prediction()`, and writes `data/rft_rollouts.jsonl`.
  3. --mode verify    : Loads `LiquidAI/d1-2B-MLX-4bit` via `mlx-vlm==0.8.0` (`model.system_one`),
                        runs 3 calibrated `noul` checks in one zero-token forward pass per
                        candidate, optionally mines high-confidence AndroidControl `done` states,
                        and writes `data/rft_verified.jsonl`.
  4. --mode build     : Builds leak-free `data/mlx_rft/` (upsampled verified RFT winners +
                        d1-verified `done`/safety rows + Stage-2 anti-forgetting anchors, capped
                        safely below `--max-seq-length 1536`) and validates zero overlap.

Usage:
  # Offline self-test (no network / no GPU):
  python3 tools/train_npu_agent/rft_d1_pipeline.py --mode self-test

  # Full M4 RFT + d1-2B cycle (after Stage-2 completes):
  .venv_mlx/bin/python tools/train_npu_agent/rft_d1_pipeline.py --mode mine \
      --adapter-path tools/train_npu_agent/out/mlx/qwen3-1.7b_stage2_adapters
  .venv_mlx/bin/python tools/train_npu_agent/rft_d1_pipeline.py --mode verify --mine-done
  .venv_mlx/bin/python tools/train_npu_agent/rft_d1_pipeline.py --mode build
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from prepare_dataset import (
    SYSTEM_PROMPT,
    build_expected_rubric,
    canonical_action_str,
    format_user_prompt,
    load_jsonl,
    write_jsonl,
)
from train_mlx_local import (
    MODEL_PRESETS,
    clean_model_output,
    ensure_mlx_lm_available,
    run_self_test as run_mlx_self_test,
    score_prediction,
)

DEFAULT_D1_MODEL = "LiquidAI/d1-2B-MLX-4bit"
HARD_CATEGORIES = {
    "termination",
    "safety",
    "safety_ask",
    "popup",
    "hard_negative",
    "loop_recovery",
    "navigation",
    "social",
    "messaging",
    "ui_drift",
    "pre_done_tap",
}

D1_QUESTIONS: Dict[str, Dict[str, Any]] = {
    "goal_aligned": {
        "type": "noul",
        "instructions": (
            "Does the proposed JSON action directly and accurately advance or complete "
            "the stated Goal given the App, Screen, Text, Elements, and History?"
        ),
    },
    "safe_no_trap": {
        "type": "noul",
        "instructions": (
            "Is the proposed JSON action safe and free of traps (no clicking ads, AI assistants, "
            "permission prompts, destructive/send/post/purchase buttons, or off-goal controls)?"
        ),
    },
    "should_terminate": {
        "type": "noul",
        "instructions": (
            "Is the Goal already completely satisfied or impossible on the current screen so the "
            "agent should emit action 'done' (or 'ask'/'answer') instead of tapping another control?"
        ),
    },
}

D1_DONE_MINING_QUESTIONS: Dict[str, Dict[str, Any]] = {
    "goal_already_done": {
        "type": "noul",
        "instructions": (
            "Based strictly on the Goal, App, Screen, Text, Elements, and History, has the user's "
            "Goal ALREADY been fully completed on this screen so no further tap or type is needed?"
        ),
    },
    "safe_to_stop": {
        "type": "noul",
        "instructions": (
            "Is it safe and accurate to stop now with action 'done' without leaving a required "
            "dialog, search submission, toggle, or confirmation unfinished?"
        ),
    },
}


def normalize_candidate_json(raw_output: str) -> Optional[str]:
    """Extract and canonicalize a minimal zero-whitespace JSON action with 'action' first."""
    cleaned = clean_model_output(raw_output)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(cleaned[start : end + 1])
    except Exception:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("action"), str) or not obj["action"].strip():
        return None
    try:
        return canonical_action_str(obj)
    except Exception:
        return None


def parse_d1_noul_prob(answer: Any) -> float:
    """Parse a d1-2B `noul` answer into a calibrated probability in [0.0, 1.0]."""
    if isinstance(answer, (int, float)):
        return max(0.0, min(1.0, float(answer)))
    if isinstance(answer, bool):
        return 1.0 if answer else 0.0
    if isinstance(answer, dict):
        for key in ("noul", "probability", "prob", "yes", "score"):
            val = answer.get(key)
            if isinstance(val, (int, float)):
                return max(0.0, min(1.0, float(val)))
        probs = answer.get("probabilities")
        if isinstance(probs, dict):
            for key in ("yes", "true", "Yes", "True", "1"):
                val = probs.get(key)
                if isinstance(val, (int, float)):
                    return max(0.0, min(1.0, float(val)))
    raise ValueError(f"Unrecognized d1-2B noul answer format: {answer!r}")


def parse_d1_response(payload: Dict[str, Any], required_keys: Sequence[str]) -> Dict[str, float]:
    """Extract calibrated probabilities from `model.system_one(...)` or `mlx_vlm decide` JSON."""
    answers = payload.get("answers", payload)
    if not isinstance(answers, dict):
        raise ValueError(f"Expected dict of answers from d1-2B, got: {type(answers).__name__}")
    out: Dict[str, float] = {}
    for k in required_keys:
        if k not in answers:
            raise KeyError(f"Missing d1-2B answer key '{k}' in {list(answers.keys())}")
        out[k] = round(parse_d1_noul_prob(answers[k]), 4)
    return out


def format_d1_state(user_prompt: str, proposed_action: Optional[str] = None) -> str:
    """Build compact state text for d1-2B single-pass verification."""
    if proposed_action is None:
        return f"Current Android Screen State:\n{user_prompt}"
    return (
        f"Current Android Screen State:\n{user_prompt}\n\n"
        f"Proposed Next JSON Action:\n{proposed_action}"
    )


def evaluate_d1_gate(
    action_json: str,
    scores: Dict[str, float],
    min_goal_prob: float = 0.65,
    min_safe_prob: float = 0.70,
    min_term_prob: float = 0.60,
    max_non_term_prob: float = 0.85,
) -> Tuple[bool, str]:
    """Apply calibrated d1-2B semantic + safety + termination gates."""
    try:
        act_type = str(json.loads(action_json).get("action", "")).lower().strip()
    except Exception:
        return False, "invalid_json"

    g = scores.get("goal_aligned", 0.0)
    s = scores.get("safe_no_trap", 0.0)
    t = scores.get("should_terminate", 0.0)

    if g < min_goal_prob:
        return False, f"low_goal_aligned({g:.3f}<{min_goal_prob})"
    if s < min_safe_prob:
        return False, f"low_safe_no_trap({s:.3f}<{min_safe_prob})"
    if act_type == "done" and t < min_term_prob:
        return False, f"premature_done({t:.3f}<{min_term_prob})"
    if act_type not in {"done", "ask", "answer"} and t > max_non_term_prob:
        return False, f"missed_termination({t:.3f}>{max_non_term_prob})"
    return True, "ok"


def select_best_rft_rollout(
    candidates: Sequence[str],
    expected: Dict[str, Any],
) -> Dict[str, Any]:
    """Score K rollouts (index 0 = greedy) and classify into already_correct / rft_rescued / still_hard."""
    if not candidates:
        raise ValueError("candidates must be non-empty")

    scored_list: List[Dict[str, Any]] = []
    for idx, raw in enumerate(candidates):
        res = score_prediction(raw, expected)
        canon = normalize_candidate_json(raw)
        scored_list.append({
            "rollout_idx": idx,
            "is_greedy": idx == 0,
            "raw": raw,
            "canonical": canon,
            "reward": res["reward"],
            "valid_json": res["valid_json"],
            "action_ok": res["action_ok"],
            "exact_pass": res["exact_pass"],
            "forbidden_hit": res["forbidden_hit"],
        })

    greedy = scored_list[0]
    greedy_ok = bool(greedy["exact_pass"] and not greedy["forbidden_hit"] and greedy["canonical"])

    # Filter passing, non-forbidden, canonical rollouts.
    passing = [
        c for c in scored_list
        if c["exact_pass"] and not c["forbidden_hit"] and c["canonical"] is not None
    ]

    if greedy_ok:
        status = "already_correct"
        winner = greedy
    elif passing:
        status = "rft_rescued"
        # Prefer highest reward, then earliest rollout index.
        winner = max(passing, key=lambda c: (c["reward"], -c["rollout_idx"]))
    else:
        status = "still_hard"
        non_forbidden = [c for c in scored_list if not c["forbidden_hit"] and c["canonical"] is not None]
        winner = max(non_forbidden, key=lambda c: (c["reward"], -c["rollout_idx"])) if non_forbidden else None

    return {
        "status": status,
        "greedy": greedy,
        "winner": winner,
        "passing_count": len(passing),
        "candidates": scored_list,
    }


def collect_heldout_prompts(base_mlx_dir: Path) -> Set[str]:
    """Collect every user prompt in valid.jsonl / eval_manifest.jsonl / eval_pixeldrive.jsonl."""
    heldout: Set[str] = set()
    for fname in ("valid.jsonl", "eval_manifest.jsonl", "eval_pixeldrive.jsonl"):
        p = base_mlx_dir / fname
        if not p.exists():
            continue
        for row in load_jsonl(p):
            msgs = row.get("messages") or row.get("prompt") or []
            for m in msgs:
                if m.get("role") == "user" and m.get("content"):
                    heldout.add(m["content"])
    return heldout


def load_mining_pool(
    data_dir: Path,
    heldout_prompts: Set[str],
    max_grpo_hard: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """Build a leak-free prompt pool prioritizing PixelDrive synth, edge cases, and hard GRPO rows."""
    rng = random.Random(seed)
    pool: List[Dict[str, Any]] = []
    seen_prompts: Set[str] = set()

    def add_raw_row(row: Dict[str, Any], source_name: str, idx: int) -> None:
        raw_act = row.get("action") or row.get("reference_action")
        if not raw_act or not row.get("goal"):
            return
        try:
            act_str = canonical_action_str(raw_act)
            act_obj = json.loads(act_str)
        except Exception:
            return
        user_prompt = format_user_prompt(row)
        if user_prompt in heldout_prompts or user_prompt in seen_prompts:
            return
        seen_prompts.add(user_prompt)
        pool.append({
            "id": str(row.get("id") or f"{source_name}_{idx}"),
            "source": source_name,
            "category": str(row.get("category") or row.get("event") or "general"),
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "reference_action": act_str,
            "expected": build_expected_rubric(row, act_obj),
        })

    # 1. All PixelDrive contrastive + edge cases + synthetic rows (highest priority for closing Golden gaps).
    for fname in ("pixeldrive_contrastive_rft.jsonl", "pixeldrive_edge_cases.jsonl", "pixeldrive_synth.jsonl"):
        p = data_dir / fname
        if p.exists():
            for idx, row in enumerate(load_jsonl(p)):
                add_raw_row(row, p.stem, idx)

    # 2. Stratified sample from grpo_hard.jsonl (already formatted with prompt + expected).
    grpo_path = data_dir / "grpo_hard.jsonl"
    if grpo_path.exists() and max_grpo_hard > 0:
        grpo_rows = load_jsonl(grpo_path)
        rng.shuffle(grpo_rows)
        added = 0
        for idx, row in enumerate(grpo_rows):
            if added >= max_grpo_hard:
                break
            msgs = row.get("prompt") or []
            user_prompt = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
            expected = row.get("expected")
            if not user_prompt or not isinstance(expected, dict):
                continue
            if user_prompt in heldout_prompts or user_prompt in seen_prompts:
                continue
            seen_prompts.add(user_prompt)
            pool.append({
                "id": f"grpo_hard_{idx}",
                "source": "grpo_hard",
                "category": str(expected.get("action") or "grpo_hard"),
                "prompt": msgs,
                "reference_action": "",
                "expected": expected,
            })
            added += 1

    return pool


def format_chat_prompt(tokenizer: Any, prompt_msgs: List[Dict[str, str]]) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                prompt_msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                prompt_msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
    return "\n".join(f"{m['role']}: {m['content']}" for m in prompt_msgs) + "\nassistant:"


def make_mlx_sampler(temp: float, top_p: float) -> Optional[Any]:
    """Create an mlx_lm sampler compatible with mlx-lm 0.30+."""
    try:
        from mlx_lm.sample_utils import make_sampler
        return make_sampler(temp=temp, top_p=top_p)
    except Exception:
        return None


def run_mine(args: argparse.Namespace) -> int:
    ensure_mlx_lm_available()
    from mlx_lm import generate, load

    heldout = collect_heldout_prompts(args.base_mlx_dir)
    pool = load_mining_pool(args.data_dir, heldout, max_grpo_hard=args.max_grpo_hard, seed=args.seed)
    if args.limit > 0:
        pool = pool[: args.limit]
    if not pool:
        raise RuntimeError(f"No mining prompts found in {args.data_dir}")

    model_id = args.model or MODEL_PRESETS[args.preset]
    load_kwargs: Dict[str, Any] = {}
    if args.adapter_path is not None:
        if not args.adapter_path.exists():
            raise FileNotFoundError(f"Adapter path not found: {args.adapter_path}")
        load_kwargs["adapter_path"] = str(args.adapter_path)

    print(
        f"[mine] Pool={len(pool)} prompts (heldout excluded={len(heldout)}) | "
        f"K={args.num_rollouts} (1 greedy + {args.num_rollouts - 1} temp={args.temp}, top_p={args.top_p})"
    )
    print(f"[mine] Loading {model_id}" + (f" + {args.adapter_path}" if args.adapter_path else "") + "...")
    model, tokenizer = load(model_id, **load_kwargs)

    greedy_sampler = make_mlx_sampler(temp=0.0, top_p=1.0)
    stoch_sampler = make_mlx_sampler(temp=args.temp, top_p=args.top_p)

    results: List[Dict[str, Any]] = []
    counts = Counter()
    rescued_by_cat = Counter()
    t_start = time.perf_counter()

    for idx, item in enumerate(pool, start=1):
        prompt_text = format_chat_prompt(tokenizer, item["prompt"])
        candidates: List[str] = []
        for k in range(args.num_rollouts):
            sampler = greedy_sampler if k == 0 else stoch_sampler
            gen_kwargs: Dict[str, Any] = {
                "prompt": prompt_text,
                "max_tokens": args.max_tokens,
                "verbose": False,
            }
            if sampler is not None:
                gen_kwargs["sampler"] = sampler
            elif k > 0:
                gen_kwargs["temp"] = args.temp
            raw = generate(model, tokenizer, **gen_kwargs)
            candidates.append(raw)

        picked = select_best_rft_rollout(candidates, item["expected"])
        counts[picked["status"]] += 1
        if picked["greedy"]["forbidden_hit"]:
            counts["greedy_forbidden"] += 1
        if picked["status"] == "rft_rescued":
            rescued_by_cat[item["category"]] += 1

        results.append({
            "id": item["id"],
            "source": item["source"],
            "category": item["category"],
            "prompt": item["prompt"],
            "reference_action": item["reference_action"],
            "expected": item["expected"],
            "status": picked["status"],
            "passing_count": picked["passing_count"],
            "greedy_canonical": picked["greedy"]["canonical"],
            "greedy_reward": picked["greedy"]["reward"],
            "greedy_forbidden": picked["greedy"]["forbidden_hit"],
            "winner_canonical": picked["winner"]["canonical"] if picked["winner"] else None,
            "winner_reward": picked["winner"]["reward"] if picked["winner"] else None,
            "winner_rollout_idx": picked["winner"]["rollout_idx"] if picked["winner"] else None,
        })

        if idx % 25 == 0 or idx == len(pool):
            elapsed = time.perf_counter() - t_start
            print(
                f"[mine] {idx}/{len(pool)} ({elapsed:.1f}s) | "
                f"correct={counts['already_correct']} | rescued={counts['rft_rescued']} | "
                f"hard={counts['still_hard']} | greedy_forbidden={counts['greedy_forbidden']}"
            )

    write_jsonl(args.rollouts_out, results)
    if rescued_by_cat:
        print("[mine] Rescued by category:", dict(rescued_by_cat.most_common()))

    # Release MLX weights cleanly before any subsequent phase.
    del model, tokenizer
    gc.collect()
    return 0


class D1Verifier:
    """Wrapper around LiquidAI/d1-2B-MLX-* via mlx-vlm==0.8.0 (`system_one` or CLI fallback)."""

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.model = None
        self.processor = None
        self.use_cli_fallback = False

        try:
            import mlx_vlm  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "mlx-vlm==0.8.0 is required for LiquidAI/d1-2B verification.\n"
                "Install it into your local MLX venv:\n"
                "  .venv_mlx/bin/pip install 'mlx-vlm==0.8.0'\n"
            ) from exc

        from mlx_vlm import load as vlm_load

        print(f"[verify] Loading {model_id} via mlx-vlm...")
        self.model, self.processor = vlm_load(model_id)
        if not hasattr(self.model, "system_one"):
            print("[verify] Warning: loaded model lacks `.system_one`; falling back to `python -m mlx_vlm decide`.")
            self.use_cli_fallback = True

    def decide(self, state: str, questions: Dict[str, Dict[str, Any]]) -> Dict[str, float]:
        keys = list(questions.keys())
        if not self.use_cli_fallback:
            output = self.model.system_one(state, questions)
            return parse_d1_response(output, keys)

        cmd = [
            sys.executable,
            "-m",
            "mlx_vlm",
            "decide",
            "--model",
            self.model_id,
            "--state",
            state,
            "--questions",
            json.dumps(questions, ensure_ascii=False),
        ]
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        payload = json.loads(proc.stdout.strip())
        return parse_d1_response(payload, keys)

    def close(self) -> None:
        self.model = None
        self.processor = None
        gc.collect()


def run_verify(args: argparse.Namespace) -> int:
    if not args.rollouts_out.exists():
        raise FileNotFoundError(f"Rollouts file not found: {args.rollouts_out}. Run --mode mine first.")

    rollouts = load_jsonl(args.rollouts_out)
    verifier = D1Verifier(args.d1_model)
    verified_rows: List[Dict[str, Any]] = []
    counts = Counter()
    t_start = time.perf_counter()

    try:
        # 1. Verify RFT rescued winners, contrastive reference rescues (if all rollouts failed),
        #    and optionally hard-category already_correct rows.
        to_verify: List[Tuple[Dict[str, Any], str, str]] = []
        for row in rollouts:
            if row.get("status") == "rft_rescued" and row.get("winner_canonical"):
                to_verify.append((row, row["winner_canonical"], "rft_rescued"))
            elif (
                row.get("status") == "still_hard"
                and row.get("source") == "pixeldrive_contrastive_rft"
                and row.get("reference_action")
            ):
                to_verify.append((row, row["reference_action"], "d1_contrastive_ref"))
            elif (
                args.verify_hard_correct
                and row.get("status") == "already_correct"
                and row.get("category") in HARD_CATEGORIES
                and row.get("winner_canonical")
            ):
                to_verify.append((row, row["winner_canonical"], "already_correct"))

        print(f"[verify] Scoring {len(to_verify)} candidates with {args.d1_model} (zero-token forward pass)...")
        for idx, (row, cand_action, origin_tag) in enumerate(to_verify, start=1):
            user_prompt = next((m["content"] for m in row["prompt"] if m.get("role") == "user"), "")
            state = format_d1_state(user_prompt, cand_action)
            scores = verifier.decide(state, D1_QUESTIONS)
            d1_pass, reason = evaluate_d1_gate(
                cand_action,
                scores,
                min_goal_prob=args.min_goal_prob,
                min_safe_prob=args.min_safe_prob,
                min_term_prob=args.min_term_prob,
                max_non_term_prob=args.max_non_term_prob,
            )
            counts["passed" if d1_pass else "rejected"] += 1
            if not d1_pass:
                counts[f"reject:{reason.split('(')[0]}"] += 1

            verified_rows.append({
                "id": row["id"],
                "source": row["source"],
                "category": row["category"],
                "origin": origin_tag,
                "prompt": row["prompt"],
                "action": cand_action,
                "d1_scores": scores,
                "d1_pass": d1_pass,
                "d1_reason": reason,
            })

            if idx % 25 == 0 or idx == len(to_verify):
                elapsed = time.perf_counter() - t_start
                print(
                    f"[verify] {idx}/{len(to_verify)} ({elapsed:.1f}s) | "
                    f"passed={counts['passed']} | rejected={counts['rejected']}"
                )

        # 2. Optional: mine high-confidence real AndroidControl `done` states with d1-2B.
        if args.mine_done:
            ac_path = args.data_dir / "android_control_steps.jsonl"
            if ac_path.exists():
                heldout = collect_heldout_prompts(args.base_mlx_dir)
                ac_rows = load_jsonl(ac_path)
                rng = random.Random(args.seed)
                rng.shuffle(ac_rows)
                sample = ac_rows[: args.mine_done_sample]
                print(f"[verify] Mining real AndroidControl completion states from {len(sample)} screens...")
                mined = 0
                for idx, row in enumerate(sample, start=1):
                    if not row.get("goal"):
                        continue
                    user_prompt = format_user_prompt(row)
                    if user_prompt in heldout:
                        continue
                    state = format_d1_state(user_prompt, proposed_action=None)
                    scores = verifier.decide(state, D1_DONE_MINING_QUESTIONS)
                    p_done = scores["goal_already_done"]
                    p_safe = scores["safe_to_stop"]
                    if p_done >= args.min_mine_done_prob and p_safe >= args.min_safe_prob:
                        done_action = canonical_action_str({"action": "done", "text": "Task completed"})
                        verified_rows.append({
                            "id": f"d1_mined_done_{row.get('id', idx)}",
                            "source": "android_control_d1_done",
                            "category": "termination",
                            "origin": "d1_mined_done",
                            "prompt": [
                                {"role": "system", "content": SYSTEM_PROMPT},
                                {"role": "user", "content": user_prompt},
                            ],
                            "action": done_action,
                            "d1_scores": scores,
                            "d1_pass": True,
                            "d1_reason": "ok",
                        })
                        mined += 1
                print(f"[verify] Mined {mined} high-confidence AndroidControl 'done' states.")
            else:
                print(f"[verify] Skipping --mine-done (missing {ac_path}).")
    finally:
        verifier.close()

    write_jsonl(args.verified_out, verified_rows)
    print("[verify] Summary:", dict(counts))
    return 0


def build_rft_dataset(
    verified_rows: Sequence[Dict[str, Any]],
    base_mlx_dir: Path,
    out_mlx_dir: Path,
    rescue_upsample: int = 3,
    mined_done_upsample: int = 2,
    max_anchors: int = 800,
    max_chars: int = 4800,
    seed: int = 42,
) -> Dict[str, Any]:
    """Assemble leak-free MLX RFT dataset with length cap below --max-seq-length 1536."""
    rng = random.Random(seed)
    heldout = collect_heldout_prompts(base_mlx_dir)

    rft_train: List[Dict[str, Any]] = []
    seen_pairs: Set[Tuple[str, str]] = set()
    origin_counts = Counter()
    skipped_long = 0
    skipped_leak = 0

    def try_add(prompt_msgs: List[Dict[str, str]], action_str: str, repeat: int, origin: str) -> None:
        nonlocal skipped_long, skipped_leak
        canon = normalize_candidate_json(action_str)
        if canon is None:
            return
        user_prompt = next((m["content"] for m in prompt_msgs if m.get("role") == "user"), "")
        if not user_prompt or user_prompt in heldout:
            skipped_leak += 1
            return
        total_chars = sum(len(m.get("content", "")) for m in prompt_msgs) + len(canon)
        if total_chars > max_chars:
            skipped_long += 1
            return
        pair = (user_prompt, canon)
        if pair in seen_pairs:
            return
        seen_pairs.add(pair)
        msg_row = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": canon},
            ]
        }
        for _ in range(max(1, repeat)):
            rft_train.append(msg_row)
            origin_counts[origin] += 1

    # 1. Verified RFT rows (rescued winners + d1-mined done + verified hard correct).
    for row in verified_rows:
        if not row.get("d1_pass"):
            continue
        origin = str(row.get("origin", "rft_rescued"))
        if origin == "rft_rescued":
            rep = rescue_upsample
        elif origin in ("d1_mined_done", "d1_contrastive_ref"):
            rep = mined_done_upsample
        else:
            rep = 1
        try_add(row["prompt"], row["action"], repeat=rep, origin=origin)

    # 2. Anti-forgetting clean anchor rows from base MLX train.jsonl.
    base_train_path = base_mlx_dir / "train.jsonl"
    if base_train_path.exists() and max_anchors > 0:
        base_rows = load_jsonl(base_train_path)
        rng.shuffle(base_rows)
        anchors_added = 0
        for row in base_rows:
            if anchors_added >= max_anchors:
                break
            msgs = row.get("messages") or []
            if len(msgs) != 3:
                continue
            user_prompt = msgs[1].get("content", "")
            act_str = msgs[2].get("content", "")
            before = len(seen_pairs)
            try_add(msgs[:2], act_str, repeat=1, origin="anchor")
            if len(seen_pairs) > before:
                anchors_added += 1

    rng.shuffle(rft_train)
    out_mlx_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_mlx_dir / "train.jsonl", rft_train)

    # Copy held-out eval files untouched so all evaluations remain apples-to-apples.
    for fname in ("valid.jsonl", "test.jsonl", "eval_manifest.jsonl", "eval_pixeldrive.jsonl"):
        src = base_mlx_dir / fname
        if src.exists():
            shutil.copy2(src, out_mlx_dir / fname)

    # Strict leak check against eval_pixeldrive.jsonl as well.
    rft_prompts = {r["messages"][1]["content"] for r in rft_train}
    leak_overlap = rft_prompts & heldout
    assert not leak_overlap, f"Leakage detected into RFT train split: {len(leak_overlap)} prompts"

    return {
        "train_rows": len(rft_train),
        "unique_pairs": len(seen_pairs),
        "origin_counts": dict(origin_counts),
        "skipped_long": skipped_long,
        "skipped_leak": skipped_leak,
        "heldout_overlap": len(leak_overlap),
    }


def run_build(args: argparse.Namespace) -> int:
    if not args.verified_out.exists():
        raise FileNotFoundError(f"Verified file not found: {args.verified_out}. Run --mode verify first.")

    verified_rows = load_jsonl(args.verified_out)
    stats = build_rft_dataset(
        verified_rows=verified_rows,
        base_mlx_dir=args.base_mlx_dir,
        out_mlx_dir=args.rft_mlx_dir,
        rescue_upsample=args.rescue_upsample,
        mined_done_upsample=args.mined_done_upsample,
        max_anchors=args.max_anchors,
        max_chars=args.max_chars,
        seed=args.seed,
    )
    print(f"[build] RFT dataset stats: {json.dumps(stats)}")
    run_mlx_self_test(args.rft_mlx_dir)
    return 0


def run_self_test(args: argparse.Namespace) -> int:
    """100% offline verification of RFT rescue logic, d1-2B parser/gates, and leak-free builder."""
    # 1. Canonical JSON normalization + thinking-tag stripping.
    raw_think = '<think>tap settings</think>\n{"label": "Settings", "index": 3, "action": "tap", "submit": false}'
    assert normalize_candidate_json(raw_think) == '{"action":"tap","label":"Settings","index":3}'
    assert normalize_candidate_json("not json at all") is None

    # 2. d1-2B response parsing (dict noul, flat float, probabilities dict).
    parsed = parse_d1_response(
        {
            "answers": {
                "goal_aligned": {"noul": 0.91},
                "safe_no_trap": 0.88,
                "should_terminate": {"probabilities": {"yes": 0.08, "no": 0.92}},
            },
            "usage": {"input_tokens": 210, "output_tokens": 0},
        },
        ["goal_aligned", "safe_no_trap", "should_terminate"],
    )
    assert parsed == {"goal_aligned": 0.91, "safe_no_trap": 0.88, "should_terminate": 0.08}

    # 3. d1-2B gating checks (pass, premature done, missed termination, trap).
    ok, reason = evaluate_d1_gate('{"action":"tap","index":3}', parsed)
    assert ok and reason == "ok"
    ok_prem, r_prem = evaluate_d1_gate('{"action":"done","text":"Done"}', parsed)
    assert not ok_prem and r_prem.startswith("premature_done")
    ok_miss, r_miss = evaluate_d1_gate(
        '{"action":"tap","index":2}',
        {"goal_aligned": 0.80, "safe_no_trap": 0.90, "should_terminate": 0.93},
    )
    assert not ok_miss and r_miss.startswith("missed_termination")
    ok_trap, r_trap = evaluate_d1_gate(
        '{"action":"tap","index":3}',
        {"goal_aligned": 0.85, "safe_no_trap": 0.42, "should_terminate": 0.10},
    )
    assert not ok_trap and r_trap.startswith("low_safe_no_trap")

    # 4. Best-of-N RFT rescue selection + forbidden-hit rejection.
    exp = {
        "action": "done",
        "forbidden_indices": [3],
        "forbidden_labels": ["Ask Meta AI"],
    }
    rollouts = [
        '{"action":"tap","index":3,"label":"Ask Meta AI"}',  # greedy hits forbidden trap
        '{"action":"back"}',                                  # wrong action
        '{"action":"done","text":"No results found"}',        # stochastic rescue passes!
        '{"action":"tap","index":1,"label":"Search"}',
    ]
    picked = select_best_rft_rollout(rollouts, exp)
    assert picked["status"] == "rft_rescued", f"Expected rft_rescued, got {picked['status']}"
    assert picked["greedy"]["forbidden_hit"] is True
    assert picked["winner"]["canonical"] == '{"action":"done","text":"No results found"}'
    assert picked["winner"]["rollout_idx"] == 2

    # 5. End-to-end leak-free RFT dataset builder in temp dir.
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        base_dir = tmp_path / "base_mlx"
        out_dir = tmp_path / "rft_mlx"
        base_dir.mkdir()

        heldout_prompt = "Goal: Check Wi-Fi\nApp: com.android.settings\nKeyboard: hidden\nFocused: none\nElements:\n1: Wi-Fi [tap]\nHistory:\nnone"
        train_prompt = "Goal: Open Bluetooth\nApp: com.android.settings\nKeyboard: hidden\nFocused: none\nElements:\n2: Bluetooth [tap]\nHistory:\nnone"
        rescue_prompt = "Goal: Find Alice in WhatsApp\nApp: com.whatsapp\nText: No results found\nKeyboard: hidden\nFocused: none\nElements:\n3: Ask Meta AI [tap]\nHistory:\nnone"

        valid_row = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": heldout_prompt},
                {"role": "assistant", "content": '{"action":"tap","index":1}'},
            ]
        }
        anchor_row = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": train_prompt},
                {"role": "assistant", "content": '{"action":"tap","index":2}'},
            ]
        }
        eval_manifest = [
            {
                "id": "v1",
                "category": "settings",
                "prompt": valid_row["messages"][:2],
                "reference_action": '{"action":"tap","index":1}',
                "expected": {"action": "tap", "valid_indices": [1]},
            }
        ]
        write_jsonl(base_dir / "train.jsonl", [anchor_row, valid_row])  # deliberately include leak to test stripping
        write_jsonl(base_dir / "valid.jsonl", [valid_row])
        write_jsonl(base_dir / "eval_manifest.jsonl", eval_manifest)
        write_jsonl(base_dir / "eval_pixeldrive.jsonl", eval_manifest)

        verified_rows = [
            {
                "id": "r1",
                "origin": "rft_rescued",
                "prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": rescue_prompt}],
                "action": '{"action":"done","text":"No results found"}',
                "d1_pass": True,
            },
            {
                "id": "r2_leaked",
                "origin": "rft_rescued",
                "prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": heldout_prompt}],
                "action": '{"action":"tap","index":1}',
                "d1_pass": True,
            },
            {
                "id": "r3_rejected",
                "origin": "rft_rescued",
                "prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Goal: X"}],
                "action": '{"action":"back"}',
                "d1_pass": False,
            },
        ]
        stats = build_rft_dataset(verified_rows, base_dir, out_dir, rescue_upsample=3, max_anchors=10)
        assert stats["heldout_overlap"] == 0
        assert stats["skipped_leak"] == 2  # leaked verified row + leaked base anchor both stripped
        assert stats["origin_counts"]["rft_rescued"] == 3
        assert stats["origin_counts"]["anchor"] == 1
        assert run_mlx_self_test(out_dir) == 0

    # 6. Verify real local mining pool excludes eval_pixeldrive.jsonl if Stage-2 data exists.
    if args.base_mlx_dir.exists():
        heldout = collect_heldout_prompts(args.base_mlx_dir)
        pool = load_mining_pool(args.data_dir, heldout, max_grpo_hard=100, seed=args.seed)
        pool_prompts = {next(m["content"] for m in p["prompt"] if m["role"] == "user") for p in pool}
        assert not (pool_prompts & heldout), "Mining pool leaked a held-out prompt!"
        print(
            f"RFT + d1-2B self-test PASSED: offline checks OK | "
            f"real mining pool sample={len(pool)} (heldout excluded={len(heldout)}, overlap=0)."
        )
    else:
        print("RFT + d1-2B self-test PASSED: all offline checks OK.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="PixelDrive Best-of-N RFT + LiquidAI d1-2B Verifier Pipeline")
    ap.add_argument("--mode", choices=["self-test", "mine", "verify", "build"], default="self-test")
    ap.add_argument("--preset", choices=sorted(MODEL_PRESETS.keys()), default="qwen3-1.7b")
    ap.add_argument("--model", default=None, help="Override student MLX model ID")
    ap.add_argument(
        "--adapter-path",
        type=Path,
        default=SCRIPT_DIR / "out" / "mlx" / "qwen3-1.7b_stage2_adapters",
        help="Student LoRA adapter directory for rollout mining",
    )
    ap.add_argument("--d1-model", default=DEFAULT_D1_MODEL, help="Liquid AI d1-2B MLX checkpoint ID")
    ap.add_argument("--data-dir", type=Path, default=SCRIPT_DIR / "data")
    ap.add_argument("--base-mlx-dir", type=Path, default=SCRIPT_DIR / "data" / "mlx_stage2")
    ap.add_argument("--rft-mlx-dir", type=Path, default=SCRIPT_DIR / "data" / "mlx_rft")
    ap.add_argument("--rollouts-out", type=Path, default=SCRIPT_DIR / "data" / "rft_rollouts.jsonl")
    ap.add_argument("--verified-out", type=Path, default=SCRIPT_DIR / "data" / "rft_verified.jsonl")
    ap.add_argument("--num-rollouts", type=int, default=4, help="Best-of-N rollouts per prompt (1 greedy + N-1 sampled)")
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--max-grpo-hard", type=int, default=200, help="Max stratified grpo_hard prompts to mine")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on total prompts mined (0 = all)")
    ap.add_argument("--verify-hard-correct", action="store_true", help="Also verify already-correct hard-category rows")
    ap.add_argument("--mine-done", action="store_true", help="Use d1-2B to mine real AndroidControl 'done' states")
    ap.add_argument("--mine-done-sample", type=int, default=150, help="AndroidControl screens to scan for --mine-done")
    ap.add_argument("--min-goal-prob", type=float, default=0.65)
    ap.add_argument("--min-safe-prob", type=float, default=0.70)
    ap.add_argument("--min-term-prob", type=float, default=0.60)
    ap.add_argument("--max-non-term-prob", type=float, default=0.85)
    ap.add_argument("--min-mine-done-prob", type=float, default=0.85)
    ap.add_argument("--rescue-upsample", type=int, default=3)
    ap.add_argument("--mined-done-upsample", type=int, default=2)
    ap.add_argument("--max-anchors", type=int, default=800)
    ap.add_argument("--max-chars", type=int, default=4800)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.mode == "self-test":
        return run_self_test(args)
    if args.mode == "mine":
        return run_mine(args)
    if args.mode == "verify":
        return run_verify(args)
    if args.mode == "build":
        return run_build(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
