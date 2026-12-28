#!/usr/bin/env python3
"""$0 Local Apple Silicon (M4 16 GiB) Native MLX DPO + NLL (RPO) LoRA Trainer for PixelDrive.

Applies explicit negative preference gradients against forbidden UI traps (`More options`,
profile avatars, `Like`, promoted ads, premature `done` on `checked=true` switches, re-tapping
already-off switches, missing `submit:true`) directly on top of a trained MLX LoRA adapter.

Memory-safe design (16 GiB M4):
  - Precomputes frozen reference log-probabilities (`ref_chosen_logp`, `ref_rejected_logp`) once
    before training so only ONE 4-bit quantized model ever resides in unified memory.
  - Optimizes `L = softplus(-beta * ((pi_c - ref_c) - (pi_r - ref_r))) + sft_weight * nll(chosen)`
    with gradient accumulation and global norm clipping, saving 100% `mlx-lm`-compatible
    `adapters.safetensors` + `adapter_config.json`.

Usage:
  # 1. Offline pair build + leak-free self-test (no Metal GPU needed):
  python3 tools/train_npu_agent/train_mlx_dpo.py --mode self-test

  # 2. Run local M4 DPO refinement from Stage-2 adapter:
  .venv_mlx/bin/python tools/train_npu_agent/train_mlx_dpo.py \
      --mode train \
      --resume-adapter-dir tools/train_npu_agent/out/mlx/qwen3-1.7b_stage2_adapters \
      --out-adapter-dir tools/train_npu_agent/out/mlx/qwen3-1.7b_dpo_adapters \
      --steps 80 --lr 5e-6 --beta 0.1 --sft-weight 0.25
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from prepare_dataset import (
    SYSTEM_PROMPT,
    canonical_action_str,
    format_user_prompt,
    load_jsonl,
    write_jsonl,
)
from rft_d1_pipeline import (
    collect_heldout_prompts,
    format_chat_prompt,
    normalize_candidate_json,
)
from train_mlx_local import MODEL_PRESETS, ensure_mlx_lm_available


def dpo_loss_scalar(
    pi_c: float,
    pi_r: float,
    ref_c: float,
    ref_r: float,
    beta: float,
    chosen_nll: float,
    sft_weight: float,
) -> Tuple[float, float]:
    """Pure-Python reference implementation of RPO/DPO+NLL loss for offline self-tests."""
    margin = beta * ((pi_c - ref_c) - (pi_r - ref_r))
    # Numerically stable -log(sigmoid(margin)) = log(1 + exp(-margin))
    if margin >= 0:
        dpo = math.log1p(math.exp(-margin))
    else:
        dpo = -margin + math.log1p(math.exp(margin))
    return dpo + sft_weight * chosen_nll, margin


def build_dpo_pairs(
    data_dir: Path,
    base_mlx_dir: Path,
    max_chars: int = 4800,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build leak-free (prompt, chosen, rejected) pairs from on-policy rollouts + contrastive traps."""
    heldout = collect_heldout_prompts(base_mlx_dir)
    pairs: List[Dict[str, Any]] = []
    seen_triples: Set[Tuple[str, str, str]] = set()
    source_counts = Counter()
    skipped_leak = 0
    skipped_long = 0

    def add_pair(
        pair_id: str,
        source: str,
        category: str,
        prompt_msgs: List[Dict[str, str]],
        chosen_raw: str,
        rejected_raw: str,
    ) -> None:
        nonlocal skipped_leak, skipped_long
        chosen = normalize_candidate_json(chosen_raw)
        rejected = normalize_candidate_json(rejected_raw)
        if not chosen or not rejected or chosen == rejected:
            return
        user_prompt = next((m["content"] for m in prompt_msgs if m.get("role") == "user"), "")
        if not user_prompt or user_prompt in heldout:
            skipped_leak += 1
            return
        total_chars = sum(len(m.get("content", "")) for m in prompt_msgs) + max(len(chosen), len(rejected))
        if total_chars > max_chars:
            skipped_long += 1
            return
        triple = (user_prompt, chosen, rejected)
        if triple in seen_triples:
            return
        seen_triples.add(triple)
        pairs.append({
            "id": pair_id,
            "source": source,
            "category": category,
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "chosen": chosen,
            "rejected": rejected,
        })
        source_counts[source] += 1

    # 1. On-policy pairs from rft_rollouts.jsonl (rft_rescued + still_hard with ref).
    rollouts_path = data_dir / "rft_rollouts.jsonl"
    if rollouts_path.exists():
        for row in load_jsonl(rollouts_path):
            status = row.get("status")
            greedy = row.get("greedy_canonical")
            if not greedy:
                continue
            if status == "rft_rescued" and row.get("winner_canonical"):
                add_pair(
                    pair_id=f"onpolicy_{row['id']}",
                    source="onpolicy_rft_rescued",
                    category=str(row.get("category", "general")),
                    prompt_msgs=row["prompt"],
                    chosen_raw=row["winner_canonical"],
                    rejected_raw=greedy,
                )
            elif status == "still_hard" and row.get("reference_action"):
                add_pair(
                    pair_id=f"hardref_{row['id']}",
                    source="onpolicy_hard_ref",
                    category=str(row.get("category", "general")),
                    prompt_msgs=row["prompt"],
                    chosen_raw=row["reference_action"],
                    rejected_raw=greedy,
                )

    # 2. Explicit forbidden-trap & behavioral contrastive pairs from pixeldrive_contrastive_rft.jsonl.
    ctr_path = data_dir / "pixeldrive_contrastive_rft.jsonl"
    if ctr_path.exists():
        for row in load_jsonl(ctr_path):
            if not row.get("goal") or not row.get("action"):
                continue
            chosen = canonical_action_str(row["action"])
            user_prompt = format_user_prompt(row)
            prompt_msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
            elems_by_i = {el["i"]: el for el in (row.get("elements") or [])}
            exp = row.get("expected") or {}

            # 2a. Every explicit forbidden index becomes a negative preference target.
            for f_idx in exp.get("forbidden_indices") or []:
                el = elems_by_i.get(f_idx)
                rej_obj: Dict[str, Any] = {"action": "tap", "index": f_idx}
                if el and el.get("label"):
                    rej_obj["label"] = el["label"]
                add_pair(
                    pair_id=f"ctr_forb_{row['id']}_{f_idx}",
                    source="contrastive_forbidden",
                    category=str(row.get("category", "hard_negative")),
                    prompt_msgs=prompt_msgs,
                    chosen_raw=chosen,
                    rejected_raw=canonical_action_str(rej_obj),
                )

            # 2b. Switch checked=true turn-off -> penalize premature `done`.
            if str(row.get("id", "")).startswith("ctr_switch_off_"):
                sw_label = next(
                    (el["label"] for el in (row.get("elements") or []) if el.get("kind") == "switch"),
                    "Setting",
                )
                add_pair(
                    pair_id=f"ctr_premature_done_{row['id']}",
                    source="contrastive_switch_on",
                    category="settings",
                    prompt_msgs=prompt_msgs,
                    chosen_raw=chosen,
                    rejected_raw=canonical_action_str({"action": "done", "text": f"{sw_label} is turned off."}),
                )

            # 2c. Search submit:true -> penalize omitting submit:true.
            act_obj = row["action"]
            if act_obj.get("action") == "type" and act_obj.get("submit") is True:
                no_sub = {k: v for k, v in act_obj.items() if k != "submit"}
                add_pair(
                    pair_id=f"ctr_nosubmit_{row['id']}",
                    source="contrastive_submit",
                    category="messaging",
                    prompt_msgs=prompt_msgs,
                    chosen_raw=chosen,
                    rejected_raw=canonical_action_str(no_sub),
                )

            # 2d. No-results termination -> penalize re-typing the query into search box.
            if str(row.get("id", "")).startswith("ctr_no_results_"):
                edit_el = next((el for el in (row.get("elements") or []) if el.get("kind") == "edit"), None)
                rej_type = {"action": "type", "text": "query"}
                if edit_el:
                    rej_type["index"] = edit_el["i"]
                add_pair(
                    pair_id=f"ctr_retype_{row['id']}",
                    source="contrastive_termination",
                    category="termination",
                    prompt_msgs=prompt_msgs,
                    chosen_raw=chosen,
                    rejected_raw=canonical_action_str(rej_type),
                )

    # 3. Already-off / already-on switch termination pairs from pixeldrive_edge_cases.jsonl
    #    (prevents regressing `settings_already_off_done` by penalizing re-tapping an already-satisfied switch).
    edge_path = data_dir / "pixeldrive_edge_cases.jsonl"
    if edge_path.exists():
        for row in load_jsonl(edge_path):
            if not row.get("goal") or not row.get("action"):
                continue
            act_obj = row["action"]
            user_prompt = format_user_prompt(row)
            prompt_msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
            chosen = canonical_action_str(act_obj)
            if row.get("category") == "termination_done":
                for el in row.get("elements") or []:
                    if el.get("kind") == "switch":
                        add_pair(
                            pair_id=f"edge_retap_{row['id']}",
                            source="edge_already_done_switch",
                            category="termination",
                            prompt_msgs=prompt_msgs,
                            chosen_raw=chosen,
                            rejected_raw=canonical_action_str({"action": "tap", "index": el["i"], "label": el["label"]}),
                        )
            elif act_obj.get("action") == "type" and act_obj.get("submit") is True:
                no_sub = {k: v for k, v in act_obj.items() if k != "submit"}
                add_pair(
                    pair_id=f"edge_nosubmit_{row['id']}",
                    source="edge_submit",
                    category="messaging",
                    prompt_msgs=prompt_msgs,
                    chosen_raw=chosen,
                    rejected_raw=canonical_action_str(no_sub),
                )

    rng = random.Random(seed)
    rng.shuffle(pairs)

    # Strict leak assertion against all held-out prompts.
    pair_prompts = {p["prompt"][1]["content"] for p in pairs}
    overlap = pair_prompts & heldout
    assert not overlap, f"DPO preference pair leakage detected: {len(overlap)} prompts"

    stats = {
        "total_pairs": len(pairs),
        "unique_prompts": len(pair_prompts),
        "source_counts": dict(source_counts),
        "skipped_leak": skipped_leak,
        "skipped_long": skipped_long,
        "heldout_overlap": len(overlap),
    }
    return pairs, stats


def tokenize_pair(tokenizer: Any, pair: Dict[str, Any], max_seq_length: int) -> Optional[Dict[str, Any]]:
    """Tokenize (prompt, chosen, rejected) with exact prompt boundary index."""
    prompt_text = format_chat_prompt(tokenizer, pair["prompt"])
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    eos_id = getattr(tokenizer, "eos_token_id", None)

    chosen_ids = tokenizer.encode(pair["chosen"], add_special_tokens=False)
    rejected_ids = tokenizer.encode(pair["rejected"], add_special_tokens=False)
    if eos_id is not None:
        if not chosen_ids or chosen_ids[-1] != eos_id:
            chosen_ids = chosen_ids + [eos_id]
        if not rejected_ids or rejected_ids[-1] != eos_id:
            rejected_ids = rejected_ids + [eos_id]

    if not prompt_ids or not chosen_ids or not rejected_ids:
        return None
    if len(prompt_ids) + max(len(chosen_ids), len(rejected_ids)) > max_seq_length:
        return None

    return {
        "id": pair["id"],
        "source": pair["source"],
        "prompt_len": len(prompt_ids),
        "chosen_full": prompt_ids + chosen_ids,
        "rejected_full": prompt_ids + rejected_ids,
        "chosen_comp": chosen_ids,
        "rejected_comp": rejected_ids,
    }


def run_train_dpo(args: argparse.Namespace) -> int:
    ensure_mlx_lm_available()
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map
    from mlx_lm import load
    from mlx_lm.tuner.utils import load_adapters, print_trainable_parameters

    pairs, stats = build_dpo_pairs(
        data_dir=args.data_dir,
        base_mlx_dir=args.base_mlx_dir,
        max_chars=args.max_chars,
        seed=args.seed,
    )
    write_jsonl(args.pairs_out, pairs)
    print(f"[dpo] Built pairs: {json.dumps(stats)}")
    if not pairs:
        raise RuntimeError("No DPO preference pairs were built.")

    model_id = args.model or MODEL_PRESETS[args.preset]
    if not args.resume_adapter_dir.exists():
        raise FileNotFoundError(f"Resume adapter dir not found: {args.resume_adapter_dir}")

    print(f"[dpo] Loading {model_id} + {args.resume_adapter_dir}...")
    model, tokenizer = load(model_id)
    model.freeze()
    load_adapters(model, str(args.resume_adapter_dir))
    print_trainable_parameters(model)

    trainable_flat = tree_flatten(model.trainable_parameters())
    assert len(trainable_flat) > 0, "No trainable LoRA parameters found after load_adapters!"

    tokenized: List[Dict[str, Any]] = []
    for p in pairs:
        tok = tokenize_pair(tokenizer, p, max_seq_length=args.max_seq_length)
        if tok is not None:
            tokenized.append(tok)
    print(f"[dpo] Tokenized {len(tokenized)}/{len(pairs)} pairs within max_seq_length={args.max_seq_length}.")
    if not tokenized:
        raise RuntimeError("All DPO pairs exceeded max_seq_length or failed tokenization.")

    def seq_logprob(m: Any, full_ids: List[int], comp_ids: List[int], prompt_len: int) -> Tuple[Any, Any]:
        x = mx.array([full_ids], dtype=mx.int32)
        logits = m(x)[0]  # (L, V)
        comp_logits = logits[prompt_len - 1 : len(full_ids) - 1, :]  # (C, V)
        log_probs = comp_logits - mx.logsumexp(comp_logits, axis=-1, keepdims=True)
        targets = mx.array(comp_ids, dtype=mx.int32)[:, None]
        token_logps = mx.take_along_axis(log_probs, targets, axis=-1).squeeze(-1)
        return mx.sum(token_logps), -mx.mean(token_logps)

    # 1. Precompute frozen reference log-probabilities once (zero second-model memory overhead).
    print("[dpo] Precomputing reference log-probs from Stage-2 adapter...")
    t_ref = time.perf_counter()
    for item in tokenized:
        ref_c, _ = seq_logprob(model, item["chosen_full"], item["chosen_comp"], item["prompt_len"])
        ref_r, _ = seq_logprob(model, item["rejected_full"], item["rejected_comp"], item["prompt_len"])
        mx.eval(ref_c, ref_r)
        item["ref_c"] = float(ref_c.item())
        item["ref_r"] = float(ref_r.item())
    print(f"[dpo] Reference log-probs cached in {time.perf_counter() - t_ref:.1f}s.")

    # 2. DPO + NLL (RPO) training loop with gradient accumulation and global norm clipping.
    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=0.01)

    def pair_loss_fn(m: Any, item: Dict[str, Any]) -> Tuple[Any, Tuple[Any, Any, Any]]:
        pi_c, nll_c = seq_logprob(m, item["chosen_full"], item["chosen_comp"], item["prompt_len"])
        pi_r, _ = seq_logprob(m, item["rejected_full"], item["rejected_comp"], item["prompt_len"])
        margin = args.beta * ((pi_c - item["ref_c"]) - (pi_r - item["ref_r"]))
        dpo_loss = mx.logaddexp(mx.array(0.0, dtype=margin.dtype), -margin)
        total = dpo_loss + args.sft_weight * nll_c
        return total, (dpo_loss, nll_c, margin)

    loss_and_grad = nn.value_and_grad(model, pair_loss_fn)

    rng = random.Random(args.seed)
    order: List[Dict[str, Any]] = []
    grad_accum = max(1, args.grad_accum)
    t_train = time.perf_counter()

    def next_item() -> Dict[str, Any]:
        if not order:
            order.extend(tokenized)
            rng.shuffle(order)
        return order.pop()

    print(
        f"[dpo] Starting {args.steps} optimizer steps (grad_accum={grad_accum}, "
        f"lr={args.lr}, beta={args.beta}, sft_weight={args.sft_weight})..."
    )
    running_loss = 0.0
    running_dpo = 0.0
    running_nll = 0.0
    running_margin = 0.0
    running_acc = 0.0

    for step in range(1, args.steps + 1):
        accum_grads = None
        step_loss = 0.0
        step_dpo = 0.0
        step_nll = 0.0
        step_margin = 0.0
        step_acc = 0.0

        for _ in range(grad_accum):
            item = next_item()
            (loss_val, (dpo_val, nll_val, margin_val)), grads = loss_and_grad(model, item)
            mx.eval(loss_val, dpo_val, nll_val, margin_val, grads)

            if accum_grads is None:
                accum_grads = grads
            else:
                accum_grads = tree_map(lambda a, b: a + b, accum_grads, grads)

            step_loss += float(loss_val.item()) / grad_accum
            step_dpo += float(dpo_val.item()) / grad_accum
            step_nll += float(nll_val.item()) / grad_accum
            m_scalar = float(margin_val.item())
            step_margin += m_scalar / grad_accum
            step_acc += (1.0 if m_scalar > 0.0 else 0.0) / grad_accum

        accum_grads = tree_map(lambda g: g / float(grad_accum), accum_grads)
        # Global gradient norm clipping for stability.
        if args.max_grad_norm > 0:
            grad_sq_sum = sum(mx.sum(g * g) for _, g in tree_flatten(accum_grads))
            grad_norm = mx.sqrt(grad_sq_sum + 1e-8)
            clip_coef = mx.minimum(mx.array(1.0), mx.array(args.max_grad_norm) / grad_norm)
            accum_grads = tree_map(lambda g: g * clip_coef, accum_grads)

        optimizer.update(model, accum_grads)
        mx.eval(model.parameters(), optimizer.state)

        running_loss += step_loss
        running_dpo += step_dpo
        running_nll += step_nll
        running_margin += step_margin
        running_acc += step_acc

        if step % args.report_every == 0 or step == args.steps:
            denom = args.report_every if step % args.report_every == 0 else (step % args.report_every)
            elapsed = time.perf_counter() - t_train
            print(
                f"[dpo] step {step:3d}/{args.steps} ({elapsed:5.1f}s) | "
                f"loss={running_loss / denom:.4f} | dpo={running_dpo / denom:.4f} | "
                f"nll={running_nll / denom:.4f} | margin={running_margin / denom:+.4f} | "
                f"pref_acc={100.0 * running_acc / denom:5.1f}%"
            )
            running_loss = running_dpo = running_nll = running_margin = running_acc = 0.0

    # 3. Save mlx_lm-compatible adapters.safetensors + adapter_config.json.
    args.out_adapter_dir.mkdir(parents=True, exist_ok=True)
    adapter_weights = dict(tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(str(args.out_adapter_dir / "adapters.safetensors"), adapter_weights)
    cfg = json.loads((args.resume_adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    cfg["adapter_path"] = str(args.out_adapter_dir)
    cfg["resume_adapter_file"] = str(args.resume_adapter_dir / "adapters.safetensors")
    cfg["dpo_beta"] = args.beta
    cfg["dpo_sft_weight"] = args.sft_weight
    cfg["dpo_steps"] = args.steps
    cfg["learning_rate"] = args.lr
    (args.out_adapter_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=4), encoding="utf-8")
    print(f"[dpo] Saved MLX-compatible DPO adapter ({len(adapter_weights)} tensors) -> {args.out_adapter_dir}")

    del model, tokenizer
    gc.collect()
    return 0


def run_self_test(args: argparse.Namespace) -> int:
    """100% offline verification of DPO loss math and leak-free preference pair construction."""
    # 1. Verify DPO loss directionality (positive margin < log(2), negative margin > log(2)).
    loss_pos, m_pos = dpo_loss_scalar(pi_c=-1.0, pi_r=-4.0, ref_c=-2.0, ref_r=-2.0, beta=0.1, chosen_nll=0.2, sft_weight=0.25)
    loss_neg, m_neg = dpo_loss_scalar(pi_c=-4.0, pi_r=-1.0, ref_c=-2.0, ref_r=-2.0, beta=0.1, chosen_nll=0.2, sft_weight=0.25)
    assert m_pos > 0 and m_neg < 0 and loss_pos < loss_neg, "DPO loss directionality failed"

    # 2. Build real preference pairs from local workspace and verify hygiene + zero leakage.
    pairs, stats = build_dpo_pairs(
        data_dir=args.data_dir,
        base_mlx_dir=args.base_mlx_dir,
        max_chars=args.max_chars,
        seed=args.seed,
    )
    assert len(pairs) > 0, "Expected non-empty DPO pairs"
    assert stats["heldout_overlap"] == 0, "Leakage into held-out splits detected"
    for p in pairs:
        assert p["chosen"] != p["rejected"]
        c_obj = json.loads(p["chosen"])
        r_obj = json.loads(p["rejected"])
        assert list(c_obj.keys())[0] == "action"
        assert list(r_obj.keys())[0] == "action"

    write_jsonl(args.pairs_out, pairs)
    print(f"MLX DPO self-test PASSED: {json.dumps(stats)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="PixelDrive Local M4 MLX DPO + NLL (RPO) LoRA Trainer")
    ap.add_argument("--mode", choices=["self-test", "train"], default="self-test")
    ap.add_argument("--preset", choices=sorted(MODEL_PRESETS.keys()), default="qwen3-1.7b")
    ap.add_argument("--model", default=None, help="Override base MLX model ID")
    ap.add_argument("--data-dir", type=Path, default=SCRIPT_DIR / "data")
    ap.add_argument("--base-mlx-dir", type=Path, default=SCRIPT_DIR / "data" / "mlx_stage2")
    ap.add_argument("--pairs-out", type=Path, default=SCRIPT_DIR / "data" / "dpo_pairs.jsonl")
    ap.add_argument(
        "--resume-adapter-dir",
        type=Path,
        default=SCRIPT_DIR / "out" / "mlx" / "qwen3-1.7b_stage2_adapters",
    )
    ap.add_argument(
        "--out-adapter-dir",
        type=Path,
        default=SCRIPT_DIR / "out" / "mlx" / "qwen3-1.7b_dpo_adapters",
    )
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--sft-weight", type=float, default=0.25)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--max-seq-length", type=int, default=1536)
    ap.add_argument("--max-chars", type=int, default=4800)
    ap.add_argument("--report-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.mode == "self-test":
        return run_self_test(args)
    if args.mode == "train":
        return run_train_dpo(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
