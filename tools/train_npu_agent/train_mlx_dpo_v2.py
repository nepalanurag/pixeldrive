#!/usr/bin/env python3
"""Native MLX DPO + NLL (RPO) LoRA Trainer for distill_v2/mlx_gemma4_e2b/dpo_clean.jsonl.

Memory-safe single-model design (16 GiB M4):
- Precomputes frozen reference log-probabilities once from the Stage-1 SFT adapter.
- Optimizes L = softplus(-beta * ((pi_c - ref_c) - (pi_r - ref_r))) + sft_weight * nll(chosen).
- Uses the exact SYSTEM_PROMPT from train_final.jsonl and enable_thinking=False for Gemma 4.
- Calls mx.clear_cache() every 25 steps and saves mlx-lm-compatible adapters.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import resource
import time
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def tokenize_pair(
    tok: Any,
    sys_prompt: str,
    pair: dict[str, Any],
    max_seq_length: int,
) -> dict[str, Any] | None:
    msgs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": str(pair["prompt"]).strip()},
    ]
    prompt_text = tok.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
    eos_id = getattr(tok, "eos_token_id", None)

    chosen_ids = tok.encode(str(pair["chosen"]).strip(), add_special_tokens=False)
    rejected_ids = tok.encode(str(pair["rejected"]).strip(), add_special_tokens=False)
    if eos_id is not None:
        if not chosen_ids or chosen_ids[-1] != eos_id:
            chosen_ids = chosen_ids + [eos_id]
        if not rejected_ids or rejected_ids[-1] != eos_id:
            rejected_ids = rejected_ids + [eos_id]

    if not prompt_ids or not chosen_ids or not rejected_ids:
        return None
    if len(prompt_ids) + max(len(chosen_ids), len(rejected_ids)) > max_seq_length:
        return None
    if chosen_ids == rejected_ids:
        return None

    return {
        "id": pair.get("id", ""),
        "prompt_len": len(prompt_ids),
        "chosen_full": prompt_ids + chosen_ids,
        "rejected_full": prompt_ids + rejected_ids,
        "chosen_comp": chosen_ids,
        "rejected_comp": rejected_ids,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/gemma-4-e2b-it-4bit")
    ap.add_argument("--train-ref", type=Path, default=Path("tools/train_npu_agent/data/distill_v2/train_final.jsonl"))
    ap.add_argument("--dpo-file", type=Path, default=Path("tools/train_npu_agent/data/distill_v2/mlx_gemma4_e2b/dpo_clean.jsonl"))
    ap.add_argument("--resume-adapter-dir", type=Path, required=True)
    ap.add_argument("--out-adapter-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--sft-weight", type=float, default=0.25)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--max-seq-length", type=int, default=1536)
    ap.add_argument("--report-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stats-out", type=Path, default=None)
    args = ap.parse_args()

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map
    from mlx_lm import load
    from mlx_lm.tuner.utils import load_adapters, print_trainable_parameters

    t0_all = time.monotonic()
    with args.train_ref.open("r", encoding="utf-8") as f:
        sys_prompt = json.loads(f.readline())["messages"][0]["content"]

    pairs = load_jsonl(args.dpo_file)
    print(f"[dpo_v2] Loaded {len(pairs)} pairs from {args.dpo_file}", flush=True)

    model, tokenizer = load(args.model)
    model.freeze()
    load_adapters(model, str(args.resume_adapter_dir))
    print_trainable_parameters(model)

    trainable_flat = tree_flatten(model.trainable_parameters())
    assert len(trainable_flat) > 0, "No trainable LoRA params after load_adapters!"

    tokenized: list[dict[str, Any]] = []
    for p in pairs:
        t = tokenize_pair(tokenizer, sys_prompt, p, args.max_seq_length)
        if t is not None:
            tokenized.append(t)
    print(f"[dpo_v2] Tokenized {len(tokenized)}/{len(pairs)} pairs (max_seq={args.max_seq_length})", flush=True)
    assert tokenized, "Zero tokenized DPO pairs!"

    def seq_logprob(m: Any, full_ids: list[int], comp_ids: list[int], prompt_len: int):
        x = mx.array([full_ids], dtype=mx.int32)
        logits = m(x)[0]
        comp_logits = logits[prompt_len - 1 : len(full_ids) - 1, :]
        log_probs = comp_logits - mx.logsumexp(comp_logits, axis=-1, keepdims=True)
        targets = mx.array(comp_ids, dtype=mx.int32)[:, None]
        token_logps = mx.take_along_axis(log_probs, targets, axis=-1).squeeze(-1)
        return mx.sum(token_logps), -mx.mean(token_logps)

    print("[dpo_v2] Precomputing frozen reference log-probs...", flush=True)
    t_ref = time.monotonic()
    for idx, item in enumerate(tokenized, start=1):
        rc, _ = seq_logprob(model, item["chosen_full"], item["chosen_comp"], item["prompt_len"])
        rr, _ = seq_logprob(model, item["rejected_full"], item["rejected_comp"], item["prompt_len"])
        mx.eval(rc, rr)
        item["ref_c"] = float(rc.item())
        item["ref_r"] = float(rr.item())
        if idx % 25 == 0:
            mx.clear_cache()
    print(f"[dpo_v2] Ref log-probs cached in {time.monotonic() - t_ref:.1f}s", flush=True)

    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=0.01)

    def pair_loss_fn(m: Any, item: dict[str, Any]):
        pi_c, nll_c = seq_logprob(m, item["chosen_full"], item["chosen_comp"], item["prompt_len"])
        pi_r, _ = seq_logprob(m, item["rejected_full"], item["rejected_comp"], item["prompt_len"])
        margin = args.beta * ((pi_c - item["ref_c"]) - (pi_r - item["ref_r"]))
        dpo_loss = mx.logaddexp(mx.array(0.0, dtype=margin.dtype), -margin)
        return dpo_loss + args.sft_weight * nll_c, (dpo_loss, nll_c, margin)

    loss_and_grad = nn.value_and_grad(model, pair_loss_fn)

    rng = random.Random(args.seed)
    order: list[dict[str, Any]] = []
    grad_accum = max(1, args.grad_accum)

    def next_item() -> dict[str, Any]:
        if not order:
            order.extend(tokenized)
            rng.shuffle(order)
        return order.pop()

    t_train = time.monotonic()
    run_loss = run_dpo = run_nll = run_margin = run_acc = 0.0
    history: list[dict[str, Any]] = []

    for step in range(1, args.steps + 1):
        accum_grads = None
        s_loss = s_dpo = s_nll = s_margin = s_acc = 0.0
        for _ in range(grad_accum):
            item = next_item()
            (lv, (dv, nv, mv)), grads = loss_and_grad(model, item)
            mx.eval(lv, dv, nv, mv, grads)
            if accum_grads is None:
                accum_grads = grads
            else:
                accum_grads = tree_map(lambda a, b: a + b, accum_grads, grads)
            s_loss += float(lv.item()) / grad_accum
            s_dpo += float(dv.item()) / grad_accum
            s_nll += float(nv.item()) / grad_accum
            ms = float(mv.item())
            s_margin += ms / grad_accum
            s_acc += (1.0 if ms > 0.0 else 0.0) / grad_accum

        accum_grads = tree_map(lambda g: g / float(grad_accum), accum_grads)
        if args.max_grad_norm > 0:
            sq = sum(mx.sum(g * g) for _, g in tree_flatten(accum_grads))
            gnorm = mx.sqrt(sq + 1e-8)
            coef = mx.minimum(mx.array(1.0), mx.array(args.max_grad_norm) / gnorm)
            accum_grads = tree_map(lambda g: g * coef, accum_grads)

        optimizer.update(model, accum_grads)
        mx.eval(model.parameters(), optimizer.state)

        if step % 25 == 0:
            mx.clear_cache()

        run_loss += s_loss
        run_dpo += s_dpo
        run_nll += s_nll
        run_margin += s_margin
        run_acc += s_acc

        if step % args.report_every == 0 or step == args.steps:
            denom = args.report_every if step % args.report_every == 0 else (step % args.report_every)
            rec = {
                "step": step,
                "elapsed_s": round(time.monotonic() - t_train, 1),
                "loss": round(run_loss / denom, 4),
                "dpo": round(run_dpo / denom, 4),
                "nll": round(run_nll / denom, 4),
                "margin": round(run_margin / denom, 4),
                "pref_acc_pct": round(100.0 * run_acc / denom, 1),
            }
            history.append(rec)
            print(
                f"[dpo_v2] step {step:3d}/{args.steps} ({rec['elapsed_s']:5.1f}s) | "
                f"loss={rec['loss']:.4f} dpo={rec['dpo']:.4f} nll={rec['nll']:.4f} "
                f"margin={rec['margin']:+.4f} pref_acc={rec['pref_acc_pct']:5.1f}%",
                flush=True,
            )
            run_loss = run_dpo = run_nll = run_margin = run_acc = 0.0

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

    stats = {
        "pairs_total": len(pairs),
        "pairs_tokenized": len(tokenized),
        "steps": args.steps,
        "elapsed_s": round(time.monotonic() - t0_all, 1),
        "peak_mlx_gb": round(mx.get_peak_memory() / 1e9, 2),
        "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2),
        "history": history,
    }
    print(f"[dpo_v2] Saved {len(adapter_weights)} tensors -> {args.out_adapter_dir} | peak_mlx={stats['peak_mlx_gb']}GB", flush=True)
    if args.stats_out:
        args.stats_out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    del model, tokenizer
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
