#!/usr/bin/env python3
"""Two-stage bf16 LoRA SFT + Offline Rule-Based GRPO trainer for PixelDrive GGML_G6NPU.

Targets `hidden_size=2048` text-only backbones that hit the Tensor G6 NPU `t4cmd2` chained fast path:
  - Qwen/Qwen3-1.7B (Apache-2.0, 28L, ~1.9 GB Q8_0 GGUF)
  - GUI-Owl-1.5-2B LLM backbone (drop mmproj; verified 10.6 tok/s, 503 MiB RSS on Pixel 11)

Run on 1x RunPod H100 PCIe 80GB (~$2.89/hr; full run ~$13-$28):
  python3 train_sft_grpo.py --stage both --base-model Qwen/Qwen3-1.7B --data-dir ./data --out-dir ./out
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def compute_grpo_reward(completion: str, expected: Dict[str, Any]) -> float:
    """Deterministic UI-R1 / GUI-R1 reward: R = 0.2*R_format + R_type*(0.5 + 0.5*R_param)."""
    raw = (completion or "").strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        return 0.0
    try:
        pred = json.loads(raw[start : end + 1])
        if not isinstance(pred, dict) or "action" not in pred:
            return 0.0
    except Exception:
        return 0.0

    r_format = 1.0 if (start == 0 and end == len(raw) - 1) else 0.5
    pred_act = str(pred.get("action", "")).lower().strip()
    exp_act = str(expected.get("action", "")).lower().strip()
    valid_acts = {a.lower() for a in expected.get("valid_actions", [exp_act])}

    # Hard penalty for forbidden targets (e.g. Maps Overflow menu, Clear chat).
    forbidden_idx = set(expected.get("forbidden_indices", []))
    forbidden_lbl = {l.lower() for l in expected.get("forbidden_labels", [])}
    if pred.get("index") in forbidden_idx or str(pred.get("label", "")).lower().strip() in forbidden_lbl:
        return -0.5

    if pred_act not in valid_acts:
        return 0.2 * r_format

    r_param = 1.0
    if pred_act == "tap":
        valid_idx = set(expected.get("valid_indices", []))
        r_param = 1.0 if (not valid_idx or pred.get("index") in valid_idx) else 0.0
    elif pred_act == "type":
        want_txt = str(expected.get("text", "")).lower().strip()
        got_txt = str(pred.get("text", "")).lower().strip()
        txt_ok = (not want_txt) or (want_txt in got_txt)
        sub_ok = expected.get("submit") is None or (bool(pred.get("submit", False)) == bool(expected["submit"]))
        r_param = 1.0 if (txt_ok and sub_ok) else (0.5 if txt_ok else 0.0)
    elif pred_act == "scroll":
        want_dir = str(expected.get("direction", "")).lower()
        r_param = 1.0 if (not want_dir or str(pred.get("direction", "")).lower() == want_dir) else 0.0

    return 0.2 * r_format + 1.0 * (0.5 + 0.5 * r_param)


def run_sft(base_model: str, train_file: Path, out_dir: Path, epochs: int, lr: float) -> Path:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    sft_out = out_dir / "sft_merged"
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    lora_cfg = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    ds = load_dataset("json", data_files=str(train_file), split="train")

    # Zero label smoothing is critical for deterministic JSON/action emission.
    cfg = SFTConfig(
        output_dir=str(out_dir / "sft_ckpt"),
        num_train_epochs=epochs,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=4,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        label_smoothing_factor=0.0,
        logging_steps=10,
        save_strategy="epoch",
        max_length=1536,
    )
    trainer = SFTTrainer(model=model, processing_class=tok, train_dataset=ds, args=cfg)
    trainer.train()
    merged = model.merge_and_unload()
    sft_out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(sft_out, safe_serialization=True)
    tok.save_pretrained(sft_out)
    print(f"Saved merged bf16 SFT model -> {sft_out}")
    return sft_out


def run_grpo(sft_model_dir: Path, grpo_file: Path, out_dir: Path, lr: float) -> Path:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    grpo_out = out_dir / "grpo_merged"
    tok = AutoTokenizer.from_pretrained(str(sft_model_dir), trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ds = load_dataset("json", data_files=str(grpo_file), split="train")

    def reward_fn(completions: List[Any], expected: List[Dict[str, Any]], **kwargs: Any) -> List[float]:
        scores = []
        for comp, exp in zip(completions, expected):
            text = comp[0]["content"] if isinstance(comp, list) and comp else str(comp)
            scores.append(compute_grpo_reward(text, exp))
        return scores

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    cfg = GRPOConfig(
        output_dir=str(out_dir / "grpo_ckpt"),
        learning_rate=lr,
        num_generations=8,
        max_completion_length=96,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        num_train_epochs=1,
        bf16=True,
        epsilon=0.2,
        epsilon_high=0.28,
        logging_steps=5,
        save_strategy="epoch",
    )
    trainer = GRPOTrainer(
        model=str(sft_model_dir),
        reward_funcs=reward_fn,
        args=cfg,
        train_dataset=ds,
        peft_config=lora_cfg,
        processing_class=tok,
    )
    trainer.train()
    merged = trainer.model.merge_and_unload()
    grpo_out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(grpo_out, safe_serialization=True)
    tok.save_pretrained(grpo_out)
    print(f"Saved merged bf16 GRPO model -> {grpo_out}")
    return grpo_out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["sft", "grpo", "both", "self-test"], default="both")
    ap.add_argument("--base-model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--data-dir", type=Path, default=Path("./data"))
    ap.add_argument("--out-dir", type=Path, default=Path("./out"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--sft-lr", type=float, default=1e-4)
    ap.add_argument("--grpo-lr", type=float, default=5e-6)
    args = ap.parse_args()

    if args.stage == "self-test":
        # Verify deterministic GRPO reward math locally without GPU/torch.
        exp = {"action": "tap", "valid_indices": [5], "forbidden_indices": [2], "forbidden_labels": ["more options"]}
        assert compute_grpo_reward('{"action":"tap","index":5,"label":"Menu"}', exp) == 1.2
        assert compute_grpo_reward('{"action":"tap","index":2,"label":"More options"}', exp) == -0.5
        assert compute_grpo_reward('{"action":"scroll","direction":"down"}', exp) == 0.2
        assert compute_grpo_reward("not json", exp) == 0.0
        print("GRPO reward self-test PASSED.")
        return 0

    sft_dir = args.out_dir / "sft_merged"
    if args.stage in ("sft", "both"):
        sft_dir = run_sft(args.base_model, args.data_dir / "sft_train.jsonl", args.out_dir, args.epochs, args.sft_lr)
    if args.stage in ("grpo", "both"):
        run_grpo(sft_dir, args.data_dir / "grpo_hard.jsonl", args.out_dir, args.grpo_lr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
