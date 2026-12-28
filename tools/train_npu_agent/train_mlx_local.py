#!/usr/bin/env python3
"""Local Apple Silicon (M4 16 GiB) MLX QLoRA distillation & offline eval runner for PixelDrive.

Trains compact phone-use student models (270M to 1.7B) in PixelDrive's exact zero-whitespace
JSON action protocol using `mlx-lm`, and scores them deterministically with `compute_grpo_reward`.

Presets:
  - gemma3-270m : mlx-community/gemma-3-270m-it-4bit  (~170 MB 4-bit; ultra-fast ~300M prototype)
  - qwen3-0.6b  : mlx-community/Qwen3-0.6B-4bit       (~350 MB 4-bit; strong JSON router)
  - qwen3-1.7b  : mlx-community/Qwen3-1.7B-4bit       (~1.0 GB 4-bit; matches Tensor G6 NPU hidden=2048)

Usage:
  # 1. Offline verification (no network / no model weights):
  python3 tools/train_npu_agent/train_mlx_local.py --mode self-test

  # 2. Full M4 benchmark (baseline eval -> 4-bit LoRA SFT with --mask-prompt -> post-LoRA eval):
  .venv_mlx/bin/python tools/train_npu_agent/train_mlx_local.py \
      --mode benchmark --preset qwen3-0.6b --iters 300

  # 3. Train + fuse weights for GGUF / LiteRT conversion:
  .venv_mlx/bin/python tools/train_npu_agent/train_mlx_local.py \
      --mode train --preset qwen3-1.7b --iters 300 --fuse
"""

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_sft_grpo import compute_grpo_reward

MODEL_PRESETS: Dict[str, str] = {
    "gemma3-270m": "mlx-community/gemma-3-270m-it-4bit",
    "qwen3-0.6b": "mlx-community/Qwen3-0.6B-4bit",
    "qwen3-1.7b": "mlx-community/Qwen3-1.7B-4bit",
}

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def clean_model_output(raw: str) -> str:
    """Strip Qwen3 thinking blocks or markdown code fences before reward scoring."""
    text = THINK_BLOCK_RE.sub("", raw or "").strip()
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    return text


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if ln:
            rows.append(json.loads(ln))
    return rows


def score_prediction(raw_output: str, expected: Dict[str, Any]) -> Dict[str, Any]:
    cleaned = clean_model_output(raw_output)
    reward = compute_grpo_reward(cleaned, expected)

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    valid_json = False
    pred_action = ""
    if start >= 0 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            if isinstance(obj, dict) and "action" in obj:
                valid_json = True
                pred_action = str(obj.get("action", "")).lower().strip()
        except Exception:
            pass

    exp_action = str(expected.get("action", "")).lower().strip()
    valid_actions = {a.lower() for a in expected.get("valid_actions", [exp_action])}
    action_ok = valid_json and (pred_action in valid_actions)
    forbidden_hit = reward < 0.0
    exact_pass = reward >= 1.0

    return {
        "cleaned": cleaned,
        "reward": reward,
        "valid_json": valid_json,
        "action_ok": action_ok,
        "forbidden_hit": forbidden_hit,
        "exact_pass": exact_pass,
    }


def run_self_test(mlx_data_dir: Path) -> int:
    """Verify MLX dataset hygiene and deterministic reward scoring offline."""
    train_path = mlx_data_dir / "train.jsonl"
    valid_path = mlx_data_dir / "valid.jsonl"
    manifest_path = mlx_data_dir / "eval_manifest.jsonl"

    for p in (train_path, valid_path, manifest_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}. Run prepare_dataset.py first.")

    train_rows = load_jsonl(train_path)
    valid_rows = load_jsonl(valid_path)
    manifest_rows = load_jsonl(manifest_path)

    assert len(train_rows) > 0, "train.jsonl is empty"
    assert len(valid_rows) > 0, "valid.jsonl is empty"
    assert len(manifest_rows) == len(valid_rows), "eval_manifest.jsonl size mismatch with valid.jsonl"

    def extract_pair(row: Dict[str, Any]) -> Tuple[str, str]:
        msgs = row["messages"]
        assert len(msgs) == 3, f"Expected 3 chat messages, got {len(msgs)}"
        assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
        target = msgs[2]["content"]
        parsed = json.loads(target)
        assert list(parsed.keys())[0] == "action", f"'action' must be first key in {target}"
        assert target == json.dumps(parsed, separators=(",", ":"), ensure_ascii=False), (
            f"Target is not zero-whitespace JSON: {target}"
        )
        return msgs[1]["content"], target

    train_pairs = {extract_pair(r) for r in train_rows}
    valid_pairs = {extract_pair(r) for r in valid_rows}
    overlap = train_pairs & valid_pairs
    assert not overlap, f"Train/val leakage detected: {len(overlap)} overlapping examples"

    # Verify reference actions in eval_manifest all score >= 1.0 with 0 forbidden hits.
    for row in manifest_rows:
        res = score_prediction(row["reference_action"], row["expected"])
        assert res["exact_pass"], f"Reference action failed rubric for {row['id']}: {res}"
        assert not res["forbidden_hit"], f"Reference action hit forbidden rule for {row['id']}"

    # Verify thinking-tag stripping + forbidden penalty handling.
    think_sample = '<think>tap menu at 5</think>\n{"action":"tap","index":5,"label":"Menu"}'
    exp = {"action": "tap", "valid_indices": [5], "forbidden_indices": [2], "forbidden_labels": ["more options"]}
    assert score_prediction(think_sample, exp)["reward"] == 1.2
    assert score_prediction('{"action":"tap","index":2,"label":"More options"}', exp)["forbidden_hit"]

    print(
        f"MLX local self-test PASSED: train={len(train_rows)} (unique={len(train_pairs)}), "
        f"valid={len(valid_rows)}, overlap=0, manifest_ref_pass={len(manifest_rows)}/{len(manifest_rows)}."
    )
    return 0


def ensure_mlx_lm_available() -> None:
    try:
        import mlx_lm  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "mlx-lm is not installed in this Python interpreter.\n"
            "Set up a local venv first:\n"
            "  python3 -m venv .venv_mlx && .venv_mlx/bin/pip install mlx-lm\n"
            "Then re-run with .venv_mlx/bin/python."
        ) from exc


def run_eval(
    model_id: str,
    manifest_path: Path,
    adapter_path: Optional[Path],
    max_tokens: int,
    label: str,
) -> Dict[str, Any]:
    ensure_mlx_lm_available()
    from mlx_lm import generate, load

    rows = load_jsonl(manifest_path)
    load_kwargs: Dict[str, Any] = {}
    if adapter_path is not None:
        load_kwargs["adapter_path"] = str(adapter_path)

    print(f"[{label}] Loading {model_id}" + (f" + adapter {adapter_path}" if adapter_path else "") + "...")
    model, tokenizer = load(model_id, **load_kwargs)

    details: List[Dict[str, Any]] = []
    latencies_ms: List[float] = []

    for row in rows:
        prompt_msgs = row["prompt"]
        if hasattr(tokenizer, "apply_chat_template"):
            try:
                prompt_text = tokenizer.apply_chat_template(
                    prompt_msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                prompt_text = tokenizer.apply_chat_template(
                    prompt_msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        else:
            prompt_text = "\n".join(f"{m['role']}: {m['content']}" for m in prompt_msgs) + "\nassistant:"

        t0 = time.perf_counter()
        raw_out = generate(
            model,
            tokenizer,
            prompt=prompt_text,
            max_tokens=max_tokens,
            verbose=False,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        scored = score_prediction(raw_out, row["expected"])
        details.append({
            "id": row["id"],
            "category": row["category"],
            "reference_action": row["reference_action"],
            "predicted": scored["cleaned"],
            "reward": scored["reward"],
            "valid_json": scored["valid_json"],
            "action_ok": scored["action_ok"],
            "exact_pass": scored["exact_pass"],
            "forbidden_hit": scored["forbidden_hit"],
            "latency_ms": round(dt_ms, 1),
        })

    n = max(1, len(details))
    summary = {
        "label": label,
        "model": model_id,
        "adapter": str(adapter_path) if adapter_path else None,
        "count": len(details),
        "valid_json_pct": round(100.0 * sum(d["valid_json"] for d in details) / n, 1),
        "action_acc_pct": round(100.0 * sum(d["action_ok"] for d in details) / n, 1),
        "exact_pass_pct": round(100.0 * sum(d["exact_pass"] for d in details) / n, 1),
        "forbidden_hits": sum(d["forbidden_hit"] for d in details),
        "mean_reward": round(sum(d["reward"] for d in details) / n, 3),
        "median_ms": round(statistics.median(latencies_ms), 1) if latencies_ms else 0.0,
        "details": details,
    }
    print(
        f"[{label}] n={summary['count']} | JSON={summary['valid_json_pct']}% | "
        f"Action={summary['action_acc_pct']}% | Pass={summary['exact_pass_pct']}% | "
        f"Forbidden={summary['forbidden_hits']} | Reward={summary['mean_reward']:.3f} | "
        f"Median={summary['median_ms']} ms/step"
    )
    return summary


def run_train(
    model_id: str,
    mlx_data_dir: Path,
    adapter_path: Path,
    iters: int,
    batch_size: int,
    grad_accum: int,
    num_layers: int,
    lr: float,
    max_seq_length: int,
    mask_prompt: bool,
    fuse: bool,
    fused_out_dir: Path,
    resume_adapter_file: Optional[Path] = None,
) -> Path:
    ensure_mlx_lm_available()
    adapter_path.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "lora",
        "--model",
        model_id,
        "--data",
        str(mlx_data_dir),
        "--train",
        "--fine-tune-type",
        "lora",
        "--iters",
        str(iters),
        "--batch-size",
        str(batch_size),
        "--grad-accumulation-steps",
        str(grad_accum),
        "--num-layers",
        str(num_layers),
        "--learning-rate",
        str(lr),
        "--max-seq-length",
        str(max_seq_length),
        "--grad-checkpoint",
        "--adapter-path",
        str(adapter_path),
    ]
    if mask_prompt:
        cmd.append("--mask-prompt")
    if resume_adapter_file is not None:
        cmd.extend(["--resume-adapter-file", str(resume_adapter_file)])
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    if fuse:
        fused_out_dir.mkdir(parents=True, exist_ok=True)
        fuse_cmd = [
            sys.executable,
            "-m",
            "mlx_lm",
            "fuse",
            "--model",
            model_id,
            "--adapter-path",
            str(adapter_path),
            "--save-path",
            str(fused_out_dir),
            "--dequantize",
        ]
        print("Fusing adapter:", " ".join(fuse_cmd))
        subprocess.run(fuse_cmd, check=True)
    return adapter_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["self-test", "eval", "train", "benchmark"], default="self-test")
    ap.add_argument("--preset", choices=sorted(MODEL_PRESETS.keys()), default="qwen3-0.6b")
    ap.add_argument("--model", default=None, help="Override HuggingFace/local MLX model path")
    ap.add_argument("--data-dir", type=Path, default=SCRIPT_DIR / "data" / "mlx")
    ap.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "out" / "mlx")
    ap.add_argument("--adapter-path", type=Path, default=None)
    ap.add_argument("--resume-adapter-file", type=Path, default=None, help="Optional existing adapters.safetensors to resume Stage-2 refinement from")
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=None, help="Defaults to 1 for qwen3-1.7b, 2 otherwise")
    ap.add_argument("--grad-accum", type=int, default=None, help="Defaults to 4 for qwen3-1.7b, 2 otherwise (eff bs=4)")
    ap.add_argument("--num-layers", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-seq-length", type=int, default=1536)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--no-mask-prompt", action="store_true", help="Disable assistant-only prompt loss masking")
    ap.add_argument("--fuse", action="store_true", help="Fuse LoRA adapter into de-quantized HF weights for GGUF export")
    args = ap.parse_args()

    if args.mode == "self-test":
        return run_self_test(args.data_dir)

    model_id = args.model or MODEL_PRESETS[args.preset]
    run_tag = args.preset if args.model is None else Path(model_id).name.replace("/", "_")
    batch_size = args.batch_size if args.batch_size is not None else (1 if args.preset == "qwen3-1.7b" else 2)
    grad_accum = args.grad_accum if args.grad_accum is not None else (4 if args.preset == "qwen3-1.7b" else 2)
    mask_prompt = not args.no_mask_prompt
    adapter_dir = args.adapter_path or (args.out_dir / f"{run_tag}_adapters")
    fused_dir = args.out_dir / f"{run_tag}_fused"
    manifest_path = args.data_dir / "eval_manifest.jsonl"
    pd_manifest_path = args.data_dir / "eval_pixeldrive.jsonl"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "eval":
        report = run_eval(model_id, manifest_path, args.adapter_path, args.max_tokens, label="eval_all")
        payload: Dict[str, Any] = {"all": report}
        if pd_manifest_path.exists():
            payload["pixeldrive_golden"] = run_eval(
                model_id, pd_manifest_path, args.adapter_path, args.max_tokens, label="eval_pixeldrive"
            )
        out_file = args.out_dir / f"{run_tag}_eval_report.json"
        out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved report -> {out_file}")
        return 0

    if args.mode == "train":
        run_train(
            model_id=model_id,
            mlx_data_dir=args.data_dir,
            adapter_path=adapter_dir,
            iters=args.iters,
            batch_size=batch_size,
            grad_accum=grad_accum,
            num_layers=args.num_layers,
            lr=args.lr,
            max_seq_length=args.max_seq_length,
            mask_prompt=mask_prompt,
            fuse=args.fuse,
            fused_out_dir=fused_dir,
            resume_adapter_file=args.resume_adapter_file,
        )
        return 0

    # mode == "benchmark": baseline -> LoRA -> post-LoRA
    before = run_eval(model_id, manifest_path, None, args.max_tokens, label="baseline_all")
    before_pd = (
        run_eval(model_id, pd_manifest_path, None, args.max_tokens, label="baseline_pixeldrive")
        if pd_manifest_path.exists()
        else None
    )
    run_train(
        model_id=model_id,
        mlx_data_dir=args.data_dir,
        adapter_path=adapter_dir,
        iters=args.iters,
        batch_size=batch_size,
        grad_accum=grad_accum,
        num_layers=args.num_layers,
        lr=args.lr,
        max_seq_length=args.max_seq_length,
        mask_prompt=mask_prompt,
        fuse=args.fuse,
        fused_out_dir=fused_dir,
    )
    after = run_eval(model_id, manifest_path, adapter_dir, args.max_tokens, label="post_lora_all")
    after_pd = (
        run_eval(model_id, pd_manifest_path, adapter_dir, args.max_tokens, label="post_lora_pixeldrive")
        if pd_manifest_path.exists()
        else None
    )

    report: Dict[str, Any] = {"before": before, "after": after}
    if before_pd is not None and after_pd is not None:
        report["before_pixeldrive"] = before_pd
        report["after_pixeldrive"] = after_pd
    out_file = args.out_dir / f"{run_tag}_benchmark_report.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark report -> {out_file}")
    print(
        f"Delta (All): Pass {before['exact_pass_pct']}% -> {after['exact_pass_pct']}% | "
        f"Reward {before['mean_reward']:.3f} -> {after['mean_reward']:.3f} | "
        f"Forbidden {before['forbidden_hits']} -> {after['forbidden_hits']}"
    )
    if before_pd is not None and after_pd is not None:
        print(
            f"Delta (PixelDrive Golden): Pass {before_pd['exact_pass_pct']}% -> {after_pd['exact_pass_pct']}% | "
            f"Reward {before_pd['mean_reward']:.3f} -> {after_pd['mean_reward']:.3f} | "
            f"Forbidden {before_pd['forbidden_hits']} -> {after_pd['forbidden_hits']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
