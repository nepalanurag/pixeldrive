#!/usr/bin/env python3
"""Zero-training WARP / LoRA weight interpolation (Model Souping) between two MLX LoRA adapters.

Interpolates `W_soup = (1 - alpha) * W_base + alpha * W_target` in float32 using `safetensors.numpy`
(runs 100% on CPU in <1 second, no Metal GPU required), preserving exact `mlx-lm` compatibility.

Usage:
  .venv_mlx/bin/python tools/train_npu_agent/merge_lora_soup.py \
      --base-adapter tools/train_npu_agent/out/mlx/qwen3-1.7b_stage2_adapters \
      --target-adapter tools/train_npu_agent/out/mlx/qwen3-1.7b_dpo_adapters \
      --alphas 0.25 0.40 0.55
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import List

import numpy as np
from safetensors.numpy import load_file, save_file


def interpolate_adapters(
    base_dir: Path,
    target_dir: Path,
    out_dir: Path,
    alpha: float,
) -> float:
    base_w = load_file(str(base_dir / "adapters.safetensors"))
    target_w = load_file(str(target_dir / "adapters.safetensors"))

    if set(base_w.keys()) != set(target_w.keys()):
        raise ValueError("Adapter tensor keys do not match between base and target!")

    merged = {}
    delta_sq = 0.0
    base_sq = 0.0
    for k in base_w:
        b = base_w[k].astype(np.float32)
        t = target_w[k].astype(np.float32)
        if b.shape != t.shape:
            raise ValueError(f"Shape mismatch on {k}: {b.shape} vs {t.shape}")
        delta_sq += float(np.sum((t - b) ** 2))
        base_sq += float(np.sum(b ** 2))
        merged[k] = ((1.0 - alpha) * b + alpha * t).astype(base_w[k].dtype)

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(merged, str(out_dir / "adapters.safetensors"))

    cfg = json.loads((base_dir / "adapter_config.json").read_text(encoding="utf-8"))
    cfg["adapter_path"] = str(out_dir)
    cfg["soup_base"] = str(base_dir)
    cfg["soup_target"] = str(target_dir)
    cfg["soup_alpha"] = alpha
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=4), encoding="utf-8")

    rel_delta = math.sqrt(delta_sq) / max(1e-12, math.sqrt(base_sq))
    print(f"Wrote soup alpha={alpha:.2f} ({len(merged)} tensors, rel_l2_delta={rel_delta:.4f}) -> {out_dir}")
    return rel_delta


def main() -> int:
    ap = argparse.ArgumentParser(description="Interpolate two MLX LoRA adapters (WARP / LoRA soup)")
    ap.add_argument("--base-adapter", type=Path, required=True)
    ap.add_argument("--target-adapter", type=Path, required=True)
    ap.add_argument("--out-prefix", type=str, default="qwen3-1.7b_soup")
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.25, 0.40, 0.55])
    args = ap.parse_args()

    out_root = args.base_adapter.parent
    for alpha in args.alphas:
        tag = f"{int(round(alpha * 100)):02d}"
        out_dir = out_root / f"{args.out_prefix}_a{tag}_adapters"
        interpolate_adapters(args.base_adapter, args.target_adapter, out_dir, alpha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
