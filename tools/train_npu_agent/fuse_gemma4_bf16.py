#!/usr/bin/env python3
"""Fuse an MLX LoRA adapter cleanly onto BF16 HuggingFace google/gemma-4-E2B-it weights.

Uses torch float32 math and writes native bfloat16 safetensors, preserving every non-LoRA
tensor, config, tokenizer, and shard index verbatim. Asserts 100% LoRA key coverage,
non-zero weight deltas, and zero NaN/Inf.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def normalize_hf_key(mlx_base_key: str, hf_keys: set[str]) -> str | None:
    """Map an MLX LoRA base module key to its exact HF safetensors '.weight' key."""
    candidates = [
        f"{mlx_base_key}.weight",
    ]
    if mlx_base_key.startswith("language_model.model."):
        tail = mlx_base_key[len("language_model.model.") :]
        candidates.append(f"model.language_model.{tail}.weight")
        candidates.append(f"model.{tail}.weight")
        candidates.append(f"language_model.{tail}.weight")
    elif mlx_base_key.startswith("model."):
        tail = mlx_base_key[len("model.") :]
        candidates.append(f"model.language_model.{tail}.weight")
        candidates.append(f"language_model.model.{tail}.weight")
    for c in candidates:
        if c in hf_keys:
            return c
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", type=Path, required=True)
    ap.add_argument("--adapter-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    cfg = json.loads((args.adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    scale = float(cfg["lora_parameters"]["scale"])
    lora_raw = load_file(str(args.adapter_dir / "adapters.safetensors"), device="cpu")

    # Pair up lora_a / lora_b tensors
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in lora_raw.items():
        if k.endswith(".lora_a"):
            pairs.setdefault(k[:-7], {})["a"] = v
        elif k.endswith(".lora_b"):
            pairs.setdefault(k[:-7], {})["b"] = v
        else:
            raise ValueError(f"Unexpected non-LoRA adapter tensor: {k}")

    for base_k, ab in pairs.items():
        if "a" not in ab or "b" not in ab:
            raise ValueError(f"Incomplete LoRA pair for {base_k}: {list(ab.keys())}")
    print(f"[fuse] Loaded {len(lora_raw)} adapter tensors ({len(pairs)} LoRA pairs), scale={scale}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Copy all non-safetensors metadata/config/tokenizer files verbatim
    for item in args.base_dir.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors"):
            shutil.copy2(item, args.out_dir / item.name)

    shards = sorted(p for p in args.base_dir.iterdir() if p.is_file() and p.name.endswith(".safetensors"))
    assert shards, f"No .safetensors shards found in {args.base_dir}"

    matched_lora: set[str] = set()
    rel_deltas: list[float] = []
    sample_logs: list[str] = []
    total_tensors = 0

    for shard in shards:
        print(f"[fuse] Processing {shard.name}...", flush=True)
        sd = load_file(str(shard), device="cpu")
        hf_keys = set(sd.keys())
        modified_here = 0

        # Build reverse map for this shard
        for mlx_base, ab in pairs.items():
            hf_key = normalize_hf_key(mlx_base, hf_keys)
            if hf_key is None:
                continue
            if mlx_base in matched_lora:
                raise RuntimeError(f"Duplicate match for {mlx_base} -> {hf_key}")

            w_orig = sd[hf_key]
            # MLX LoRALinear: y = x @ W.T + scale * ((x @ A) @ B) = x @ (W + scale * (A @ B).T).T
            a = ab["a"].to(torch.float32)
            b = ab["b"].to(torch.float32)
            delta = (a @ b).T * scale
            if tuple(delta.shape) != tuple(w_orig.shape):
                raise ValueError(f"Shape mismatch for {hf_key}: base={tuple(w_orig.shape)} delta={tuple(delta.shape)}")

            w_f32 = w_orig.to(torch.float32)
            w_new_f32 = w_f32 + delta
            if torch.isnan(w_new_f32).any() or torch.isinf(w_new_f32).any():
                raise RuntimeError(f"NaN/Inf detected after fusing {hf_key}!")

            delta_norm = float(torch.linalg.vector_norm(delta).item())
            base_norm = float(torch.linalg.vector_norm(w_f32).item())
            if delta_norm == 0.0:
                raise RuntimeError(f"Zero delta for {hf_key}!")
            rel = delta_norm / max(1e-12, base_norm)
            rel_deltas.append(rel)

            sd[hf_key] = w_new_f32.to(w_orig.dtype)
            matched_lora.add(mlx_base)
            modified_here += 1
            if len(sample_logs) < 4:
                sample_logs.append(f"  {mlx_base} -> {hf_key} shape={tuple(w_orig.shape)} dtype={w_orig.dtype} rel_l2={rel:.5f}")

        total_tensors += len(sd)
        out_shard = args.out_dir / shard.name
        save_file(sd, str(out_shard), metadata={"format": "pt"})
        print(f"  saved {out_shard.name} ({len(sd)} tensors, {modified_here} fused)", flush=True)
        del sd

    unmapped = set(pairs.keys()) - matched_lora
    if unmapped:
        raise RuntimeError(f"{len(unmapped)} UNMAPPED LoRA pairs! First 5: {sorted(unmapped)[:5]}")

    summary = {
        "base_dir": str(args.base_dir),
        "adapter_dir": str(args.adapter_dir),
        "out_dir": str(args.out_dir),
        "scale": scale,
        "lora_pairs_total": len(pairs),
        "lora_pairs_matched": len(matched_lora),
        "unmapped_pairs": len(unmapped),
        "total_hf_tensors": total_tensors,
        "min_rel_l2_delta": round(min(rel_deltas), 6),
        "mean_rel_l2_delta": round(sum(rel_deltas) / len(rel_deltas), 6),
        "max_rel_l2_delta": round(max(rel_deltas), 6),
        "nan_or_inf": 0,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    print("\nSAMPLE MAPPINGS:\n" + "\n".join(sample_logs))
    print("\nFUSE SUMMARY:", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
