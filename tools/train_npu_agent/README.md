# PixelDrive Custom Tensor G6 NPU Model Training (`GGML_G6NPU`)

Public LiteRT Tensor G6 AOT compilation and runtime NPU LoRA for Gemma 4 are not available today, so this pipeline targets **`GGML_G6NPU`** (`xThr45hx-npu/pixel-tensor-npu` + `llama.cpp`), which runs merged `Q8_0` GGUF models directly on Pixel 11's Tensor G6 NPU (`t4cmd2` chained fast-path for `hidden_size=2048`, ~503 MiB warm RSS, zero proprietary NPU compiler). Keep `Gemma 4 E2B` `.litertlm` as the visual fallback for sparse/canvas screens.

## 1. Collect & Prepare Data (Local Mac)
```bash
# Pull live train_step JSONL traces recorded on your Pixel 11:
python3 tools/pd_offline_eval.py --pull-traces

# Build SFT, GRPO, and MLX LoRA datasets in exact NpuAgentPrompt JSON format:
python3 tools/train_npu_agent/prepare_dataset.py \
  --inputs eval_suite/golden_tasks.jsonl eval_suite/recorded/pixel11_train_steps.jsonl \
  --out-dir tools/train_npu_agent/data
```
`prepare_dataset.py` deduplicates examples, splits `val.jsonl` before sparse-action upsampling (zero train/val leakage), and emits `mlx_lm.lora`-ready `data/mlx/{train,valid,test,eval_manifest}.jsonl`. For full production training, blend in converted `AndroidControl` + `GUI-Odyssey` JSONL files plus ~500 personal traces from your top 15 apps.

## 2. Local Apple Silicon Prototyping (`mlx-lm` on M4 16 GiB)
Prototype compact 270M-1.7B phone-use routers locally on Metal before paying for cloud GPU time:
```bash
# One-time venv setup (gitignored under .venv_mlx/):
python3 -m venv .venv_mlx && .venv_mlx/bin/pip install mlx-lm

# Offline dataset + reward self-test (no downloads):
python3 tools/train_npu_agent/train_mlx_local.py --mode self-test

# Baseline eval -> 4-bit QLoRA SFT -> post-LoRA eval on M4:
.venv_mlx/bin/python tools/train_npu_agent/train_mlx_local.py \
  --mode benchmark --preset gemma3-270m --iters 150
```
Available presets: `gemma3-270m` (`mlx-community/gemma-3-270m-it-4bit`), `qwen3-0.6b` (`mlx-community/Qwen3-0.6B-4bit`), and `qwen3-1.7b` (`mlx-community/Qwen3-1.7B-4bit`). Add `--fuse` to export de-quantized HuggingFace weights into `tools/train_npu_agent/out/mlx/<preset>_fused/` for `export_g6npu_gguf.sh`.

### 2b. $0 Local M4 Best-of-N RFT + Liquid AI `d1-2B` Verifier
Mine stochastic rescues from the Stage-2 `qwen3-1.7b` adapter, verify them in a single zero-token forward pass with `LiquidAI/d1-2B-MLX-4bit` (`mlx-vlm==0.8.0`), and train an RFT LoRA refinement pass (never loads both models at once on 16 GiB RAM):
```bash
# One-time verifier install + offline self-test:
.venv_mlx/bin/pip install "mlx-vlm==0.8.0"
python3 tools/train_npu_agent/rft_d1_pipeline.py --mode self-test

# Sequential mine -> d1-2B verify (+ optional AndroidControl done mining) -> build:
.venv_mlx/bin/python tools/train_npu_agent/rft_d1_pipeline.py --mode mine \
  --adapter-path tools/train_npu_agent/out/mlx/qwen3-1.7b_stage2_adapters
.venv_mlx/bin/python tools/train_npu_agent/rft_d1_pipeline.py --mode verify --mine-done
.venv_mlx/bin/python tools/train_npu_agent/rft_d1_pipeline.py --mode build

# Resume QLoRA on data/mlx_rft/ and evaluate:
.venv_mlx/bin/python tools/train_npu_agent/train_mlx_local.py \
  --mode train --preset qwen3-1.7b \
  --data-dir tools/train_npu_agent/data/mlx_rft \
  --adapter-path tools/train_npu_agent/out/mlx/qwen3-1.7b_rft_adapters \
  --resume-adapter-file tools/train_npu_agent/out/mlx/qwen3-1.7b_stage2_adapters/adapters.safetensors \
  --iters 300 --lr 2e-5 --max-seq-length 1536
```

## 3. Full Training on 1x RunPod H100 PCIe 80GB (~\$13-\$28 total)
```bash
pip install torch transformers peft trl datasets accelerate
python3 tools/train_npu_agent/train_sft_grpo.py \
  --stage both \
  --base-model Qwen/Qwen3-1.7B \
  --data-dir tools/train_npu_agent/data \
  --out-dir tools/train_npu_agent/out
```
- **Stage 1 (SFT):** `bf16` LoRA (`r=64, alpha=128`), zero label smoothing, 2 epochs.
- **Stage 2 (Offline GRPO):** `bf16` LoRA (`r=32, G=8`), clip-higher `(0.2, 0.28)`, deterministic reward `0.2*R_format + R_type*(0.5 + 0.5*R_param)` with `-0.5` penalty on forbidden targets.

## 4. Export `Q8_0` GGUF, Score on Mac & Deploy to Pixel 11
```bash
chmod +x tools/train_npu_agent/export_g6npu_gguf.sh
./tools/train_npu_agent/export_g6npu_gguf.sh \
  tools/train_npu_agent/out/grpo_merged \
  /path/to/llama.cpp \
  pixeldrive-g6npu-q8_0.gguf \
  --push

# Score offline on Mac before shipping:
python3 tools/pd_offline_eval.py --run \
  --llama-bin /path/to/llama-completion \
  --model pixeldrive-g6npu-q8_0.gguf
```
