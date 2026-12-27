# PixelDrive Custom Tensor G6 NPU Model Training (`GGML_G6NPU`)

Public LiteRT Tensor G6 AOT compilation and runtime NPU LoRA for Gemma 4 are not available today, so this pipeline targets **`GGML_G6NPU`** (`xThr45hx-npu/pixel-tensor-npu` + `llama.cpp`), which runs merged `Q8_0` GGUF models directly on Pixel 11's Tensor G6 NPU (`t4cmd2` chained fast-path for `hidden_size=2048`, ~503 MiB warm RSS, zero proprietary NPU compiler). Keep `Gemma 4 E2B` `.litertlm` as the visual fallback for sparse/canvas screens.

## 1. Collect & Prepare Data (Local Mac)
```bash
# Pull live train_step JSONL traces recorded on your Pixel 11:
python3 tools/pd_offline_eval.py --pull-traces

# Build SFT + GRPO datasets in exact NpuAgentPrompt JSON format:
python3 tools/train_npu_agent/prepare_dataset.py \
  --inputs eval_suite/golden_tasks.jsonl eval_suite/recorded/pixel11_train_steps.jsonl \
  --out-dir tools/train_npu_agent/data
```
For full production training, blend in converted `AndroidControl` + `GUI-Odyssey` JSONL files plus ~500 personal traces from your top 15 apps.

## 2. Train on 1x RunPod H100 PCIe 80GB (~\$13-\$28 total)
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

## 3. Export `Q8_0` GGUF, Score on Mac & Deploy to Pixel 11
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
