#!/usr/bin/env bash
set -euo pipefail

# Convert a merged bf16 HuggingFace checkpoint into Q8_0 GGUF for Tensor G6 NPU (GGML_G6NPU)
# and optionally push it to a connected Pixel 11 for immediate Tachyon benchmark.
#
# Usage:
#   ./export_g6npu_gguf.sh /path/to/grpo_merged /path/to/llama.cpp /path/to/pixeldrive-g6npu-q8_0.gguf [--push]

MODEL_DIR="${1:?Usage: $0 <hf_merged_dir> <llama_cpp_dir> <out_gguf> [--push]}"
LLAMA_CPP_DIR="${2:?Missing llama.cpp directory}"
OUT_GGUF="${3:?Missing output .gguf path}"
PUSH_FLAG="${4:-}"
SERIAL="${PD_SERIAL:-66050DLKY002X4}"

python3 "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" \
  "${MODEL_DIR}" \
  --outfile "${OUT_GGUF}" \
  --outtype q8_0

ls -lh "${OUT_GGUF}"

if [ "${PUSH_FLAG}" = "--push" ]; then
  ADB="/opt/homebrew/share/android-commandlinetools/platform-tools/adb"
  [ -x "${ADB}" ] || ADB="/opt/homebrew/bin/adb"
  "${ADB}" -s "${SERIAL}" shell "mkdir -p /data/local/tmp/pd_models"
  "${ADB}" -s "${SERIAL}" push "${OUT_GGUF}" "/data/local/tmp/pd_models/$(basename "${OUT_GGUF}")"
  echo "Pushed $(basename "${OUT_GGUF}") to Pixel 11 (/data/local/tmp/pd_models/)."
fi
