#!/bin/sh
# Downloads the active on-device Tensor G6 NPU model files into ./models (gitignored).
# Usage: scripts/download_models.sh [all|embeddings|gemma]...
#   gemma also accepts legacy aliases: npu-agent, router, npu-vision
#   MODELS_DIR=/path          override destination (default: ./models)
#   SKIP_EXISTING=1           keep already downloaded files (checked by size > 0)
set -eu
cd "$(dirname "$0")/.."
MODELS_DIR=${MODELS_DIR:-models}
WANT=${*:-all}

want() {
    for w in $WANT; do [ "$w" = "all" ] || [ "$w" = "$1" ] && return 0; done
    return 1
}

fetch() {
    url=$1
    dest=$2
    mkdir -p "$(dirname "$dest")"
    if [ -s "$dest" ] && [ "${SKIP_EXISTING:-0}" = "1" ]; then
        echo "skip (exists): $dest"
        return 0
    fi
    echo "download: $url -> $dest"
    curl -fL --retry 3 --retry-delay 2 -C - -o "$dest" "$url"
}

if want embeddings; then
    # LiteRT-LM EmbeddingEngine bundle with embedded SentencePiece tokenizer (768-dim).
    fetch "https://huggingface.co/kasimtmc/embeddinggemma-litertlm/resolve/main/embeddinggemma_300m.litertlm" \
          "$MODELS_DIR/embeddinggemma-300m.litertlm"
fi
if want gemma || want npu-agent || want router || want npu-vision; then
    # Gemma 4 E2B unified multimodal Google Tensor G6 NPU bundle (Apache 2.0, ~3.31 GB, ungated).
    fetch "https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it_Google_Tensor_G6.litertlm" \
          "$MODELS_DIR/gemma-4-E2B-it_Google_Tensor_G6.litertlm"
fi

cat <<EOF2

Models downloaded to: $MODELS_DIR

Active models only:
  gemma-4-E2B-it_Google_Tensor_G6.litertlm            (unified NPU text + vision agent)
  embeddinggemma-300m.litertlm                         (semantic skills + UI shortlist)

Install them on a connected device (debug build applicationId is com.pixeldrive.agent.debug):
  ANDROID_SERIAL=<device-serial> APP_ID=com.pixeldrive.agent.debug scripts/push_models.sh

Or manually:
  adb push "$MODELS_DIR" /sdcard/Android/data/<applicationId>/files/
  # The app reads filesDir/models and externalFilesDir/models.
EOF2
