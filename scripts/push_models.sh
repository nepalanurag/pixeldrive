#!/bin/sh
# Pushes the active ./models files to the app's external files dir (externalFilesDir/models).
# Works for both debug and release builds without root.
set -eu
cd "$(dirname "$0")/.."
MODELS_DIR=${MODELS_DIR:-models}
APP_ID=${APP_ID:-com.pixeldrive.agent.debug}
: "${ANDROID_HOME:?Set ANDROID_HOME to the Android SDK}"
ADB="$ANDROID_HOME/platform-tools/adb"
[ -x "$ADB" ] || ADB=adb
run_adb() {
    if [ -n "${ANDROID_SERIAL:-}" ]; then
        "$ADB" -s "$ANDROID_SERIAL" "$@"
    else
        "$ADB" "$@"
    fi
}
[ -d "$MODELS_DIR" ] || { echo "Missing $MODELS_DIR; run scripts/download_models.sh" >&2; exit 1; }
FILES="gemma-4-E2B-it_Google_Tensor_G6.litertlm embeddinggemma-300m.litertlm"
LAYA_DIR=${LAYA_DIR:-/tmp/laya-convert}
OPTIONAL_FILES="laya_android.tflite laya_tokenizer.bin"
for f in $FILES; do
    [ -s "$MODELS_DIR/$f" ] || { echo "Missing active model: $MODELS_DIR/$f (run scripts/download_models.sh)" >&2; exit 1; }
done
run_adb shell mkdir -p "/sdcard/Android/data/$APP_ID/files/models"
for f in $FILES; do
    run_adb push "$MODELS_DIR/$f" "/sdcard/Android/data/$APP_ID/files/models/$f"
done
for f in $OPTIONAL_FILES; do
    if [ -s "$MODELS_DIR/$f" ]; then
        run_adb push "$MODELS_DIR/$f" "/sdcard/Android/data/$APP_ID/files/models/$f"
    elif [ -s "$LAYA_DIR/$f" ]; then
        run_adb push "$LAYA_DIR/$f" "/sdcard/Android/data/$APP_ID/files/models/$f"
    else
        echo "skip (optional, absent): $f"
    fi
done
# Directories created by the shell user are not traversable by the app's uid on
# Android 17 FUSE; make the pushed tree readable/writable for the app.
run_adb shell chmod -R 777 "/sdcard/Android/data/$APP_ID/files/models"
echo "Pushed active models to /sdcard/Android/data/$APP_ID/files/models"
