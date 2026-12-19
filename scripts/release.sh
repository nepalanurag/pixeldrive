#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
: "${ANDROID_HOME:?Set ANDROID_HOME to the Android SDK}"
keydir=${PIXELDRIVE_KEY_DIR:-"$HOME/.local/share/pixeldrive"}
export PIXELDRIVE_STORE="$keydir/release.p12"
test -r "$keydir/password" && test -r "$PIXELDRIVE_STORE" || {
    echo "Missing signing files in $keydir" >&2
    exit 1
}
PIXELDRIVE_PASSWORD=$(cat "$keydir/password")
export PIXELDRIVE_PASSWORD
./gradlew testDebugUnitTest lintRelease assembleRelease
out=app/build/outputs/apk/release
apk="$out/app-release.apk"
tools="$ANDROID_HOME/build-tools/37.0.0"
"$tools/zipalign" -c -P 16 4 "$apk"
"$tools/apksigner" verify --verbose --print-certs "$apk"
cd "$out"
cp app-release.apk pixeldrive.apk
shasum -a 256 pixeldrive.apk > pixeldrive.apk.sha256
shasum -a 256 -c pixeldrive.apk.sha256
