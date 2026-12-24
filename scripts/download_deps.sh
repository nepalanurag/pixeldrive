#!/bin/sh
# Downloads pinned build-time binary dependencies into ./app/libs (gitignored).
# Runtime stays 100% offline; this script is only needed once on a fresh checkout.
# Usage: scripts/download_deps.sh
#   LIBS_DIR=/path    override destination (default: ./app/libs)
set -eu
cd "$(dirname "$0")/.."

LIBS_DIR=${LIBS_DIR:-app/libs}
SHERPA_VERSION="2.0.4"
SHERPA_FILE="sherpa-onnx-${SHERPA_VERSION}.aar"
SHERPA_URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/v${SHERPA_VERSION}/${SHERPA_FILE}"
SHERPA_SHA256="1a0408dd0b315e20c2f7a340476c56e5581e923f44e0dc38e9f7750640905efc"
DEST="${LIBS_DIR}/${SHERPA_FILE}"

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}

mkdir -p "$LIBS_DIR"

if [ -f "$DEST" ]; then
    ACTUAL=$(sha256_of "$DEST")
    if [ "$ACTUAL" = "$SHERPA_SHA256" ]; then
        echo "ok (cached): $DEST"
        exit 0
    fi
    echo "warning: SHA-256 mismatch for existing $DEST (got $ACTUAL), re-downloading" >&2
fi

TMP=$(mktemp "${DEST}.tmp.XXXXXX")
trap 'rm -f "$TMP"' EXIT HUP INT TERM

echo "download: $SHERPA_URL -> $DEST"
curl -fL --retry 3 --retry-delay 2 -o "$TMP" "$SHERPA_URL"

ACTUAL=$(sha256_of "$TMP")
if [ "$ACTUAL" != "$SHERPA_SHA256" ]; then
    echo "error: SHA-256 mismatch for $SHERPA_FILE" >&2
    echo "  expected: $SHERPA_SHA256" >&2
    echo "  actual:   $ACTUAL" >&2
    exit 1
fi

chmod 644 "$TMP"
mv "$TMP" "$DEST"
echo "verified: $DEST (sha256 $ACTUAL)"
