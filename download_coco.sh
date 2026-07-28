#!/usr/bin/env bash
# Download COCO val2014 images vào /workspace/coco/val2014
# Annotations đã có sẵn trong repo (eval_instances/)
#
# Usage:
#   bash download_coco.sh                         # download vào /workspace/coco
#   bash download_coco.sh /custom/path            # download vào /custom/path
#
# Yêu cầu: wget hoặc curl, ~7 GB dung lượng trống

set -e

DEST="${1:-/workspace/coco}"
IMAGES_DIR="$DEST/val2014"
ZIP_PATH="$DEST/val2014.zip"
URL="http://images.cocodataset.org/zips/val2014.zip"

mkdir -p "$DEST"

if [ -d "$IMAGES_DIR" ] && [ "$(ls -A "$IMAGES_DIR" 2>/dev/null | wc -l)" -gt 1000 ]; then
    echo "val2014 already exists at $IMAGES_DIR ($(ls "$IMAGES_DIR" | wc -l) files), skipping download."
    exit 0
fi

echo "=== Downloading COCO val2014 images (~6.2 GB) ==="
echo "Destination: $IMAGES_DIR"

if command -v wget &>/dev/null; then
    wget -c -O "$ZIP_PATH" "$URL"
elif command -v curl &>/dev/null; then
    curl -L -C - -o "$ZIP_PATH" "$URL"
else
    echo "ERROR: neither wget nor curl found." >&2
    exit 1
fi

echo "=== Extracting ==="
unzip -q "$ZIP_PATH" -d "$DEST"
rm "$ZIP_PATH"

echo "=== Done: $(ls "$IMAGES_DIR" | wc -l) images at $IMAGES_DIR ==="
