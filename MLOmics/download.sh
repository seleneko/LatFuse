#!/usr/bin/env bash
set -euo pipefail
DEST="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/data}"
SRC="Main_Dataset/Classification_datasets/Pan-cancer/Original"

command -v git-lfs >/dev/null 2>&1 || { echo "git-lfs is required" >&2; exit 1; }

if [[ -f "$DEST/Pan-cancer/Pan-cancer_mRNA.csv" ]]; then
  echo "Already present: $DEST/Pan-cancer"; exit 0
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "Cloning MLOmics (sparse: $SRC) ..."
git clone --filter=blob:none --no-checkout \
  https://huggingface.co/datasets/AIBIC/MLOmics "$TMP/MLOmics"
git -C "$TMP/MLOmics" sparse-checkout init --cone
git -C "$TMP/MLOmics" sparse-checkout set "$SRC"
git -C "$TMP/MLOmics" checkout

mkdir -p "$DEST/Pan-cancer"
cp "$TMP/MLOmics/$SRC"/*.csv "$DEST/Pan-cancer/"
echo "Pan-cancer data placed in $DEST/Pan-cancer"
ls -la "$DEST/Pan-cancer"
