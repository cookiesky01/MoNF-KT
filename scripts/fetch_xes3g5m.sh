#!/usr/bin/env bash
# Fetch the official XES3G5M dataset (NeurIPS 2023 D&B) into data/xes3g5m/.
#
# The official download is a Google Drive link that is often unreachable from
# mainland / restricted networks. The tarball below is a byte-identical mirror
# published as a GitHub release; SHA256 is checked before extraction.
#
#   official: https://drive.google.com/file/d/1eFiIYyh5O2V90RA0brammGH6EpHvPDQe/view
#   mirror:   https://github.com/xyz-123a/xes3g5m-mirror/releases/tag/xes3g5m
#
# Usage: bash scripts/fetch_xes3g5m.sh [--keep-tar]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$ROOT/data/xes3g5m"
TAR="$DATA/XES3G5M.tar.gz"
SHA="62d145bd995248f78726a0b6ab69612cf418e3118d0fe01bfe6f4c61b5072f73"
BASE="https://github.com/xyz-123a/xes3g5m-mirror/releases/download/xes3g5m"

mkdir -p "$DATA"

if [[ ! -f "$TAR" ]]; then
  echo "[fetch] downloading XES3G5M.tar.gz ..."
  if ! curl -fL --retry 3 --max-time 1800 -o "$TAR" "$BASE/XES3G5M.tar.gz"; then
    echo "[fetch] direct GitHub failed, retrying through gh-proxy.com ..."
    curl -fL --retry 3 --max-time 1800 -o "$TAR" "https://gh-proxy.com/$BASE/XES3G5M.tar.gz"
  fi
fi

echo "[fetch] verifying sha256 ..."
echo "$SHA  $TAR" | sha256sum -c -

echo "[fetch] extracting (skipping the multi-GB window-sequence files) ..."
tar xzf "$TAR" -C "$DATA" --exclude='*window_sequences*' --strip-components=1

if [[ "${1:-}" != "--keep-tar" ]]; then
  rm -f "$TAR"
fi

echo "[fetch] done:"
du -sh "$DATA"/* 2>/dev/null || true
echo "[fetch] next: python scripts/prepare_xes3g5m.py"
