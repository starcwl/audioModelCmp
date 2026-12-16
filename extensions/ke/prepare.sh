#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${1:?pass repository root}
CACHE="$ROOT/models/ke-semanticvad"
mkdir -p "$CACHE"
model=https://huggingface.co/KE-Team/KE-SemanticVAD/resolve/a6334c7a6c7f196a5aaa1baecaf39b2c36d7974a
dataset=https://huggingface.co/datasets/KE-Team/SemanticVAD-Dataset/resolve/b5b536e96076a156e79b7e6db9ca8fd100d3f976
check_hash() {
  local expected=$1 file=$2 actual
  [[ -f "$file" ]] || return 1
  if command -v sha256sum >/dev/null; then
    actual=$(sha256sum "$file")
  else
    actual=$(shasum -a 256 "$file")
  fi
  [[ "${actual%% *}" = "$expected" ]]
}
while read -r sha name; do
  check_hash "$sha" "$CACHE/$name" || {
    base=$model
    if [[ "$name" = testset_4400.json ]]; then base=$dataset; fi
    curl -fSL --retry 3 --connect-timeout 30 "$base/$name" -o "$CACHE/$name.tmp"
    check_hash "$sha" "$CACHE/$name.tmp" || { echo "KE-SemanticVAD format/checksum mismatch: $name" >&2; exit 1; }
    mv "$CACHE/$name.tmp" "$CACHE/$name"
  }
done < "$HERE/SHA256SUMS"
