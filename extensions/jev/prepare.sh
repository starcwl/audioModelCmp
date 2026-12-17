#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "${1:?Usage: bash prepare.sh <repo-root>}" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
model="$repo/models/jev-tiny"
cache="$repo/.cache"
bootstrap_python=${AUDIOCMP_BOOTSTRAP_PYTHON:-${AUDIOCMP_PYTHON:-python3}}
export AUDIOCMP_BOOTSTRAP_PYTHON="$bootstrap_python"
rev=63057b786f90c0faf5a98ffaa285e05c9bb76a5d
mkdir -p "$model" "$cache"
if [ "$(uname -s)" != Linux ] || [ "$(uname -m)" != x86_64 ]; then
    echo "This Jev-Tiny setup is tested on Linux x86_64; use bash init.sh --lite to skip it." >&2
    exit 2
fi
hash_of() {
    "$bootstrap_python" -c 'import hashlib,sys; f=open(sys.argv[1],"rb"); print(hashlib.file_digest(f,"sha256").hexdigest())' "$1"
}
fetch() {
    local url=$1 dest=$2 expected=$3
    if [ -f "$dest" ] && [ "$(hash_of "$dest")" = "$expected" ]; then return; fi
    case "$dest" in
        *.safetensors)
            if [ -f "$dest.part" ] && [ "$(hash_of "$dest.part")" = "$expected" ]; then
                mv "$dest.part" "$dest"; return
            fi
            curl -fLsS --retry 3 --connect-timeout 30 --max-time 1800 -C - -o "$dest.part" "$url" ;;
        *) curl -fLsS --retry 3 --connect-timeout 30 --max-time 180 -o "$dest.part" "$url" ;;
    esac
    if [ "$(hash_of "$dest.part")" != "$expected" ]; then
        echo "Jev asset checksum mismatch: $dest" >&2
        rm -f "$dest.part"
        return 1
    fi
    mv "$dest.part" "$dest"
}
base="https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/resolve/$rev"
while read -r digest name; do
    fetch "$base/$name" "$model/$name" "$digest"
done < "$here/SHA256SUMS"
source "$repo/locked_env.sh"
audio_uv install
venv="$cache/jev-venv"
audio_sync "$repo/lock/jev" "$venv" install
"$venv/bin/python" -c 'from qwen_audio_jev.hf_runner import JevModel; import torch, transformers; assert torch.__version__ == "2.10.0+cpu" and transformers.__version__ == "5.3.0"'
echo "Jev-Tiny benchmark assets ready"
