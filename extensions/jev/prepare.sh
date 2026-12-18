#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "${1:?Usage: bash prepare.sh <repo-root>}" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
model="$repo/models/jev-tiny"
cache="$repo/.cache"
venv="$cache/jev-venv"
src=6eb215ad5501176fd09f134930cae2c1ba7bf938
rev=63057b786f90c0faf5a98ffaa285e05c9bb76a5d
mkdir -p "$model" "$cache"
case "$(uname -s):$(uname -m)" in
    Linux:x86_64) torch_version=2.10.0+cpu ;;
    Darwin:arm64) torch_version=2.10.0 ;;
    *)
        echo "Jev-Tiny requires Linux x86_64 or macOS arm64; use bash init.sh --lite to skip it." >&2
        exit 2 ;;
esac
hash_of() {
    python3 -c 'import hashlib,sys; f=open(sys.argv[1],"rb"); print(hashlib.file_digest(f,"sha256").hexdigest())' "$1"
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
if [ ! -x "$venv/bin/python" ] || [ ! -f "$venv/jev-revision" ] ||
    [ "$(cat "$venv/jev-revision")" != "$src" ]; then
    archive="$cache/jev-${src:0:7}.tar.gz"
    fetch "https://codeload.github.com/QwenAudio/Qwen-Audio-Jev/tar.gz/$src" "$archive" \
        4dd2d328a76033562500cf8c3b19478dbccd92a712b6213271977c025094aaa6
    pkg=$(mktemp -d "$cache/jev-src.XXXXXXXX")
    trap 'rm -rf "$pkg"' EXIT
    tar -xzf "$archive" -C "$pkg" --strip-components=1
    test -x "$venv/bin/python" || python3 -m venv "$venv"
    if [ "$torch_version" = 2.10.0+cpu ]; then
        "$venv/bin/python" -m pip --no-cache-dir install "torch==$torch_version" "torchaudio==$torch_version" \
            --extra-index-url https://download.pytorch.org/whl/cpu
    else
        "$venv/bin/python" -m pip --no-cache-dir install "torch==$torch_version" "torchaudio==$torch_version"
    fi
    "$venv/bin/python" -m pip --no-cache-dir install "${pkg}[hf]"
    printf '%s\n' "$src" > "$venv/jev-revision"
fi
if ! "$venv/bin/python" -c 'import scipy; assert scipy.__version__ == "1.17.1"'; then
    "$venv/bin/python" -m pip --no-cache-dir install scipy==1.17.1
fi
"$venv/bin/python" -c 'from qwen_audio_jev.hf_runner import JevModel; import sys, torch, transformers; assert torch.__version__ == sys.argv[1] and transformers.__version__ == "5.3.0"' "$torch_version"
echo "Jev-Tiny benchmark assets ready"
