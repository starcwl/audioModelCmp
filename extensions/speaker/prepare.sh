#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "${1:?usage: bash prepare.sh <repo-root>}" && pwd)
cd "$repo"
py=.venv/bin/python
assets="$repo/models/speaker"
mkdir -p "$assets"/{vox,eres,fixtures} "$repo/.cache"
# ModelScope 1.34 imports pkg_resources, which newer setuptools releases remove.
"$py" -m pip install -c requirements.txt 'setuptools==80.9.0' 'voxlock==1.3.1' 'modelscope==1.34.0' 'addict==2.4.0'
hash_of() {
    "$py" -c 'import hashlib,sys; f=open(sys.argv[1],"rb"); print(hashlib.file_digest(f,"sha256").hexdigest())' "$1"
}
fetch() {
    local url=$1 path=$2 sha=$3
    if [ -f "$path" ] && [ "$(hash_of "$path")" = "$sha" ]; then return; fi
    curl -fLsS --retry 2 --connect-timeout 20 --max-time 360 -o "$path.part" "$url"
    if [ "$(hash_of "$path.part")" != "$sha" ]; then
        echo "speaker asset checksum mismatch: $path" >&2
        rm -f "$path.part"
        return 1
    fi
    mv "$path.part" "$path"
}
vox_base=https://huggingface.co/arbazsiddiqui/voxlock/resolve/2413b292bc2c337bfc19a9802aaf3e011e68e9c4/onnx/v2
fetch "$vox_base/enroll.onnx" "$assets/vox/enroll.onnx" 81f305c9b7a32f13d1401f53bb4c6301826a607c9e807e60912f36ef1b9fae29
fetch "$vox_base/chunk_int8.onnx" "$assets/vox/chunk_int8.onnx" c50ffdc8d723fd4f91cb08889f3d0143491f95967b705f35c444a0b4afe88172

eres_base=https://modelscope.cn/models/iic/speech_eres2netv2_sv_zh-cn_16k-common/resolve/1cf80d41fb3435bd3d8df185b5c423333b2db42a
fetch "$eres_base/pretrained_eres2netv2.ckpt" "$assets/eres/pretrained_eres2netv2.ckpt" 0eb4057106b2573dd7b132cf0c36273ab29afd192c1610f80baa9c556dbb963c
fetch "$eres_base/examples/speaker1_a_cn_16k.wav" "$assets/fixtures/speaker1_a_cn_16k.wav" 5f20ce0ddc378ca3239d3ce864b1142726a46a1221ae553912e4e142045df58b
fetch "$eres_base/examples/speaker1_b_cn_16k.wav" "$assets/fixtures/speaker1_b_cn_16k.wav" 20745dc08a4281894d146140b99b9ef7417ac681119b7f7202f553cdf1a85f65
fetch "$eres_base/examples/speaker2_a_cn_16k.wav" "$assets/fixtures/speaker2_a_cn_16k.wav" 8a6cffa452df32ef10503f7992f22ffcdd7f16c4e0273d13311bc5cdcb13abf4

nomo_rev=ab0d1fe2d66b1c4d20aded76f5753c7d91d07e1c
nomo_hash=0acf2f3e75409b172771663fd1bee31af2760dba4e25b1353d2c26726b6412d1
if [ ! -f "$assets/nomo/.benchmark-revision" ] || [ "$(cat "$assets/nomo/.benchmark-revision")" != "$nomo_rev" ] ||
    [ ! -f "$assets/nomo/nomo_pvad.py" ] || [ ! -f "$assets/nomo/weights/nomo_pvad.pt" ] ||
    [ "$(hash_of "$assets/nomo/weights/nomo_pvad.pt")" != "$nomo_hash" ]; then
    fetch "https://codeload.github.com/tuya/nomo-pvad/tar.gz/$nomo_rev" "$repo/.cache/speaker-nomo.tar.gz" ba81d77ce4bb7de6ba4e8a99c1144f12391afd2bab8663055fad27aa59634f09
    staging=$(mktemp -d "$assets/nomo-XXXXXXXX")
    trap 'rm -rf "$staging"' EXIT
    tar -xzf "$repo/.cache/speaker-nomo.tar.gz" -C "$staging" --strip-components=1
    test "$(hash_of "$staging/weights/nomo_pvad.pt")" = "$nomo_hash"
    printf '%s\n' "$nomo_rev" > "$staging/.benchmark-revision"
    rm -rf "$assets/nomo"
    mv "$staging" "$assets/nomo"
    trap - EXIT
fi

HF_HUB_OFFLINE=1 "$py" -c 'import voxlock, torch, torchaudio; from modelscope.models.audio.sv.ERes2NetV2 import ERes2NetV2'
echo "Speaker benchmark assets ready"
