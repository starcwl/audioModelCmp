#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:---full}
case "$mode" in --full|--lite) ;; *) echo "usage: bash init.sh [--lite]" >&2; exit 2;; esac
source ./system_deps.sh
audio_system_deps
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
mkdir -p models/fsmn .cache
if ! test -x .venv/bin/python || ! .venv/bin/python -m pip --version >/dev/null 2>&1; then
    "$AUDIOCMP_BOOTSTRAP_PYTHON" -m venv .venv
fi
py=.venv/bin/python
if "$py" -m pip install --only-binary=onnxruntime,sherpa-onnx,sherpa-onnx-core -r requirements.txt; then
    "$py" -c 'from importlib.metadata import version; print("ONNX Runtime:", version("onnxruntime")); print("sherpa-onnx:", version("sherpa-onnx")); print("FunASR ONNX:", version("funasr-onnx"))'
else
    pip_rc=$?
    "$py" -c 'import platform, sys; libc = platform.libc_ver()[1] or "unknown"; print(f"Dependency setup failed: Python {sys.version.split()[0]}, {platform.system()} {platform.machine()}, libc {libc}", file=sys.stderr)' || true
    echo "Check the error above for the missing package, your pip index and supported wheel tags." >&2
    exit "$pip_rc"
fi
download() {
    local url=$1 dest=$2
    test -s "$dest" && return
    curl -fLsS --retry 2 --connect-timeout 20 -o "$dest.tmp" "$url"
    mv "$dest.tmp" "$dest"
}
check() {
    if command -v sha256sum >/dev/null; then sha256sum -c "$1"; else shasum -a 256 -c "$1"; fi
}
download https://raw.githubusercontent.com/snakers4/silero-vad/446da2ad95fc90d67a3b12e12ea3f5410b9b3ec4/src/silero_vad/data/silero_vad.onnx models/silero.onnx
download https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/f766f81d3cfdf7737ac64aad813d91bbfd56bf93/smart-turn-v3.2-cpu.onnx models/smart.onnx
base=https://huggingface.co/funasr/fsmn-vad-onnx/resolve/f6e9fbb4cefa7397216c763f21307993f147f585
download "$base/model.onnx" models/fsmn/model.onnx
download "$base/vad.yaml" models/fsmn/upstream.yaml
download "$base/vad.mvn" models/fsmn/am.mvn
"$py" -c 'from pathlib import Path; p=Path("models/fsmn"); (p/"config.yaml").write_text((p/"upstream.yaml").read_text().replace("vad_post_conf:", "model_conf:"))'
check MODEL_SHA256.txt
test -d models/vits-piper-zh_CN-xiao_ya-medium-int8 || {
    download https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-zh_CN-xiao_ya-medium-int8.tar.bz2 .cache/zh.tar.bz2
    tar -xjf .cache/zh.tar.bz2 -C models
}
# One generated corpus per checkout; verify every file before reusing.
if ! "$py" -c 'from input_manifest import verify; verify("manifest.json",102)' 2>/dev/null; then
    "$py" -c 'from bench import make_audio; make_audio(); from input_manifest import seal; seal("manifest.json")'
fi
"$py" real.py --prepare
if [ "$mode" = --full ]; then
    if [ "$(uname -s)" = Linux ]; then
        "$py" -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0' 'torchaudio==2.11.1'
    else
        "$py" -m pip install 'torch==2.15.0' 'torchaudio==2.11.1'
    fi
    "$py" -m pip install -c requirements.txt 'transformers==4.57.6' peft accelerate tiktoken more-itertools loguru psutil ruamel.yaml jsonlines rich colorama pandas tabulate matplotlib pillow gdown conformer tensorboardX einops librosa
    "$py" -m pip install --no-deps 'gxl_ai_utils==1.6.1' 'openai-whisper==20250625'
    mkdir -p models/qwen
    base=https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775
    for f in config.json tokenizer.json merges.txt tokenizer_config.json vocab.json generation_config.json; do download "$base/$f" models/qwen/"$f"; done
    easy_src=fe175eaa8442c9a0834acf29f8640ee74c2aceca
    if [ ! -d models/Easy-Turn-main ]; then
        download "https://codeload.github.com/ASLP-lab/Easy-Turn/tar.gz/$easy_src" .cache/easy-src.tar.gz
        tar -xzf .cache/easy-src.tar.gz -C models
        mv "models/Easy-Turn-$easy_src" models/Easy-Turn-main
    fi
    "$py" - <<'PY'
from pathlib import Path
p=Path('models/Easy-Turn-main/Easy_Turn/wenet/squeezeformer/conv2d.py')
s=p.read_text()
old='from torch.nn.modules.conv import _ConvNd, _size_2_t, Union, _pair, Tensor, Optional'
if old in s: p.write_text(s.replace(old,'from torch.nn.modules.conv import _ConvNd, _size_2_t, _pair\nfrom typing import Union, Optional\nfrom torch import Tensor'))
PY
    url=https://huggingface.co/ASLP-lab/Easy-Turn/resolve/7d1f8b06776b575ac22e2fd4aa7913da2f4b8b98/checkpoint.pt
    if [ ! -s models/easy.pt ]; then
        curl -fLsS --retry 3 --connect-timeout 20 -C - "$url" -o .cache/easy.pt.part
        mv .cache/easy.pt.part models/easy.pt
    fi
    printf '%s  %s\n' 1cb535bb0ffe3ffa0ac941bae4898aeb87adef7b88bb58f665af08eded6f6070 models/easy.pt > .cache/easy.sha
    check .cache/easy.sha
fi
if [ "$mode" = --full ]; then
    bash extensions/speaker/prepare.sh "$PWD"
    bash extensions/ke/prepare.sh "$PWD"
    bash extensions/jev/prepare.sh "$PWD"
fi
printf '%s\n' "$mode" > .cache/profile.tmp
mv .cache/profile.tmp .cache/profile
echo "Environment ready: $mode"
