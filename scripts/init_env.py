#!/usr/bin/env python3
"""Download all model weights + test audio (idempotent; fails loudly)."""
import os, sys, tarfile, urllib.request, subprocess, shutil
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
M, D = ROOT/'models', ROOT/'data'
FILES = [
 ('data/jfk.flac','https://github.com/openai/whisper/raw/main/tests/jfk.flac'),
 ('models/silero_vad.onnx','https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx'),
 ('models/ten-vad.onnx','https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx'),
 ('models/campplus.onnx','https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx'),
 ('models/smart-turn-v3.2-cpu.onnx','https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/f766f81d3cfdf7737ac64aad813d91bbfd56bf93/smart-turn-v3.2-cpu.onnx'),
 # VoxLock TSE (Apache-2.0): official sherpa-onnx release assets, enroll+chunk_int8 ~79MB
 ('models/voxlock_enroll.onnx','https://github.com/arbazsiddiqui/voxlock/releases/download/sherpa-onnx-models/voxlock_enroll.onnx'),
 ('models/voxlock_chunk_int8.onnx','https://github.com/arbazsiddiqui/voxlock/releases/download/sherpa-onnx-models/voxlock_chunk_int8.onnx'),
 ('models/sh.rnnn','https://github.com/richardpl/arnndn-models/raw/master/sh.rnnn'),
 ('models/sensevoice.tar.bz2','https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09.tar.bz2'),
]
for size in ('tiny','base'):
    for f in ('config.json','model.bin','tokenizer.json','vocabulary.txt'):
        FILES.append((f'models/fw-{size}/{f}', f'https://huggingface.co/Systran/faster-whisper-{size}/resolve/main/{f}'))

def fetch(rel, url):
    p = ROOT/rel
    if p.exists() and p.stat().st_size > 0:
        print(f'[skip] {rel} ({p.stat().st_size} bytes)'); return
    p.parent.mkdir(parents=True, exist_ok=True)
    print(f'[download] {rel} <- {url}', flush=True)
    tmp = p.with_suffix(p.suffix+'.part')
    try:
        urllib.request.urlretrieve(url, tmp)
    except Exception as e:
        tmp.unlink(missing_ok=True)
        sys.exit(f'ERROR downloading {rel} from {url}: {e}')
    if tmp.stat().st_size == 0:
        tmp.unlink(); sys.exit(f'ERROR empty download: {rel}')
    tmp.rename(p)

def main():
    if not shutil.which('ffmpeg'):
        sys.exit('ERROR: ffmpeg not found in PATH (required for audio decode / RNNoise). Install ffmpeg first.')
    for rel, url in FILES: fetch(rel, url)
    sv = list(M.glob('sherpa-onnx-sense-voice*'))
    if not sv:
        print('[extract] sensevoice.tar.bz2')
        with tarfile.open(M/'sensevoice.tar.bz2') as t: t.extractall(M)
    else:
        print(f'[skip] sensevoice extracted: {sv[0].name}')
    if os.environ.get('WITH_JEV') == '1':
        # Qwen-Audio-Jev-Tiny: code MIT, weights CC BY-NC-SA-4.0 (NON-COMMERCIAL).
        # ~1.85GB; opt-in only. See README license warning.
        repo = M/'jev-repo'
        if not repo.exists():
            subprocess.run(['git','clone','--depth','1','https://github.com/QwenAudio/Qwen-Audio-Jev',str(repo)],check=True)
        print('[jev] clone ready; download Tiny weights per jev-repo README into models/jev-repo/checkpoints/jev-tiny')
    else:
        print('[skip] Qwen-Audio-Jev (non-commercial weights, ~1.85GB). Set WITH_JEV=1 to fetch code; see README.')
    # generate noisy test wavs deterministically
    sys.path.insert(0, str(ROOT/'scripts'))
    import bench
    bench.gen_audio()
    print('init done. Run: make test')

if __name__ == '__main__':
    main()
