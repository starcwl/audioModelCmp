"""Fixed-prefix Noul turn completion with the official Jev-Tiny HF checkpoint."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median, quantiles
import subprocess
from time import perf_counter
import wave

MODEL = "FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny"
REV = "63057b786f90c0faf5a98ffaa285e05c9bb76a5d"
SOURCE = "6eb215ad5501176fd09f134930cae2c1ba7bf938"
QUESTION = "Has the speaker finished their current conversational turn by the end of this audio?"
CRITERIA = {"true": "The speaker has finished their turn.",
            "false": "The speaker has not finished their turn."}
THRESHOLD = 0.5
RATE = 16000
FIELDS = ("id", "condition", "expected", "prediction", "p_complete", "audio_ms",
          "cut_sample", "input_pcm_sha256", "source_sha256", "worker_ms", "cold")


def cases(root, remaining=False):
    if remaining:
        from input_manifest import verify

        for item in verify(root/"public/remaining/manifest.json", 204):
            for condition in ("clean", "pink_5dB"):
                yield item, condition, item["expected"], None
        return
    public = json.loads((root/"public_manifest.json").read_text())
    synthetic = json.loads((root/"manifest.json").read_text())
    if len(public) != 96 or sum(x["expected"] == "complete" for x in public) != 48:
        raise ValueError("expected the original balanced 96-case public set")
    for item in public:
        label = item["expected"]
        if label not in {"complete", "incomplete"}:
            raise ValueError(f"unexpected label {label}")
        yield item, "public_zh", label, None
    for item in synthetic:
        group = item["group"]
        if group == "incomplete_pause" and item["id"].endswith("_800"):
            yield item, item["noise"], "incomplete", item["pause_end"] - int(.48*RATE)
        elif group in {"short_end", "long_end"}:
            yield item, item["noise"], "complete", item["end_sample"] + int(.32*RATE)


def decode(path, cut):
    if cut is None:
        data = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
                                        "-ar", str(RATE), "-ac", "1", "-f", "s16le", "-"])
    else:
        with wave.open(str(path), "rb") as fp:
            if (fp.getframerate(), fp.getsampwidth(), fp.getnchannels()) != (RATE, 2, 1):
                raise ValueError(f"expected 16 kHz mono PCM16: {path.name}")
            data = fp.readframes(cut)
    if not data or len(data) % 2 or cut is not None and cut*2 != len(data):
        raise ValueError(f"invalid or truncated PCM: {path.name}")
    return data


def write_wav(file, pcm):
    with wave.open(str(file), "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        out.writeframes(pcm)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def report(out, rows, wall, threads, remaining=False):
    lines = ["# Qwen-Audio-3.1-Jev-Tiny：固定音频片段判停", "",
             f"官方 HF 权重：`{MODEL}@{REV}`。官方 SDK：`{SOURCE}`。",
             f"CPU FP32、{threads} 线程；Noul 原始 `P(说完)`，阈值 > {THRESHOLD}，未用测试集选阈值。",
             ("只统计原基线之外的 204 条真人普通话，分别测试原音和 5 dB 有色噪声。"
              if remaining else "公集与 Smart Turn 使用同一 96 条普通话，合成组与 Easy Turn 保持同一截断点。"),
             "公开样本可能与训练数据重合，不是生产数据。",
             "只听到切点为止。这里是固定片段分类，不是流式端点延迟、打断或语义生成。",
             f"推理批次总墙钟 {wall:.1f} 秒（含权重加载和 SDK 开销）。"
             "逐条计算 P50/P95 排除第一条冷启动，不含外部转码、端到端等待或网络。",
             "", "| 条件 | 标注 | 判对 | 判说完 | P50 CPU ms | P95 CPU ms | Brier |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for condition, label in sorted({(r["condition"], r["expected"]) for r in rows}):
        subset = [r for r in rows if (r["condition"], r["expected"]) == (condition, label)]
        timings = [r["worker_ms"] for r in subset if not r["cold"]]
        p50 = f"{median(timings):.1f}" if timings else "—"
        p95 = f"{quantiles(timings,n=20,method='inclusive')[-1]:.1f}" if len(timings)>1 else p50
        target = int(label=="complete")
        brier = sum((r["p_complete"]-target)**2 for r in subset)/len(subset)
        lines.append(f"| {condition} | {label} | {sum(r['prediction']==label for r in subset)}/{len(subset)} | "
                     f"{sum(r['prediction']=='complete' for r in subset)} | {p50} | {p95} | {brier:.3f} |")
    lines.extend(["", "[逐条预测](predictions.csv) · [官方 Noul 原始响应](raw_predictions.jsonl) · [运行信息](run_info.json)",
                  "", "概率很高也可能判错，下面列出最自信的 5 条误判。", "",
                  "| 样本 | 条件 | 标注 | 预测 | P(说完) |", "|---|---|---|---|---:|"])
    errors = sorted((a for a in rows if a["prediction"]!=a["expected"]),
                    key=lambda a: abs(a["p_complete"]-0.5), reverse=True)
    for a in errors[:5]:
        lines.append(f"| {a['id']} | {a['condition']} | {a['expected']} | {a['prediction']} | {a['p_complete']:.4f} |")
    (out/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def remaining_wav(path, source, sample_id, condition):
    import soundfile
    from public_noise import add_colored_noise, decode as decode_float

    audio = decode_float(source)
    if condition == "pink_5dB":
        audio, _ = add_colored_noise(audio, sample_id)
    soundfile.write(path, audio, RATE, subtype="FLOAT")
    return sha(audio.tobytes()), len(audio)/RATE*1000


def run(root, out, threads, smoke, remaining=False):
    from qwen_audio_jev.hf_runner import JevModel
    from importlib.metadata import version

    root, out = root.resolve(), out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    work = out/"sdk"
    inputs = out/"input"
    inputs.mkdir()
    selection = list(cases(root, remaining))
    expected = 408 if remaining else 144
    if len(selection) != expected:
        raise ValueError(f"expected {expected} cases, got {len(selection)}")
    if smoke:
        first = {}
        for case in selection:
            first.setdefault(case[1:3], case)
        selection = list(first.values())

    requests, metadata = [], {}
    for i,(row, condition, label, cut) in enumerate(selection):
        qid = f"turn_{i:03d}"
        src = root/row["file"]
        if sha(src.read_bytes()) != row["sha256"]:
            raise ValueError(f"input checksum does not match manifest: {row['id']}")
        wav = inputs/f"{qid}.wav"
        if remaining:
            input_hash, audio_ms = remaining_wav(wav, src, row["id"], condition)
        else:
            pcm = decode(src, cut)
            write_wav(wav, pcm)
            input_hash, audio_ms = sha(pcm), len(pcm)/2/RATE*1000
        requests.append(dict(question_id=qid, question=QUESTION, criteria=CRITERIA, task="noul",
                             audio=[str(wav)]))
        metadata[qid] = dict(id=row["id"], condition=condition, expected=label,
                             audio_ms=audio_ms, cut_sample=cut, input_pcm_sha256=input_hash,
                             source_sha256=row["sha256"], cold=(i==0))
    checkpoint = root/"models/jev-tiny"
    model = JevModel(checkpoint=checkpoint, work_dir=work, gpus=0)
    started = perf_counter()
    results = model.infer_batch(requests)
    wall = perf_counter()-started
    if len(results) != len(requests):
        raise ValueError(f"expected {len(requests)} predictions, got {len(results)}")
    timing = {}
    for directory in work.glob("request_*"):
        qid = json.loads((directory/"request.json").read_text())["question_id"]
        for line in (directory/"runtime.log").read_text().splitlines():
            if '"HF_INFERENCE_PASS"' in line and line.startswith("{"):
                timing[qid] = float(json.loads(line)["elapsed_seconds"])*1000
    rows = []
    with (out/"raw_predictions.jsonl").open("w", encoding="utf-8") as raw:
        for req, obj in zip(requests, results):
            qid = req["question_id"]
            answer = obj["answers"][qid]
            p = answer["noul"]
            if answer["type"] != "noul" or isinstance(p, bool) or not math.isfinite(p) or not 0<=p<=1:
                raise ValueError(f"invalid Noul response: {qid}")
            rows.append(dict(metadata[qid], p_complete=p,
                             prediction="complete" if p>THRESHOLD else "incomplete", worker_ms=timing[qid]))
            raw.write(json.dumps(dict(qid=qid, id=metadata[qid]["id"], response=obj))+"\n")
    with (out/"predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    info = dict(model=MODEL, model_revision=REV, sdk_revision=SOURCE, device="cpu", precision="fp32",
                count=len(rows), smoke=smoke, threads=threads, threshold=THRESHOLD, prompt=QUESTION,
                criteria=CRITERIA, batch_wall_s=wall,
                packages={x:version(x) for x in ("torch","torchaudio","transformers","qwen-audio-jev")})
    if remaining:
        info.update(cohort="remaining", input_pcm_format="f32le")
    (out/"run_info.json").write_text(json.dumps(info, indent=2)+"\n")
    report(out, rows, wall, threads, remaining)
    print(f"Jev-Tiny classified {len(rows)} fixed prefixes in {wall:.1f} seconds", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--remaining", action="store_true", help="score original and noisy versions of the 204 additional clips")
    p.add_argument("--smoke", action="store_true", help="one clip per condition/label, not the reported benchmark")
    args = p.parse_args()
    if not 1 <= args.threads <= 8:
        p.error("--threads must be 1–8")
    os.environ.update(OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    root, out = args.root.resolve(), args.out.resolve()
    if args.remaining:
        import sys

        os.chdir(root)
        sys.path.insert(0, str(root))
    run(root, out, args.threads, args.smoke, args.remaining)
