"""Paired CPU evaluation of official Smart Turn V2 and existing V3.2 assets."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from transformers import Wav2Vec2FeatureExtractor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from input_manifest import digest, verify
from public_noise import add_colored_noise, decode
from extensions.smart_v2.model import Wav2Vec2ForEndpointing

REVISION = "3267e96b50db03fe030b9869eb35f849a5eea1fa"
SOURCE_REVISION = "c1ae9edb12ac48f4bf1cb9220f36302f5e0e1be9"
BASELINE = Path("public_manifest.json")
REMAINING = Path("public/remaining/manifest.json")
ASSETS = {
    "model.safetensors": "0c4429a3f55d42d055e08903eb961f6ec4021c9e35d489007f3dc4981b6b028b",
    "config.json": "31aa20aebdee3f961077a9482f909efce4d46199aabd848def1c4d9456e2c716",
    "preprocessor_config.json": "617bd0950f8cc9ac4062e8c73a7be60305ca5790a243df55fa6f44fb671b55b1",
}


def prepare():
    from huggingface_hub import snapshot_download
    snapshot_download("pipecat-ai/smart-turn-v2", revision=REVISION,
                      local_dir=ROOT / "models/smart-v2", allow_patterns=list(ASSETS))
    check_assets()


def check_assets():
    for name, expected in ASSETS.items():
        path = ROOT / "models/smart-v2" / name
        if digest(path) != expected:
            raise ValueError(f"V2 asset checksum mismatch: {path}")
    expected_v3 = "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f"
    if digest(ROOT / "models/smart.onnx") != expected_v3:
        raise ValueError("V3.2 asset checksum mismatch")


def validate_remaining(samples, baseline):
    ids = {row["id"] for row in samples}
    if (len(samples) != 204 or len(ids) != 204 or ids.intersection(row["id"] for row in baseline)
            or Counter(row["expected"] for row in samples) != {"complete": 102, "incomplete": 102}):
        raise ValueError("Expected 204 distinct clips outside the baseline, 102 per label")


def prepare_remaining():
    from real import materialize, select

    baseline = verify(BASELINE, 96)
    if REMAINING.is_file():
        validate_remaining(verify(REMAINING, 204), baseline)
        print("Reusing 204 verified clips outside the baseline")
        return
    upstream = select(per_label=None)
    baseline_ids = {row["id"] for row in baseline}
    if not baseline_ids.issubset(row["id"] for row in upstream):
        raise ValueError("Baseline contains clips outside the pinned source")
    samples = [row for row in upstream if row["id"] not in baseline_ids]
    validate_remaining(samples, baseline)
    REMAINING.parent.mkdir(parents=True, exist_ok=True)
    for row in samples:
        row["file"] = str(REMAINING.parent / Path(row["file"]).name)
    with ThreadPoolExecutor(max_workers=10) as pool:
        samples = list(pool.map(materialize, samples))
    failures = [row for row in samples if "error" in row]
    if failures:
        raise RuntimeError(f"Download incomplete: {failures[:3]}")
    temp = REMAINING.with_suffix(".tmp")
    temp.write_text(json.dumps(samples, ensure_ascii=False, indent=2) + "\n")
    verify(temp, 204)
    temp.replace(REMAINING)
    print(f"Downloaded and verified 204 clips: {REMAINING}")


def preprocess(processor, audio):
    # Match upstream V2 inference.py. Processor's audio path uses this extractor.
    return processor(audio, sampling_rate=16000, padding="max_length",
                     truncation=True, max_length=16 * 16000,
                     return_attention_mask=True, return_tensors="pt")


class V2Predictor:
    def __init__(self):
        path = ROOT / "models/smart-v2"
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(path, local_files_only=True)
        self.model, info = Wav2Vec2ForEndpointing.from_pretrained(
            path, local_files_only=True, output_loading_info=True,
            attn_implementation="eager")
        if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"Checkpoint loading mismatch: {info}")
        self.model.cpu().eval()
        self.parameters = sum(p.numel() for p in self.model.parameters())
        self.loading_info = info

    def __call__(self, audio):
        inputs = preprocess(self.processor, audio)
        with torch.inference_mode():
            return self.model(**inputs)["logits"][0].item()


def predict_row(predictor, audio, sample, condition, model):
    start = time.perf_counter()
    score = float(predictor(audio.copy()))
    elapsed = (time.perf_counter() - start) * 1000
    if not np.isfinite(score) or not 0 <= score <= 1:
        raise ValueError(f"Invalid probability: {score}")
    prediction = "complete" if score > 0.5 else "incomplete"
    return dict(id=sample["id"], expected=sample["expected"], condition=condition,
                model=model, score=score, prediction=prediction,
                correct=prediction == sample["expected"], compute_ms=elapsed,
                seconds=len(audio) / 16000,
                input_sha256=hashlib.sha256(audio.tobytes()).hexdigest())


def write_report(out, rows, metadata):
    lines = ["# Smart Turn V2 / V3.2 同输入 CPU 实测", "",
             f"时间：{metadata['start_utc']}；CPU：{metadata['cpu']}；线程：1；batch：1。", "",
             "## 固定片段分类", "",
             "✓ 表示真实推理完成，不表示所有样本判对。没有预先设定准确率验收线。", "",
             "| 通过 | 测试方法 | 测试意图 | 事件结果 |",
             "| --- | --- | --- | --- |"]
    for condition in ("clean", "pink_5dB"):
        for model in ("v2", "v3.2"):
            selected = [r for r in rows if r["condition"] == condition and r["model"] == model]
            counts = []
            for label in ("complete", "incomplete"):
                group = [r for r in selected if r["expected"] == label]
                counts.append(f"{label} {sum(r['correct'] for r in group)}/{len(group)}")
            correct = sum(r["correct"] for r in selected)
            times = np.percentile([r["compute_ms"] for r in selected], [50, 95])
            total = len(selected)
            lines.append(f"| ✓ | {model} / {condition}，{total} 条真人普通话 | 区分说完与未完 | "
                         f"判对 {correct}/{total} ({correct / total:.2%})；{'；'.join(counts)}；"
                         f"计算 P50/P95 {times[0]:.1f}/{times[1]:.1f} ms |")
    label_counts = metadata["label_counts"]
    lines += ["", "## 口径与边界", "",
              f"- 同一组 {label_counts['complete']} 条 complete 和 {label_counts['incomplete']} 条 incomplete；输入清单逐文件校验。",
              "- 噪声为固定种子的一阶有色噪声，5 dB SNR；不是严格粉噪。",
              "- V2：官方模型类，FP32 PyTorch CPU，eager attention；官方 16 秒右补零和 attention mask。",
              "- V3.2：项目现有 CPU ONNX 权重和 8 秒左补零。两者均使用 > 0.5 阈值。",
              "- 每个模型先预热一次，随后逐样本交替执行顺序；耗时包含预处理，不含加载、解码和加噪。",
              "- 输入逐条哈希必须配对相同；所有样本不足 8 秒，没有窗口截断差异。",
              "- 后端和精度不同，计算耗时仅代表这些部署配置，不用于推断架构固有速度。",
              "- 公开样本可能与训练数据重叠；不是生产盲测，也不是流式判停或端到端响应测试。",
              "", "逐条结果见 predictions.csv，配对分歧见 disagreements.csv，运行元数据见 run.json。"]
    if metadata["cohort"] == "remaining":
        lines.insert(8, "本报告只统计原 96 条基线之外的 204 条；不合并两组成绩。\n")
    (out / "report.md").write_text("\n".join(lines) + "\n")


def evaluate(out, cohort="baseline"):
    os.chdir(ROOT)
    check_assets()
    manifest = REMAINING if cohort == "remaining" else BASELINE
    samples = verify(manifest, 204 if cohort == "remaining" else 96)
    if cohort == "remaining":
        validate_remaining(samples, verify(BASELINE, 96))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(21752)
    from bench import ort_session, smart
    v2 = V2Predictor()
    v3 = ort_session(str(ROOT / "models/smart.onnx"))
    predictors = {"v2": v2, "v3.2": lambda audio: smart(v3, audio)}
    metadata = dict(start_utc=datetime.now(timezone.utc).isoformat(), platform=platform.platform(),
                    cpu=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
                    if sys.platform == "darwin" else platform.processor(),
                    v2_revision=REVISION, upstream_code_revision=SOURCE_REVISION,
                    v2_parameters=v2.parameters, loading_info=v2.loading_info,
                    threads=1, threshold=0.5, warmup_calls=1, attention="eager", cohort=cohort,
                    label_counts=Counter(row["expected"] for row in samples),
                    packages={p: importlib.metadata.version(p) for p in
                              ("torch", "transformers", "onnxruntime", "numpy", "scipy")})
    paths = [ROOT / "models/smart-v2" / name for name in ASSETS]
    if cohort == "remaining":
        paths.extend((ROOT / manifest, ROOT / "real.py"))
    paths += [ROOT / name for name in ("models/smart.onnx", "public_manifest.json",
                                      "public_noise.py", "bench.py", "models/whisper_features.py",
                                      "extensions/smart_v2/model.py", "extensions/smart_v2/evaluate.py")]
    metadata["sha256"] = {str(p.relative_to(ROOT)): digest(p) for p in paths}
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.json").write_text(json.dumps(metadata, indent=2))
    for predictor in predictors.values():
        predictor(decode(samples[0]["file"]))
    rows = []
    with (out / "predictions.csv").open("w") as stream:
        writer = None
        for index, sample in enumerate(samples):
            clean = decode(sample["file"])
            if len(clean) > 8 * 16000:
                raise ValueError("Clip exceeds shared 8 second context")
            noisy, _ = add_colored_noise(clean, sample["id"])
            for condition, audio in (("clean", clean), ("pink_5dB", noisy)):
                order = list(predictors) if index % 2 == 0 else list(reversed(predictors))
                for model in order:
                    row = predict_row(predictors[model], audio, sample, condition, model)
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
                    rows.append(row)
            print(f"{index + 1}/{len(samples)} {sample['id']}", flush=True)
    differences = []
    for index in range(0, len(rows), 2):
        a, b = sorted(rows[index:index + 2], key=lambda r: r["model"])
        assert a["input_sha256"] == b["input_sha256"]
        if a["prediction"] != b["prediction"]:
            differences.append(dict(id=a["id"], condition=a["condition"], expected=a["expected"],
                                    v2=a["prediction"], v3=b["prediction"]))
    with (out / "disagreements.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "condition", "expected", "v2", "v3"])
        writer.writeheader()
        writer.writerows(differences)
    metadata.update(status="OK", rows=len(rows), end_utc=datetime.now(timezone.utc).isoformat())
    (out / "run.json").write_text(json.dumps(metadata, indent=2))
    write_report(out, rows, metadata)
    print(out / "report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--cohort", choices=("baseline", "remaining"), default="baseline")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.prepare:
        os.chdir(ROOT)
        if args.cohort == "remaining":
            prepare_remaining()
        else:
            prepare()
    else:
        prefix = "smart-v2-remaining-" if args.cohort == "remaining" else "smart-v2-"
        out = args.out or ROOT / "runs" / (prefix + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
        evaluate(out.resolve(), args.cohort)


if __name__ == "__main__":
    main()
