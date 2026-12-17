"""Causal replay with one shared VAD candidate schedule for V2 and V3.2."""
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
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from input_manifest import digest, verify

SR = 16000
FRAME = 512
MODELS = ("v2", "v3.2")


def candidate_samples(probabilities):
    """Match bench.run: 3 onset frames, 7 silent frames, then every 4 frames."""
    consecutive = gap = 0
    seen = False
    candidates = []
    for index, probability in enumerate(probabilities, 1):
        consecutive = consecutive + 1 if probability >= 0.5 else 0
        seen = seen or consecutive >= 3
        if not seen:
            continue
        gap = 0 if probability >= 0.35 else gap + 1
        if gap >= 7 and (gap - 7) % 4 == 0:
            candidates.append(index * FRAME)
    return candidates


def endpoint_result(sample, model, trigger):
    delay = None if trigger is None else (trigger - sample["end_sample"]) * 1000 / SR
    outcome = "miss" if delay is None or delay > 2000 else "early" if delay < -64 else "on_time"
    return dict(**sample, model=model, trigger_sample=trigger,
                trigger_ms=None if trigger is None else trigger * 1000 / SR,
                delay_ms=delay, outcome=outcome)


def replay(sample, audio, candidates, predictors, emit, order_offset=0):
    """Score identical prefixes until both first endpoints are known."""
    first = dict.fromkeys(MODELS)
    evaluated = 0
    for index, timestamp in enumerate(candidates):
        prefix = audio[:timestamp]
        audio_hash = hashlib.sha256(prefix.tobytes()).hexdigest()
        order = MODELS if (index + order_offset) % 2 == 0 else MODELS[::-1]
        for model in order:
            start = time.perf_counter()
            score = float(predictors[model](prefix.copy()))
            elapsed = (time.perf_counter() - start) * 1000
            if not np.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f"Invalid {model} probability: {score}")
            before_first = first[model] is None
            if before_first and score > 0.5:
                first[model] = timestamp
            emit(dict(id=sample["id"], noise=sample["noise"], model=model,
                      candidate_sample=timestamp, candidate_ms=timestamp * 1000 / SR,
                      input_samples=len(prefix), input_sha256=audio_hash,
                      score=score, compute_ms=elapsed, before_first_endpoint=before_first))
        evaluated += 1
        if all(value is not None for value in first.values()):
            break
    return [endpoint_result(sample, model, first[model]) for model in MODELS], evaluated


def read_audio(path):
    with wave.open(str(path), "rb") as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (SR, 1, 2):
            raise ValueError(f"Expected 16 kHz mono PCM16: {path}")
        audio = np.frombuffer(stream.readframes(stream.getnframes()), "<i2").astype(np.float32) / 32768
    if len(audio) > 16 * SR:
        raise ValueError(f"V2 would truncate the beginning-based 16 second input: {path}")
    return audio


class CsvLog:
    def __init__(self, path):
        self.stream = path.open("w")
        self.writer = None

    def append(self, row):
        if self.writer is None:
            self.writer = csv.DictWriter(self.stream, fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)
        self.stream.flush()

    def close(self):
        self.stream.close()


def pct(rows, outcome):
    count = sum(row["outcome"] == outcome for row in rows)
    return f"{count}/{len(rows)} ({count / len(rows):.1%})" if rows else "N/A"


def quantiles(values):
    return "/".join(f"{v:.1f}" for v in np.percentile(values, [50, 95])) if values else "N/A"


def report(out, results, scores, metadata):
    lines = ["# Smart Turn V2 / V3.2：相同 VAD 候选时点流式回放", "",
             f"UTC：{metadata['start_utc']}；CPU：{metadata['cpu']}；单线程 CPU、batch 1。", "",
             "✓ 表示测试执行完成，不是模型效果通过验收。未设定效果验收线。", "",
             "## 未完表达的句中误切", "",
             "测试方法：每条件 27 条未完停顿，480/800/1200 ms 各 9 条。测试意图：避免用户说完前触发。", "",
             "| 通过 | 条件 | 模型 | 误切率 | 480 ms 误切 | 800 ms 误切 | 1200 ms 误切 |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for noise in ("clean", "pink_5dB"):
        for model in MODELS:
            subset = [r for r in results if r["noise"] == noise and r["model"] == model]
            pauses = [r for r in subset if r["group"] == "incomplete_pause"]
            by_gap = [pct([r for r in pauses if r["id"].endswith(f"_{gap}")], "early")
                      for gap in (480, 800, 1200)]
            lines.append(f"| ✓ | {noise} | {model} | {pct(pauses, 'early')} | " + " | ".join(by_gap) + " |")
    lines += ["", "## 真正句末与完整短句后续说", "",
              "测试意图：检查提前判停、漏判和正确触发的音频时轴等待。P50/P95 只统计 on_time，样本数单列。", "",
              "| 通过 | 条件 | 模型 | 真句末提前 | 真句末漏判 | 正确触发数 | 等待 P50/P95 ms | 完整短句续说提前 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for noise in ("clean", "pink_5dB"):
        for model in MODELS:
            subset = [r for r in results if r["noise"] == noise and r["model"] == model]
            ends = [r for r in subset if r["group"].endswith("_end")]
            correct = [r["delay_ms"] for r in ends if r["outcome"] == "on_time"]
            clauses = [r for r in subset if r["group"] == "complete_clause_pause"]
            lines.append(f"| ✓ | {noise} | {model} | {pct(ends, 'early')} | {pct(ends, 'miss')} | "
                         f"{len(correct)}/{len(ends)} | {quantiles(correct)} | {pct(clauses, 'early')} |")
    lines += ["", "## 候选推理计算耗时", "",
              "测试方法：每个已执行候选均对两模型运行；各预热一次，交替顺序，计时包含预处理。", "",
              "| 通过 | 模型 | 推理次数 | CPU 计算 P50/P95 ms |",
              "| --- | --- | --- | --- |"]
    for model in MODELS:
        times = [r["compute_ms"] for r in scores if r["model"] == model]
        lines.append(f"| ✓ | {model} | {len(times)} | {quantiles(times)} |")
    lines += ["", "## 协议与限制", "",
              "- Silero 32 ms 因果分帧，连续 3 帧概率 >=0.5 后开始检测；概率 <0.35 计静音。",
              "- 静音 224 ms 给出首个候选，持续静音每 128 ms 重判；新语音将静音计数清零。",
              "- 每条 WAV 只计算一份 VAD 和候选表，与模型结果无关；已执行候选的两模型时点和原始前缀哈希完全相同。",
              "- 两模型各自取第一个 >0.5 的候选；先触发的模型仍参与配对计算。两模型都触发后不再推理，后续候选仍保留在 candidates.csv。",
              "- 早于最终标注句末超过 64 ms 算 early；超过句末 2 s 或无触发算 miss。单独统计完整短句后续说，不计入未完表达误切率。",
              "- 只输入 audio[:candidate_sample]，绝不输入未来语音；最后不足一帧仅对 VAD 右补零，时间戳最多多出 31.94 ms。",
              "- V2 保留官方 16 秒右补零，V3.2 保留 8 秒末尾窗口左补零；最长输入及超过 8 秒的候选数见 run.json。",
              "- V2 为 FP32 PyTorch eager，V3.2 为量化 CPU ONNX。使用相同原始前缀，不强行改变模型内部预处理。",
              "- 这是因果音频回放，不是实时调度仿真。等待不含计算、排队、网络、生成或播放；计算耗时高于 128 ms 时不能直接按此频率实时串行部署。",
              "- 102 段单一合成说话者音频：51 干净及其 5 dB 一阶有色噪声配对；不能外推真人、真实噪声或生产抢话率。",
              "", "逐条结果：results.csv；候选分数：scores.csv；完整 VAD：vad.csv；完整候选表：candidates.csv；输入标注：manifest.json。"]
    (out / "report.md").write_text("\n".join(lines) + "\n")


def metadata_for(v2):
    from extensions.smart_v2.evaluate import ASSETS, REVISION, SOURCE_REVISION
    paths = ["manifest.json", "models/silero.onnx", "models/smart.onnx", "bench.py",
             "models/whisper_features.py", "extensions/smart_v2/stream.py",
             "extensions/smart_v2/evaluate.py", "extensions/smart_v2/model.py"]
    paths += [f"models/smart-v2/{name}" for name in ASSETS]
    return dict(status="RUNNING", start_utc=datetime.now(timezone.utc).isoformat(),
                platform=platform.platform(),
                cpu=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
                if sys.platform == "darwin" else platform.processor(),
                v2_revision=REVISION, upstream_code_revision=SOURCE_REVISION,
                v2_parameters=v2.parameters, loading_info=v2.loading_info,
                threads=1, batch=1, threshold=0.5, warmup_calls=1,
                sha256={p: digest(ROOT / p) for p in paths},
                packages={p: importlib.metadata.version(p) for p in
                          ("torch", "transformers", "onnxruntime", "numpy", "scipy")})


def evaluate(out):
    import torch
    from extensions.smart_v2.evaluate import V2Predictor, check_assets
    os.chdir(ROOT)
    from bench import ort_session, silero, smart
    check_assets()
    if digest("models/silero.onnx") != "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31":
        raise ValueError("Silero checksum mismatch")
    samples = verify("manifest.json", 102)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(21752)
    v2 = V2Predictor()
    v3, vad = ort_session("models/smart.onnx"), ort_session("models/silero.onnx")
    predictors = {"v2": v2, "v3.2": lambda audio: smart(v3, audio)}
    metadata = metadata_for(v2)
    out.mkdir(parents=True, exist_ok=False)
    (out / "manifest.json").write_bytes((ROOT / "manifest.json").read_bytes())
    (out / "run.json").write_text(json.dumps(metadata, indent=2))
    logs = {name: CsvLog(out / f"{name}.csv") for name in ("vad", "candidates", "scores", "results")}
    scores, results = [], []
    def emit(row):
        scores.append(row)
        logs["scores"].append(row)
    try:
        for predictor in predictors.values():
            predictor(read_audio(samples[0]["file"])[:2 * SR])
        for index, sample in enumerate(samples):
            audio = read_audio(sample["file"])
            probabilities = silero(vad, audio)
            candidates = candidate_samples(probabilities)
            for frame, probability in enumerate(probabilities, 1):
                logs["vad"].append(dict(id=sample["id"], noise=sample["noise"],
                                        frame_end_sample=frame * FRAME, probability=probability))
            rows, count = replay(sample, audio, candidates, predictors, emit, index)
            for position, timestamp in enumerate(candidates):
                logs["candidates"].append(dict(id=sample["id"], noise=sample["noise"],
                                               candidate_sample=timestamp, evaluated=position < count))
            for row in rows:
                logs["results"].append(row)
            results.extend(rows)
            print(f"{index + 1}/102 {sample['id']} {sample['noise']} candidates={count}/{len(candidates)} "
                  + " ".join(f"{r['model']}={r['outcome']}:{r['delay_ms']}ms" for r in rows), flush=True)
        if len(results) != 204:
            raise ValueError("Incomplete replay results")
        metadata.update(status="OK", result_rows=len(results), scored_rows=len(scores),
                        max_input_seconds=max(r["input_samples"] for r in scores) / SR,
                        paired_candidates_over_8s=sum(r["input_samples"] > 8 * SR for r in scores) // 2)
        report(out, results, scores, metadata)
    except Exception as error:
        metadata.update(status="FAILED", error=str(error))
        raise
    finally:
        for log in logs.values():
            log.close()
        metadata["end_utc"] = datetime.now(timezone.utc).isoformat()
        (out / "run.json").write_text(json.dumps(metadata, indent=2))
    print(out / "report.md", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or ROOT / "runs" / ("smart-stream-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    evaluate(out.resolve())


if __name__ == "__main__":
    main()
