"""Verify paired inputs and report the 204-clip Easy Turn / Jev-Tiny comparison."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median

CONDITIONS = {"clean": "原音", "pink_5dB": "5 dB 有色噪声"}
LABELS = ("complete", "incomplete")


def load_rows(path, hash_field, expected):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = {}
        for row in csv.DictReader(stream):
            key = row["id"], row["condition"]
            if key in rows or key not in expected or row["expected"] != expected[key]:
                raise ValueError(f"Unexpected or duplicate prediction: {path}: {key}")
            rows[key] = row
    if rows.keys() != expected.keys():
        raise ValueError(f"Incomplete predictions: {path}")
    return rows, {key: row[hash_field] for key, row in rows.items()}


def render(easy, jev):
    lines = [
        "# Easy Turn / Jev-Tiny：204 条真人普通话补充组",
        "",
        "仅统计原 96 条基线之外的 204 条（说完、未说完各 102 条）。两模型共享相同的 408 个输入。",
        "加噪沿用 Smart Turn 测试的固定种子 5 dB 一阶有色噪声，代码标识为 `pink_5dB`，不是严格粉噪。",
        "",
        "## 固定片段分类",
        "",
        "✓ 表示测试完成，不表示达到准确率门槛。Easy Turn 的 `backchannel`、`wait` 和 `unknown` 均不计为正确。",
        "",
        "| 通过 | 测试方法 | 测试意图 | 事件结果 |",
        "| --- | --- | --- | --- |",
    ]
    for condition, name in CONDITIONS.items():
        for model, rows, prediction in (("Easy Turn", easy, "easy"), ("Jev-Tiny", jev, "prediction")):
            selected = [row for (_, version), row in rows.items() if version == condition]
            correct = Counter(row["expected"] for row in selected if row[prediction] == row["expected"])
            other = sum(row[prediction] not in LABELS for row in selected)
            total = sum(correct.values())
            lines.append(f"| ✓ | {model} / {name} | 区分说完与未说完 | "
                         f"{total}/204（{total/204:.2%}）；说完 {correct['complete']}/102；"
                         f"未说完 {correct['incomplete']}/102；其他输出 {other} |")
    lines += ["", "## 计算时间", "",
              "Apple M3 Pro，CPU FP32，各配置 4 个线程。两任务部分并行，且计时范围不同，不能用这些数字比较模型速度。",
              "Easy Turn 记录转写与标签生成；Jev-Tiny 记录前端特征提取后的 worker 推理，并排除首条冷启动。",
              "", "| 条件 | Easy Turn P50 | Jev-Tiny P50 |", "| --- | ---: | ---: |"]
    for condition, name in CONDITIONS.items():
        easy_ms = median(float(row["easy_ms"]) for (_, version), row in easy.items() if version == condition)
        jev_ms = median(float(row["worker_ms"]) for (_, version), row in jev.items()
                        if version == condition and row["cold"] == "False")
        lines.append(f"| {name} | {easy_ms:.1f} ms | {jev_ms:.1f} ms |")
    lines += ["", "本测试不测流式误截断或端到端延迟。两组有重叠说话人，公开样本也可能与模型训练集重叠。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    manifest = Path("docs/smart-v2-remaining-results/input-clips.json")
    labels = {row["id"]: row["expected"] for row in json.loads(manifest.read_text())}
    if Counter(labels.values()) != dict.fromkeys(LABELS, 102):
        raise ValueError("Expected 102 unique clips per label")
    expected = {(clip, condition): label for clip, label in labels.items() for condition in CONDITIONS}
    easy, easy_hashes = load_rows(args.run/"easy.csv", "input_sha256", expected)
    jev, jev_hashes = load_rows(args.run/"jev/predictions.csv", "input_pcm_sha256", expected)
    with manifest.with_name("predictions.csv").open(newline="") as stream:
        smart_hashes = {(row["id"], row["condition"]): row["input_sha256"] for row in csv.DictReader(stream)
                        if row["model"] == "v3.2"}
    if easy_hashes != jev_hashes or easy_hashes != smart_hashes:
        raise ValueError("Paired inputs do not match the archived Smart Turn run")
    print(render(easy, jev), end="")


if __name__ == "__main__":
    main()
