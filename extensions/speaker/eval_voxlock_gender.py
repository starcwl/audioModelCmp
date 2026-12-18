"""Evaluate VoxLock on matched same- and mixed-gender speech overlaps."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import random
from statistics import median

import numpy as np
import soundfile as sf

from public_noise import SNR_DB, add_colored_noise
from .eval_speaker import SR, VOX_CHUNK, csv_dump, power, read, si_sdr

GROUPS = ("men", "women")
CONDITIONS = ("clean", "pink_5dB")
COUNT = 10


def sample_speakers(root, seed):
    rng = random.Random(seed)
    return {
        group: rng.sample(sorted((root / group).glob("*.wav")), COUNT)
        for group in GROUPS
    }


def pair_speakers(selected):
    for group, cross_group in (GROUPS, GROUPS[::-1]):
        for index, target in enumerate(selected[group]):
            yield target, (
                selected[group][(index + 1) % COUNT],
                selected[cross_group][index],
            )


def normalize(audio):
    energy = power(audio)
    if not np.isfinite(energy) or energy <= 0:
        raise ValueError("speech segment must have finite nonzero energy")
    return (audio * (.035 / np.sqrt(energy))).astype(np.float32)


def prepare_pair_set(target, interferers):
    split = min(len(target) // 2, 3 * SR)
    reference = np.pad(target[:split], (0, 3 * SR - split))
    length = min(len(target) - split, *(len(other) for other in interferers))
    length = length // VOX_CHUNK * VOX_CHUNK
    if not length:
        raise ValueError("not enough audio for one streaming block")
    return reference, split, normalize(target[split:split + length]), [
        normalize(other[:length]) for other in interferers
    ]


def replay(model, reference, mixture):
    stream = model.stream(reference)
    parts = [stream.push(mixture[start:start + VOX_CHUNK])
             for start in range(0, len(mixture), VOX_CHUNK)]
    output = np.concatenate([*parts, stream.flush()])
    if output.shape != mixture.shape or not np.all(np.isfinite(output)):
        raise ValueError("VoxLock output is misaligned or nonfinite")
    return output


def write_audio(path, samples):
    sf.write(path, samples, SR, subtype="FLOAT")


def evaluate(model, selected, out, seed):
    audio = {path: read(path) for paths in selected.values() for path in paths}
    rows = []
    for target, interferers in pair_speakers(selected):
        reference, split, clean_target, stems = prepare_pair_set(
            audio[target], [audio[path] for path in interferers])
        folder = out / "audio" / target.parent.name / target.stem
        folder.mkdir(parents=True)
        write_audio(folder / "enrollment.wav", reference)
        write_audio(folder / "target.wav", clean_target)
        for other, clean_other in zip(interferers, stems, strict=True):
            relation = "same" if other.parent == target.parent else "mixed"
            clean = clean_target + clean_other
            noise_key = f"{seed}:{target.parent.name}/{target.name}"
            noisy, digest = add_colored_noise(clean, noise_key)
            if np.max(np.abs(clean)) >= 1 or np.max(np.abs(noisy)) >= .99:
                raise ValueError(f"mixture has insufficient headroom: {target}, {other}")
            write_audio(folder / f"{relation}_interferer.wav", clean_other)
            for condition, mixture in zip(CONDITIONS, (clean, noisy), strict=True):
                output = replay(model, reference, mixture)
                prefix = f"{relation}_{condition}"
                write_audio(folder / f"{prefix}_input.wav", mixture)
                write_audio(folder / f"{prefix}_output.wav", output)
                input_score = si_sdr(mixture, clean_target)
                output_score = si_sdr(output, clean_target)
                rows.append(dict(
                    target=f"{target.parent.name}/{target.name}",
                    interferer=f"{other.parent.name}/{other.name}",
                    target_group=target.parent.name, relation=relation, condition=condition,
                    enrollment_s=split / SR, test_s=len(mixture) / SR,
                    input_si_sdr_db=float(input_score), output_si_sdr_db=float(output_score),
                    improvement_db=float(output_score - input_score),
                    measured_noise_snr_db=(float(10 * np.log10(power(clean) / power(noisy - clean)))
                                           if condition != "clean" else None),
                    input_sha256=digest if condition != "clean" else None,
                ))
    return rows


def summarize(rows):
    summary = []
    for relation in ("same", "mixed"):
        for group in (*GROUPS, "all"):
            for condition in CONDITIONS:
                batch = [row for row in rows if row["relation"] == relation
                         and row["condition"] == condition
                         and (group == "all" or row["target_group"] == group)]
                summary.append(dict(
                    relation=relation, target_group=group, condition=condition, count=len(batch),
                    input_db=median(row["input_si_sdr_db"] for row in batch),
                    output_db=median(row["output_si_sdr_db"] for row in batch),
                    improvement_db=median(row["improvement_db"] for row in batch),
                    improved=sum(row["improvement_db"] > 0 for row in batch),
                ))
    return summary


def write_report(out, selected, rows, seed):
    summary = summarize(rows)
    metadata = dict(seed=seed, voxlock_version=version("voxlock"), precision="int8", threads=1,
                    selected={group: [path.name for path in paths] for group, paths in selected.items()})
    csv_dump(out / "cases.csv", rows)
    (out / "summary.json").write_text(json.dumps(
        dict(metadata=metadata, groups=summary, cases=rows), indent=2, allow_nan=False) + "\n")
    lines = [
        "# VoxLock 同性、异性重叠测试", "",
        f"随机种子：`{seed}`。各抽 10 人。目标语音与干扰语音等 RMS（0 dB）。",
        "每位目标使用同一段测试语音比较同性与异性；加噪复用同一对语音。",
        f"`pink_5dB` 是仓库现有的一阶有色噪声（不是严格粉噪），相对两人混音 {SNR_DB:g} dB。",
        "目标 WAV 的前半段用于注册，尾部补静音到 3 秒；后半段用于测试，无样本重叠，但不是独立录音。",
        "✓ 表示该组全部推理完成，输出长度正确且数值有限。性能看 SI-SDR 和改善条数。",
        "档位复用同一批说话人，不能把 80 次回放视为 80 个独立样本。", "",
    ]
    labels = dict(men="男目标", women="女目标", all="合计")
    for relation, label in (("same", "同性"), ("mixed", "异性")):
        lines.extend([
            f"## {label}重叠提取", "",
            "| 通过 | 目标 | 测试方法 | 测试意图 | 输入 → 输出 SI-SDR 中位数（dB） | 逐条改善中位数（dB） | 改善条数 |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ])
        for item in summary:
            if item["relation"] != relation:
                continue
            intent = "分离重叠语音" if item["condition"] == "clean" else "评估有色噪声影响"
            lines.append(
                f"| ✓ | {labels[item['target_group']]} | {item['condition']} | {intent} | "
                f"{item['input_db']:.2f} → {item['output_db']:.2f} | "
                f"{item['improvement_db']:+.2f} | {item['improved']}/{item['count']} |")
        lines.append("")
    lines.append("逐条指标见 `cases.csv`。注册、目标、干扰、混音与提取 WAV 见 `audio/`。")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    from voxlock import VoxLock

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261218)
    args = parser.parse_args()
    selected = sample_speakers(args.root / "resources", args.seed)
    model_dir = args.root / "models/speaker/vox"
    for name in ("enroll.onnx", "chunk_int8.onnx"):
        if not (model_dir / name).is_file():
            raise FileNotFoundError(model_dir / name)
    model = VoxLock(model_dir=model_dir, precision="int8", threads=1)
    args.out.mkdir(parents=True)
    rows = evaluate(model, selected, args.out, args.seed)
    write_report(args.out, selected, rows, args.seed)
    print(f"VoxLock: {len(rows)} completed cases; {args.out / 'report.md'}")


if __name__ == "__main__":
    main()
