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
LONG_NAME = "long.wav"


def sample_speakers(root, seed):
    rng = random.Random(seed)
    return {
        group: rng.sample(sorted(path for path in (root / group).glob("*.wav")
                                 if path.name != LONG_NAME), COUNT)
        for group in GROUPS
    }


def pair_speakers(selected, long_targets=None):
    for group, cross_group in (GROUPS, GROUPS[::-1]):
        if long_targets is not None:
            yield long_targets[group], (*selected[group], *selected[cross_group])
            continue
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


def loud_window(audio, length):
    start = max(range(0, len(audio) - length + 1, VOX_CHUNK),
                key=lambda offset: power(audio[offset:offset + length]))
    return normalize(audio[start:start + length]), start


def prepare_pair_set(target, interferers, long_target=False):
    split = 3 * SR if long_target else min(len(target) // 2, 3 * SR)
    length = min(len(target) - split, *(len(other) for other in interferers))
    length = length // VOX_CHUNK * VOX_CHUNK
    if length <= 0:
        raise ValueError("not enough audio for enrollment and one streaming block")
    reference = np.pad(target[:split], (0, 3 * SR - split))
    if long_target:
        clean_target, offset = loud_window(target[split:], length)
        return reference, split, clean_target, [loud_window(other, length)[0] for other in interferers], split + offset
    return (reference, split, normalize(target[split:split + length]),
            [normalize(other[:length]) for other in interferers], split)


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


def evaluate(model, selected, out, seed, long_targets=None):
    pairs = list(pair_speakers(selected, long_targets))
    audio = {path: read(path) for path in {path for target, others in pairs for path in (target, *others)}}
    rows = []
    for target, interferers in pairs:
        reference, split, clean_target, stems, test_start = prepare_pair_set(
            audio[target], [audio[path] for path in interferers], long_targets is not None)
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
            pair_prefix = f"{relation}_{other.stem}" if long_targets is not None else relation
            write_audio(folder / f"{pair_prefix}_interferer.wav", clean_other)
            for condition, mixture in zip(CONDITIONS, (clean, noisy), strict=True):
                output = replay(model, reference, mixture)
                prefix = f"{pair_prefix}_{condition}"
                write_audio(folder / f"{prefix}_input.wav", mixture)
                write_audio(folder / f"{prefix}_output.wav", output)
                input_score = si_sdr(mixture, clean_target)
                output_score = si_sdr(output, clean_target)
                rows.append(dict(
                    target=f"{target.parent.name}/{target.name}",
                    interferer=f"{other.parent.name}/{other.name}",
                    target_group=target.parent.name, relation=relation, condition=condition,
                    enrollment_s=split / SR, test_s=len(mixture) / SR, test_start_s=test_start / SR,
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


def write_report(out, selected, rows, seed, long_targets=None):
    summary = summarize(rows)
    metadata = dict(seed=seed, voxlock_version=version("voxlock"), precision="int8", threads=1,
                    selected={group: [path.name for path in paths] for group, paths in selected.items()})
    if long_targets is not None:
        metadata["targets"] = {group: path.name for group, path in long_targets.items()}
    csv_dump(out / "cases.csv", rows)
    (out / "summary.json").write_text(json.dumps(
        dict(metadata=metadata, groups=summary, cases=rows), indent=2, allow_nan=False) + "\n")
    lines = [
        "# VoxLock 同性、异性重叠测试", "",
        f"随机种子：`{seed}`。目标语音与干扰语音等 RMS（0 dB）。",
        "每位目标使用同一段测试语音比较同性与异性；加噪复用同一对语音。",
        f"`pink_5dB` 是仓库现有的一阶有色噪声（不是严格粉噪），相对两人混音 {SNR_DB:g} dB。",
        "✓ 表示该组全部推理完成，输出长度正确且数值有限。性能看 SI-SDR 和改善条数。",
    ]
    if long_targets is None:
        lines.extend([
            "各抽 10 人。目标 WAV 的前半段用于注册，尾部补静音到 3 秒；后半段用于测试。",
            "档位复用同一批说话人，不能把 80 次回放视为 80 个独立样本。",
        ])
    else:
        lines.extend([
            "目标固定为男女各一条 `long.wav`；每位目标各配 10 名同性和 10 名异性干扰者。",
            "取长音频开头 3 秒原声注册，不补静音。注册段之后与各干扰录音均选等长的最大能量窗口。",
            "窗口长度受最短干扰录音限制。注册和测试不复用样本，但来自同一录音。",
            "仅有两位目标，80 次回放不是 80 个独立样本。此用例不能单独量化注册时长的影响。",
        ])
    lines.append("")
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
    parser.add_argument("--long-targets", action="store_true", help="use each group's long.wav as its fixed target")
    args = parser.parse_args()
    selected = sample_speakers(args.root / "resources", args.seed)
    long_targets = ({group: args.root / "resources" / group / LONG_NAME for group in GROUPS}
                    if args.long_targets else None)
    for path in (long_targets or {}).values():
        if not path.is_file():
            raise FileNotFoundError(path)
    model_dir = args.root / "models/speaker/vox"
    for name in ("enroll.onnx", "chunk_int8.onnx"):
        if not (model_dir / name).is_file():
            raise FileNotFoundError(model_dir / name)
    model = VoxLock(model_dir=model_dir, precision="int8", threads=1)
    args.out.mkdir(parents=True)
    rows = evaluate(model, selected, args.out, args.seed, long_targets)
    write_report(args.out, selected, rows, args.seed, long_targets)
    print(f"VoxLock: {len(rows)} completed cases; {args.out / 'report.md'}")


if __name__ == "__main__":
    main()
