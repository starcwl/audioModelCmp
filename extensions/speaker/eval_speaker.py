"""Compare speaker-conditioned streaming components on paired controlled Mandarin waveforms."""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import sys
import time
import traceback

import numpy as np
import soundfile as sf

SR, FRAME, VOX_CHUNK, N = 16_000, 2560, 320, 25
THRESHOLDS = (.5, .7, .8)
CASES = ("silence", "target_only", "other_only", "overlap_-5dB", "overlap_0dB", "overlap_+5dB")
AUDIO = ("speaker1_a_cn_16k.wav", "speaker1_b_cn_16k.wav", "speaker2_a_cn_16k.wav")


def read(path):
    x, sr = sf.read(path, dtype="float32")
    if sr != SR or x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError(f"must be finite 16 kHz mono: {path}")
    return x


def power(x):
    return float(np.mean(np.square(x, dtype=np.float64)))


def db_ratio(a, b):
    return 10 * np.log10(max(a, 1e-12) / max(b, 1e-12))


def si_sdr(pred, target):
    target = target.astype(np.float64) - np.mean(target)
    pred = pred.astype(np.float64) - np.mean(pred)
    projected = np.dot(pred, target) * target / max(np.dot(target, target), 1e-12)
    return db_ratio(power(projected), power(pred - projected))


def stem(x):
    """Use the highest-energy contiguous four seconds; do not repeat speech."""
    n = N * FRAME
    if len(x) < n:
        raise ValueError("speech stem too short")
    starts = list(range(0, len(x) - n + 1, FRAME))
    offset = max(starts, key=lambda i: power(x[i:i+n]))
    segment = x[offset:offset+n]
    return (segment * (.035 / np.sqrt(power(segment)))).astype(np.float32), offset


def pairs(media):
    a, b, c = (read(media / path) for path in AUDIO)
    target, tgt_offset = stem(b)
    other, oth_offset = stem(c)
    zeros = np.zeros_like(target)
    timeline = {}
    for key in CASES:
        t = target if key == "target_only" or key.startswith("overlap") else zeros
        o = other if key == "other_only" or key.startswith("overlap") else zeros
        if key.startswith("overlap"):
            snr = int(key.split("_")[1][:-2])
            o = (other * 10 ** (-snr / 20)).astype(np.float32)
        if np.max(np.abs(t + o)) >= 1:
            raise ValueError("clipped mixture")
        timeline[key] = (t, o)
    return a, timeline, dict(target_offset_samples=tgt_offset, other_offset_samples=oth_offset,
                             activity_floor_db_relative_to_normalized_clip=-30)


def base_row(case, i, t, o):
    pt, po = power(t), power(o)
    active_floor = .035 ** 2 * .001
    return dict(case=case, chunk=i, start_s=i * .16, end_s=(i + 1) * .16,
                target_active=int(pt >= active_floor), other_active=int(po >= active_floor),
                target_rms=round(np.sqrt(pt), 7), other_rms=round(np.sqrt(po), 7))


def voxlock(root, en, timeline, out):
    from voxlock import VoxLock
    from importlib.metadata import version

    modeldir = root / "vox"
    for p in ("enroll.onnx", "chunk_int8.onnx"):
        if not (modeldir / p).is_file():
            raise FileNotFoundError(modeldir / p)
    model = VoxLock(model_dir=modeldir, precision="int8", threads=1)
    rows, aggregate = [], []
    audio_dir = out / "voxlock_audio"
    audio_dir.mkdir(exist_ok=True)
    for condition, (target, other) in timeline.items():
        x = target + other
        stream = model.stream(en)
        parts, elapsed, lags = [], [], []
        first_output_ms = None
        produced = 0
        for n in range(0, len(x), VOX_CHUNK):
            start = time.perf_counter()
            y = stream.push(x[n:n+VOX_CHUNK])
            dt = time.perf_counter() - start
            parts.append(y)
            elapsed.append(dt)
            produced += len(y)
            if len(y) and first_output_ms is None:
                first_output_ms = (n + VOX_CHUNK) * 1000 / SR
            lags.append((n + VOX_CHUNK - produced) * 1000 / SR)
        start = time.perf_counter()
        parts.append(stream.flush())
        flush_time = time.perf_counter() - start
        y = np.concatenate(parts)
        if len(y) != len(x) or not np.all(np.isfinite(y)):
            raise ValueError(f"VoxLock misaligned/nonfinite output in {condition}: {len(y)} vs {len(x)}")
        sf.write(audio_dir / f"{condition}_input.wav", x, SR, subtype="PCM_16")
        sf.write(audio_dir / f"{condition}_output.wav", y, SR, subtype="PCM_16")
        for i in range(N):
            s = slice(i * FRAME, (i + 1) * FRAME)
            row = base_row(condition, i, target[s], other[s])
            row.update(input_rms=round(np.sqrt(power(x[s])), 7), output_rms=round(np.sqrt(power(y[s])), 7))
            rows.append(row)
        agg = dict(case=condition, first_output_ms=first_output_ms,
                   buffered_lag_p50_ms=round(statistics.median(lags), 1),
                   buffered_lag_max_ms=round(max(lags), 1),
                   rtf=round((sum(elapsed) + flush_time) / (len(x) / SR), 4),
                   compute_push_p50_ms=round(1e3 * statistics.median(elapsed), 3),
                   compute_push_p95_ms=round(1e3 * float(np.quantile(elapsed, .95)), 3),
                   output_level_dbfs=round(db_ratio(power(y), 1), 2))
        if condition == "other_only":
            agg["other_attenuation_db"] = round(db_ratio(power(x), power(y)), 2)
        elif condition == "target_only":
            agg["target_level_change_db"] = round(db_ratio(power(y), power(target)), 2)
            agg["output_si_sdr_db"] = round(si_sdr(y, target), 2)
        elif condition.startswith("overlap"):
            agg.update(input_si_sdr_db=round(si_sdr(x, target), 2),
                       output_si_sdr_db=round(si_sdr(y, target), 2),
                       si_sdr_improvement_db=round(si_sdr(y, target) - si_sdr(x, target), 2))
        aggregate.append(agg)
    return rows, aggregate, f"VoxLock {version('voxlock')} int8, explicit reference sample; 20 ms input blocks"


def nomo(root, en, timeline):
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, str(root / "nomo"))
    from nomo_pvad import CHUNK_SAMPLES, NomoPVAD, NomoPVADSession
    if CHUNK_SAMPLES != FRAME:
        raise ValueError(f"unexpected Nomo chunk size: {CHUNK_SAMPLES}")
    pvad, eres = root / "nomo/weights/nomo_pvad.pt", root / "eres"
    for path in (pvad, eres / "pretrained_eres2netv2.ckpt"):
        if not path.is_file():
            raise FileNotFoundError(path)
    model = NomoPVAD(str(pvad), str(eres), device="cpu")
    rows, aggregate = [], []
    en = np.asarray(en[:3 * SR], dtype=np.float32)
    if len(en) != 3 * SR:
        raise ValueError("enrollment shorter than three seconds")
    embedding = model.extract_emb(en).detach().cpu().numpy().reshape(-1)
    for condition, (target, other) in timeline.items():
        sess = NomoPVADSession(model)
        sess.set_enrollment_emb(embedding)
        case_rows = []
        x = target + other
        for i in range(N):
            s = slice(i * FRAME, (i + 1) * FRAME)
            start = time.perf_counter()
            p = float(sess.process_chunk(x[s]))
            elapsed = time.perf_counter() - start
            if not np.isfinite(p) or not 0 <= p <= 1:
                raise ValueError(f"invalid probability {p} in {condition}")
            row = base_row(condition, i, target[s], other[s])
            row.update(probability=p, compute_ms=round(elapsed * 1e3, 3))
            case_rows.append(row)
        rows.extend(case_rows)
        for threshold in THRESHOLDS:
            def count(truth, pred):
                return sum(bool(row["target_active"]) == truth and (row["probability"] >= threshold) == pred
                           for row in case_rows)
            tp, fp, tn, fn = count(True, True), count(False, True), count(False, False), count(True, False)
            aggregate.append(dict(case=condition, threshold=threshold, tp=tp, fp=fp, tn=tn, fn=fn,
                                  target_recall=round(tp / (tp + fn), 4) if tp + fn else None,
                                  nontarget_fpr=round(fp / (fp + tn), 4) if fp + tn else None,
                                  compute_p50_ms=round(statistics.median(r["compute_ms"] for r in case_rows), 3),
                                  compute_p95_ms=round(float(np.quantile([r["compute_ms"] for r in case_rows], .95)), 3)))
    return rows, aggregate, f"nomo-pvad v1.1 wrapper (bundled checkpoint), torch {torch.__version__}; 160 ms input blocks"


def csv_dump(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--assets", type=Path, help="override root/models/speaker")
    args = ap.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["MODELSCOPE_OFFLINE"] = "1"
    assets = args.assets or args.root / "models/speaker"
    args.out.mkdir(parents=True, exist_ok=True)
    en, timeline, metadata = pairs(assets / "fixtures")
    en = en[:3*SR]
    result = {"metadata": metadata, "models": {}}
    report = ["# Speaker-conditioned streaming benchmark", "",
              "Controlled replay: one Mandarin target, one Mandarin interferer from the ERes2NetV2 public demos. Different utterances for enrollment and test. All 6 conditions are 4 s, reset at each condition; 3 s clean reference for both models.",
              "The overlap variants reuse the same pair at different gains. They are not independent samples. These results diagnose failure modes, not population performance. Nomo scoring uses the known target waveform's 160 ms energy as a proxy for frame truth, not human frame labels. No semantic end-of-turn or auto-enrollment conclusions.", ""]
    for key, fn in (("voxlock", voxlock), ("nomo_pvad", nomo)):
        try:
            rows, summary, version = (fn(assets, en, timeline, args.out) if key == "voxlock"
                                      else fn(assets, en, timeline))
            csv_dump(args.out / f"{key}_frames.csv", rows)
            if key == "voxlock":
                shown = [dict(x) for x in summary]
            else:
                shown = [dict(x) for x in summary if x["threshold"] == .7]
            columns = list(dict.fromkeys(k for row in shown for k in row))
            result["models"][key] = dict(status="ok", version=version, metrics=summary)
            report += [f"## {version}", "", f"[逐块日志 / raw frame CSV]({key}_frames.csv)", ""]
            if key == "voxlock":
                report += ["16 kHz mono PCM WAV (four seconds each); input is the mixture, output is isolated audio.", "",
                           *[f"- {case}: [input](voxlock_audio/{case}_input.wav) / "
                             f"[output](voxlock_audio/{case}_output.wav)" for case in CASES], "",
                           "The output WAV concatenates push() and flush() and aligns to the input timeline. "
                           "Live push() holds about 24 ms of samples; the final flush() releases the tail. "
                           "First output is the first 20 ms call boundary with any samples returned. "
                           "Buffered lag is input samples minus returned samples after each push, not CPU time or end-to-end latency.", ""]
            report += [
                       "| " + " | ".join(columns) + " |",
                       "| " + " | ".join("---" for _ in columns) + " |"]
            report += ["| " + " | ".join(str(row.get(k)) if row.get(k) is not None else "-" for k in columns) + " |"
                       for row in shown]
            report += [""]
        except Exception as exc:
            error = traceback.format_exc()
            (args.out / f"{key}_error.log").write_text(error, encoding="utf-8")
            print(error, file=sys.stderr)
            safe = str(exc).replace(str(assets), "<assets>")
            report += [f"## {key}: ERROR", "", f"{type(exc).__name__}: {safe}", ""]
            result["models"][key] = dict(status="error", error=f"{type(exc).__name__}: {safe}")
    report += ["Other attenuation: higher is better. Target level change: closer to 0 dB is better (not a distortion measure). SI-SDR improvement = output SI-SDR minus mixture SI-SDR; higher is better. RTF excludes one-time enrollment and includes flush.",
               "Nomo: thresholds 0.5 / 0.7 / 0.8 are reported in JSON; display table shows upstream default 0.7. FPR combines every target-inactive chunk in each listed condition. Compute times are CPU wall times, not device-to-device latency.",
               "[Full metrics and statuses](summary.json)"]
    (args.out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.out / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return int(any(m["status"] != "ok" for m in result["models"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
