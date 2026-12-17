"""Independently validate saved shared-candidate replay evidence."""
import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from input_manifest import digest
from extensions.smart_v2.stream import MODELS, candidate_samples, endpoint_result, read_audio


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def grouped(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["id"], row["noise"]].append(row)
    return groups


def audit(out):
    metadata = json.loads((out / "run.json").read_text())
    if metadata["status"] != "OK":
        raise ValueError("Run did not complete")
    for path, expected in metadata["sha256"].items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Changed run input: {path}")
    manifest = json.loads((out / "manifest.json").read_text())
    scores = grouped(read_csv(out / "scores.csv"))
    vad = grouped(read_csv(out / "vad.csv"))
    candidates = grouped(read_csv(out / "candidates.csv"))
    results = grouped(read_csv(out / "results.csv"))
    keys = {(m["id"], m["noise"]) for m in manifest}
    assert len(keys) == 102 and set(results) == keys and set(vad) == keys
    assert set(scores) <= keys and set(candidates) <= keys
    pairs = 0
    for sample in manifest:
        key = sample["id"], sample["noise"]
        path = ROOT / sample["file"]
        assert digest(path) == sample["sha256"]
        audio = read_audio(path)
        frames = vad[key]
        assert [int(r["frame_end_sample"]) for r in frames] == list(range(512, len(frames) * 512 + 1, 512))
        assert len(frames) == (len(audio) + 511) // 512
        schedule = candidate_samples([float(r["probability"]) for r in frames])
        assert schedule == [int(r["candidate_sample"]) for r in candidates[key]]
        scored = scores[key]
        assert len(scored) % 2 == 0
        count = len(scored) // 2
        assert [r["evaluated"] == "True" for r in candidates[key]] == [i < count for i in range(len(schedule))]
        first = dict.fromkeys(MODELS)
        for index in range(count):
            pair = scored[index * 2:index * 2 + 2]
            assert {r["model"] for r in pair} == set(MODELS)
            timestamp = schedule[index]
            prefix = audio[:timestamp]
            sha = hashlib.sha256(prefix.tobytes()).hexdigest()
            for row in pair:
                assert int(row["candidate_sample"]) == timestamp
                assert int(row["input_samples"]) == len(prefix) and row["input_sha256"] == sha
                score = float(row["score"])
                assert 0 <= score <= 1
                assert (row["before_first_endpoint"] == "True") == (first[row["model"]] is None)
                if first[row["model"]] is None and score > 0.5:
                    first[row["model"]] = timestamp
            if all(value is not None for value in first.values()):
                assert index == count - 1
            pairs += 1
        assert count == len(schedule) or all(value is not None for value in first.values())
        assert len(results[key]) == 2 and {r["model"] for r in results[key]} == set(MODELS)
        for row in results[key]:
            expected = endpoint_result(sample, row["model"], first[row["model"]])
            assert row["outcome"] == expected["outcome"]
            for field in ("trigger_sample", "trigger_ms", "delay_ms"):
                assert (float(row[field]) if row[field] else None) == expected[field]
    assert metadata["result_rows"] == 204 and metadata["scored_rows"] == pairs * 2
    receipt = dict(status="OK", clips=102, results=204, paired_candidates=pairs,
                   checks="asset hashes; WAV hashes; VAD schedule; identical causal prefixes; first triggers; outcomes")
    (out / "audit.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    audit(parser.parse_args().out.resolve())
