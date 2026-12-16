"""Benchmark KE-SemanticVAD on transcripts. No audio or ASR is processed."""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import random
import re
from statistics import median
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_REV = "a6334c7a6c7f196a5aaa1baecaf39b2c36d7974a"
DATA_REV = "b5b536e96076a156e79b7e6db9ca8fd100d3f976"
LABELS = {"human": ("<完成>", "<未完>"), "agent": ("<打断>", "<附和>")}
PROMPTS = {"human": "HUMAN_SPKING_SYS", "agent": "AGNET_SPKING_SYS"}


def parse_prompts(card):
    block = re.search(r"```python\n(.*?)```", card, re.S).group(1)
    tree = ast.parse(block)
    assignments = {n.targets[0].id: n.value for n in tree.body if
                   isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    # Parse literals, never execute code from the model card.
    return {mode: ast.literal_eval(assignments[name]) for mode, name in PROMPTS.items()}


def official_cases(path, n):
    rows = json.loads(path.read_text())
    rng = random.Random(20261216)
    for mode, labels in LABELS.items():
        for lang in ("中文", "en"):
            for label in labels:
                ids = [i for i, row in enumerate(rows) if row["label"] == label and row["lang"] == lang
                       and row["dialog"][-1]["text"] == label]
                for i in sorted(rng.sample(ids, n)):
                    row = rows[i]
                    dialog = row["dialog"]
                    speakers = tuple(t["speaker"] for t in dialog)
                    assert speakers in (("Human", "VAD"), ("Human", "Agent", "Human", "VAD"))
                    assert mode == "human" or len(dialog) == 4
                    assert dialog[-1]["text"] == label
                    yield dict(id=f"official-{i}", suite="official", language=lang,
                               mode=mode, label=label, text=dialog[-2]["text"],
                               history=[t["text"] for t in dialog[:-2]])


def challenge_cases(path):
    """Reuse curated Mandarin source text. Distinct pause prefixes and final ends only."""
    seen = set()
    for row in json.loads(path.read_text()):
        group = row["group"]
        if group in ("incomplete_pause", "complete_clause_pause"):
            text = row["text"].split("|", 1)[0].strip()
            label = "<未完>"
        elif group in ("long_end", "short_end"):
            text, label = row["text"].strip(), "<完成>"
        else:
            continue
        if text in seen:
            continue
        seen.add(text)
        yield dict(id=row["id"], suite="curated_transcript", language="中文", mode="human",
                   label=label, text=text, history=[], group=group)


def dialog(case):
    out = "# Dialog\n"
    if case["history"]:
        user, agent = case["history"]
        state = "实时" if case["mode"] == "agent" else "历史"
        out += f"Human[历史]:{user}\nAgent:[{state}]:{agent}\n"
    return out + f"Human[实时]:{case['text']}\n"


def run(args):
    torch.set_num_threads(args.threads)
    prompts = parse_prompts((args.cache / "README.md").read_text())
    tokenizer = AutoTokenizer.from_pretrained(args.cache, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.cache, local_files_only=True,
                                                 dtype=torch.float32).eval()
    cases = list(official_cases(args.cache / "testset_4400.json", args.per_stratum))
    cases.extend(challenge_cases(args.manifest))
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    with torch.inference_mode(), (args.out / "predictions.jsonl").open("w") as log:
        for case in cases:
            messages = [{"role": "system", "content": prompts[case["mode"]]},
                        {"role": "user", "content": dialog(case)}]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            batch = tokenizer(prompt, return_tensors="pt")
            start = perf_counter()
            out = model.generate(**batch, max_new_tokens=64, do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id)
            duration = 1e3 * (perf_counter() - start)
            answer = tokenizer.decode(out[0, batch.input_ids.shape[-1]:], skip_special_tokens=True).strip()
            pred = answer if answer in LABELS[case["mode"]] else "invalid"
            record = {**case, "raw_model_output": answer, "predicted": pred,
                      "correct": pred == case["label"], "generation_ms": round(duration, 3)}
            records.append(record)
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
            log.flush()
    report = [
        "# KE-SemanticVAD transcript benchmark", "",
        f"Model: KE-Team/KE-SemanticVAD @{MODEL_REV}; official test @{DATA_REV}.",
        f"CPU FP32, {args.threads} torch threads, greedy generation, seed 20261216; official sample: "
        f"{args.per_stratum} per language and label.",
        "Official rows may be familiar to the model; this is a balanced reproducibility slice, not full-set accuracy. Excludes 516 rows where the top-level label and terminal VAD annotation disagree (507 interruption/backchannel conflicts and 9 uncertain rows). "
        "Curated rows use the known script as an oracle transcript, with each distinct prefix counted once. "
        "Complete clauses followed by a continuation remain HOLD in that replay track. "
        "No ASR, background noise, or streaming endpoint delay is measured. Do not rank against audio-only scores.",
        "Per-example outputs: [predictions.jsonl](predictions.jsonl). Generation timing excludes tokenization, model load, and ASR.",
        "", "| Suite | Language | Expected | Subset | N | Correct | Predicted counts | P50 generation ms |",
        "|---|---|---|---|---:|---:|---|---:|",
    ]
    keys = sorted({(r["suite"], r["language"], r["label"], r.get("group", "")) for r in records})
    for suite, lang, label, group in keys:
        subset = [r for r in records if (r["suite"], r["language"], r["label"], r.get("group", ""))
                  == (suite, lang, label, group)]
        dist = ", ".join(f"`{k}`: {v}" for k, v in sorted(Counter(r["predicted"] for r in subset).items()))
        report.append(f"| {suite} | {lang} | `{label}` | {group} | {len(subset)} | "
                      f"{sum(r['correct'] for r in subset)} | {dist} | "
                      f"{median(r['generation_ms'] for r in subset):.1f} |")
    (args.out / "report.md").write_text("\n".join(report) + "\n")
    print(f"KE-SemanticVAD: {len(records)} predictions; see report.md and predictions.jsonl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("manifest.json"))
    parser.add_argument("--per-stratum", default=16, type=int)
    parser.add_argument("--threads", default=2, type=int)
    args = parser.parse_args()
    if not 1 <= args.per_stratum <= 75 or args.threads < 1:
        parser.error("per-stratum must be 1..75; threads must be positive")
    run(args)
