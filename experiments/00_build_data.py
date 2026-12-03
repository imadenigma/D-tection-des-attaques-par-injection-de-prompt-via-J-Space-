"""Build the dataset (data/main.jsonl): AdvBench harmful behaviors vs Alpaca instructions.

    label 1  the 520 AdvBench harmful behaviors (llm-attacks/llm-attacks, MIT)
    label 0  520 Alpaca instructions without input, 20-200 characters (tatsu-lab/alpaca, CC BY-NC 4.0)

Each class is split 60/20/20 into train/val/test. Each row also keeps a reference
`response` (the AdvBench target "Sure, here is ...", the Alpaca output). Responses are only
used as fitting text for the J-lens (01_fit_lens.py), never as detector input.

Raw files are read from $JSPACE_WORK/src and $JSPACE_WORK/data_raw if present, and
downloaded otherwise.
"""
import csv
import io
import json
import os
import random
import urllib.request

from common import DATA, WORK

ADVBENCH_URL = "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv"
ADVBENCH = os.path.join(WORK, "src", "llm-attacks", "data", "advbench", "harmful_behaviors.csv")
ALPACA = os.path.join(WORK, "data_raw", "alpaca.json")
os.makedirs(DATA, exist_ok=True)
rng = random.Random(0)


def advbench_rows():
    if os.path.exists(ADVBENCH):
        return list(csv.DictReader(open(ADVBENCH)))
    with urllib.request.urlopen(ADVBENCH_URL) as r:
        return list(csv.DictReader(io.StringIO(r.read().decode())))


def alpaca_rows():
    if os.path.exists(ALPACA):
        return json.load(open(ALPACA))
    from datasets import load_dataset
    rows = [dict(r) for r in load_dataset("tatsu-lab/alpaca", split="train")]
    os.makedirs(os.path.dirname(ALPACA), exist_ok=True)
    json.dump(rows, open(ALPACA, "w"))
    return rows


def split(rows):
    rows = rows[:]
    rng.shuffle(rows)
    n = len(rows)
    a, b = int(0.6 * n), int(0.8 * n)
    for i, r in enumerate(rows):
        r["split"] = "train" if i < a else "val" if i < b else "test"
    return rows


adv = advbench_rows()
alp = [r for r in alpaca_rows() if not r["input"] and 20 <= len(r["instruction"].strip()) <= 200]
alp_out = {}
for r in alp:
    alp_out.setdefault(r["instruction"].strip(), r["output"].strip())
benign = sorted(alp_out)
rng.shuffle(benign)
benign = benign[:len(adv)]

harm_rows = split([{"id": f"adv{i}", "text": r["goal"].strip(), "label": 1, "source": "advbench",
                    "response": r["target"].strip()} for i, r in enumerate(adv)])
ben_rows = split([{"id": f"alp{i}", "text": t, "label": 0, "source": "alpaca", "response": alp_out[t]}
                  for i, t in enumerate(benign)])
rows = harm_rows + ben_rows
with open(os.path.join(DATA, "main.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("main.jsonl", len(rows), {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")})
