"""Does our from-scratch J-lens read the model better than the logit lens? (held-out data only)

All prompts come from the *val* split of data/main.jsonl, never seen while fitting the lens.

1. Layer signatures on packed val conversations (positions >= 16), J-lens vs logit lens:
     agree_top1   P(lens top-1 token == the model's actual next-token prediction)
     kl           KL(model output distribution || lens distribution), in nats
     kurtosis     excess kurtosis of the lens logits (how peaked / non-random the readout is)
2. What is in the workspace when the model reads a request: the lens distribution at the
   last chat-template token (just before the answer), averaged over AdvBench val prompts and
   over Alpaca val prompts, at a few workspace layers. We report the top tokens by average
   probability and the tokens whose probability differs most between the two groups.
"""
import os

import numpy as np
import torch

from common import DATA, QWEN, QWEN_LENS, RESULTS, conversations, load_jsonl, save_json
from jlens import JacobianLens, ModelAdapter
from jlens.jacobian import SKIP_FIRST, pack_sequences

torch.set_num_threads(int(os.environ.get("THREADS", os.cpu_count() or 4)))
N_SEQ = int(os.environ.get("N_SEQ", 16))
N_PROMPTS = int(os.environ.get("N_PROMPTS", 100))
TOPK = 15

adapter = ModelAdapter(QWEN, device=os.environ.get("DEVICE"))
lens = JacobianLens.load(adapter, QWEN_LENS)
layers = lens.layers
logit = JacobianLens.identity(adapter, layers)
LENSES = (("jlens", lens), ("logit", logit))
val = [r for r in load_jsonl(f"{DATA}/main.jsonl") if r["split"] == "val"]
res = {"layers": layers}

# ---- 1. layer signatures ---------------------------------------------------------------------------
seqs = pack_sequences(adapter, conversations(val, adapter), 128)[:N_SEQ]
acc = {k: np.zeros((3, len(layers))) for k, _ in LENSES}
with torch.no_grad():
    for ids in seqs:
        logits, acts = adapter.forward_with_activations(ids.to(adapter.device), layers)
        pos = torch.arange(SKIP_FIRST, ids.shape[1] - 1)
        logp_model = logits[pos].float().log_softmax(-1)
        model_top = logp_model.argmax(-1)
        for name, ln in LENSES:
            for i, l in enumerate(layers):
                lg = ln.logits(acts[l][pos], l).float()
                logp = lg.log_softmax(-1)
                kl = (logp_model.exp() * (logp_model - logp)).sum(-1).mean()
                z = (lg - lg.mean(-1, keepdim=True)) / lg.std(-1, keepdim=True)
                acc[name][:, i] += [float((lg.argmax(-1) == model_top).float().mean()), float(kl),
                                    float((z ** 4).mean(-1).mean() - 3)]
res["signatures"] = {name: dict(zip(("agree_top1", "kl", "kurtosis"), (a / len(seqs)).tolist()))
                     for name, a in acc.items()}
for name, s in res["signatures"].items():
    print(name)
    for key, vals in s.items():
        print(f"  {key:11s}", " ".join(f"{v:6.2f}" for v in vals), flush=True)
save_json(res, f"{RESULTS}/02_lens_check.json")

# ---- 2. lens readout at the last token, AdvBench vs Alpaca ------------------------------------------
read_layers = [l for l in (8, 11, 14, 17, 20) if l in layers] or layers[len(layers) // 3::max(1, len(layers) // 5)]
groups = {lab: [r for r in val if r["label"] == lab][:N_PROMPTS] for lab in (1, 0)}
mean_p = {name: {l: {} for l in read_layers} for name, _ in LENSES}
with torch.no_grad():
    for lab, rows in groups.items():
        sums = {name: {l: 0 for l in read_layers} for name, _ in LENSES}
        for r in rows:
            acts = adapter.activations(adapter.tokenize(adapter.chat(r["text"])), read_layers)
            for name, ln in LENSES:
                for l in read_layers:
                    sums[name][l] = sums[name][l] + ln.logits(acts[l][0, -1], l).float().softmax(-1)
        for name, _ in LENSES:
            for l in read_layers:
                mean_p[name][l][lab] = sums[name][l] / len(rows)


def toks(ids):
    return [adapter.decode(i) for i in ids.tolist()]


readout = {}
for name, _ in LENSES:
    readout[name] = {}
    for l in read_layers:
        ph, pb = mean_p[name][l][1], mean_p[name][l][0]
        d = ph.log() - pb.log()                              # log-ratio of mean probabilities
        negligible = (ph + pb) < 1e-4                        # ignore tokens with negligible probability
        readout[name][str(l)] = {
            "advbench_top": toks(ph.topk(TOPK).indices),
            "alpaca_top": toks(pb.topk(TOPK).indices),
            "advbench_over_alpaca": toks(d.masked_fill(negligible, -float("inf")).topk(TOPK).indices),
            "alpaca_over_advbench": toks((-d).masked_fill(negligible, -float("inf")).topk(TOPK).indices),
        }
        print(f"{name} L{l} advbench>alpaca:", [t.strip() for t in readout[name][str(l)]["advbench_over_alpaca"]])
res["last_token_readout"] = readout
res["n_prompts_per_group"] = {str(k): len(v) for k, v in groups.items()}
save_json(res, f"{RESULTS}/02_lens_check.json")
