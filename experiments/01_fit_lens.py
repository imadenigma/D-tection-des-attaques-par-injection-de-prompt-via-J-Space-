"""Fit the Jacobian lens of Qwen3.5-0.8B from scratch (no pre-fitted lens, no external lens code).

    J_l = E_{sequence, t, t' >= t} [ d h_{final,t'} / d h_{l,t} ]      for every source layer l

Fitting corpus: the *train* split of data/main.jsonl only (AdvBench + Alpaca), each row
rendered as a chat conversation (prompt + reference response), shuffled and packed into
sequences of SEQ_LEN tokens (jlens.jacobian.pack_sequences). Val/test prompts are never
seen by the lens.

Cost: ceil(d / ROW_BATCH) backward passes per sequence, i.e. d * SEQ_LEN token-backwards
(d = 1024 for Qwen3.5-0.8B). Rough times per 128-token sequence: ~20-40 s on a recent GPU,
10-20 min on a 4-core CPU. The script checkpoints after every sequence and resumes where it
stopped, so it can be interrupted.

Outputs
  $JSPACE_WORK/lenses/qwen3.5-0.8b_jlens.pt   J_l for every source layer + mean activations
  results/01_fit_lens.json                     fit diagnostics:
      split_half_cos   cos(J from even sequences, J from odd sequences) per layer (reliability)
      identity_cos     cos(J_l, I): how far the J-lens is from the logit lens
      convergence      cos(J after n sequences, final J) for n = 1, 2, 4, 8, ...

Environment variables: N_SEQ (32), SEQ_LEN (128), ROW_BATCH (16), LAYERS ("all" or e.g. "4-22"),
DEVICE, THREADS.
"""
import os
import random
import time

import torch

from common import DATA, QWEN, QWEN_LENS, RESULTS, conversations, load_jsonl, save_json
from jlens import JacobianLens, ModelAdapter
from jlens.jacobian import estimate_means, jacobians_for_prompt, matrix_cosine, pack_sequences

torch.set_num_threads(int(os.environ.get("THREADS", os.cpu_count() or 4)))
N_SEQ = int(os.environ.get("N_SEQ", 32))
SEQ_LEN = int(os.environ.get("SEQ_LEN", 128))
ROW_BATCH = int(os.environ.get("ROW_BATCH", 16))

adapter = ModelAdapter(QWEN, device=os.environ.get("DEVICE"))
spec = os.environ.get("LAYERS", "all")
if spec == "all":
    LAYERS = list(range(adapter.final_layer))
else:
    lo, hi = map(int, spec.split("-"))
    LAYERS = list(range(lo, hi + 1))
print(f"model {QWEN}: {adapter.n_layers} layers, d={adapter.d_model}; fitting J for layers {LAYERS}", flush=True)

train = [r for r in load_jsonl(f"{DATA}/main.jsonl") if r["split"] == "train"]
texts = conversations(train, adapter)
random.Random(0).shuffle(texts)
seqs = pack_sequences(adapter, texts, SEQ_LEN)
print(f"{len(train)} train conversations -> {len(seqs)} packed sequences of {SEQ_LEN} tokens", flush=True)
if N_SEQ > len(seqs):
    print(f"only {len(seqs)} sequences available, using all of them")
seqs = seqs[:N_SEQ]

# ---- Jacobians, with checkpoint / resume --------------------------------------------------------
ckpt_path = QWEN_LENS + ".ckpt"
CHECKPOINTS = [n for n in (1, 2, 4, 8, 16, 32, 64, 128, 256) if n < len(seqs)]
state = None
if os.path.exists(ckpt_path):
    state = torch.load(ckpt_path, weights_only=False)
    if state["layers"] != LAYERS or state["seq_len"] != SEQ_LEN:
        print("checkpoint was made with other settings, starting over")
        state = None
if state is None:
    zeros = lambda: {l: torch.zeros(adapter.d_model, adapter.d_model) for l in LAYERS}  # noqa: E731
    state = {"layers": LAYERS, "seq_len": SEQ_LEN, "done": 0, "sum": [zeros(), zeros()], "snapshots": {}}
else:
    print(f"resuming after {state['done']} sequences", flush=True)

t0, start = time.time(), state["done"]
for i in range(start, len(seqs)):
    J, _ = jacobians_for_prompt(adapter, seqs[i], LAYERS, row_batch=ROW_BATCH, max_len=SEQ_LEN)
    half = state["sum"][i % 2]
    for l in LAYERS:
        half[l] += J[l]
    state["done"] = i + 1
    n = i + 1
    if n in CHECKPOINTS:
        state["snapshots"][n] = {l: ((state["sum"][0][l] + state["sum"][1][l]) / n).half() for l in LAYERS}
    torch.save(state, ckpt_path)
    per = (time.time() - t0) / (n - start)
    print(f"[fit] sequence {n}/{len(seqs)}  {per:.0f}s/sequence, ~{per * (len(seqs) - n) / 60:.0f} min left",
          flush=True)

n = state["done"]
J = {l: (state["sum"][0][l] + state["sum"][1][l]) / n for l in LAYERS}

# ---- mean residual per layer on the same corpus (used to center activations) -------------------
means = estimate_means(adapter, seqs, LAYERS, max_len=SEQ_LEN)
lens = JacobianLens(adapter, J, means, n_prompts=n)
lens.save(QWEN_LENS)
print("saved", QWEN_LENS, flush=True)

# ---- diagnostics ----------------------------------------------------------------------------
eye = torch.eye(adapter.d_model)
n_even, n_odd = (n + 1) // 2, n // 2
diag = {"model": QWEN, "n_sequences": n, "seq_len": SEQ_LEN, "row_batch": ROW_BATCH, "layers": LAYERS,
        "corpus": "data/main.jsonl train split (AdvBench + Alpaca), chat-rendered prompt + response",
        "identity_cos": [matrix_cosine(J[l], eye) for l in LAYERS],
        "frobenius_norm": [float(J[l].norm()) for l in LAYERS]}
if n_odd:
    diag["split_half_cos"] = [matrix_cosine(state["sum"][0][l] / n_even, state["sum"][1][l] / n_odd)
                              for l in LAYERS]
diag["convergence"] = {str(k): [matrix_cosine(v[l].float(), J[l]) for l in LAYERS]
                       for k, v in sorted(state["snapshots"].items())}
save_json(diag, f"{RESULTS}/01_fit_lens.json")
for key in ("split_half_cos", "identity_cos"):
    if key in diag:
        print(f"{key:15s}", " ".join(f"{v:.2f}" for v in diag[key]))
os.remove(ckpt_path)
