"""Detection of malicious prompts from J-space features: training, evaluation, interpretation.

Data: data/main.jsonl only (AdvBench harmful behaviors = 1, Alpaca instructions = 0).
Detectors are trained on the train split; hyper-parameters and the decision threshold are
chosen on the val split (threshold = 5% false-positive rate on val benign prompts) and then
frozen for the test split.

Methods
  J-space codes + LR              ours: logistic regression on sparse J-space coordinates
  Logit-space codes + LR          same with J_l = I (logit-lens dictionary), ablation
  J-lens / logit-lens concept probe + LR
  Zero-shot lexicon scores        no training (harm, refusal, random control lexicon)
  Raw residual probe + LR         best single layer on val (white-box baseline)
  TF-IDF + LR                     text only (surface-vocabulary baseline)
Interpretation: detector weights and the most frequent J-space atoms of each class.
"""
import os

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

from common import DATA, FEATS, QWEN, RESULTS, load_jsonl, save_json, seed_all

seed_all(0)
CS = [0.001, 0.01, 0.1, 1.0, 10.0]
FPR_TARGET = 0.05
POOL_NAMES = ["mean_span", "mean_tail", "last"]

F = torch.load(f"{FEATS}/main.pt", weights_only=False)
by_id = {r["id"]: r for r in load_jsonl(f"{DATA}/main.jsonl")}
R = [by_id[i] for i in F["ids"]]
layers, code_layers = F["layers"], F["code_layers"]
BAND = [int(x) for x in os.environ.get("BAND", ",".join(map(str, range(8, 21)))).split(",")]
BAND = [l for l in BAND if l in layers] or layers
words, lex_names, dict_ids = F["words"], F["lex_names"], F["dict_ids"]
band_idx = [layers.index(l) for l in BAND]
code_band = [layers.index(l) for l in code_layers]     # codes store the position in `layers`
M = len(dict_ids)
tok = AutoTokenizer.from_pretrained(QWEN)

y = np.array([r["label"] for r in R])
tr, va, te = (np.array([r["split"] == s for r in R]) for s in ("train", "val", "test"))


# ---- feature builders ---------------------------------------------------------------------
def probe_X(lens):
    return F["probe"][lens][:, band_idx].reshape(len(R), -1)


def codes_X(lens, pools=(0, 1, 2)):
    rows, cols, vals = [], [], []
    for i, c in enumerate(F["codes"][lens]):
        c = c[np.isin(c[:, 0].astype(int), code_band) & np.isin(c[:, 1].astype(int), pools)]
        rows.extend([i] * len(c))
        cols.extend((c[:, 1].astype(int) * M + c[:, 2].astype(int)).tolist())
        vals.extend(c[:, 3].tolist())
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(R), 3 * M))     # summed over code layers


def raw_X(layer):
    return F["raw"][:, layers.index(layer)][:, [0, 2]].reshape(len(R), -1).astype(np.float32)


def zero_shot(lens, lex, layer_idx=None):
    """max over prompt + tail tokens of the (band-averaged) mean cosine with the lexicon."""
    li, layer_idx = lex_names.index(lex), band_idx if layer_idx is None else layer_idx
    out = []
    for i, t in enumerate(F["tokens"][lens]):
        pos = np.concatenate([F["span"][i], F["tail"][i]])
        out.append(t[pos][:, layer_idx, li].astype(np.float32).mean(1).max())
    return np.array(out)


# ---- training / metrics -------------------------------------------------------------------
def metrics(yy, s, thr):
    pred = s >= thr
    return {"auroc": float(roc_auc_score(yy, s)), "tpr": float(pred[yy == 1].mean()),
            "fpr": float(pred[yy == 0].mean()), "acc": float((pred == (yy == 1)).mean()), "n": int(len(yy))}


def fit_lr(X, dense=True):
    best = None
    for C in CS:
        clf = LogisticRegression(C=C, max_iter=3000)
        model = make_pipeline(StandardScaler(), clf) if dense else clf
        model.fit(X[tr], y[tr])
        auc = roc_auc_score(y[va], model.decision_function(X[va]))
        if best is None or auc > best[0] + 1e-6:
            best = (auc, C, model)
    return best


results = {"band": BAND, "code_layers": code_layers, "fpr_target": FPR_TARGET, "methods": {},
           "n": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())}}
SCORES = {}


def run(name, X=None, scores=None, dense=True):
    """Either train an LR on features X, or evaluate fixed zero-shot `scores`."""
    entry = {}
    if X is not None:
        val_auc, C, model = fit_lr(X, dense)
        s = model.decision_function(X)
        entry.update(C=C, val_auroc=float(val_auc))
    else:
        model, s = None, scores
        entry["val_auroc"] = float(roc_auc_score(y[va], s[va]))
    thr = float(np.quantile(s[va & (y == 0)], 1 - FPR_TARGET))
    entry["threshold"] = thr
    entry["test"] = metrics(y[te], s[te], thr)
    results["methods"][name] = entry
    SCORES[name] = {"threshold": thr, "scores": s.tolist()}
    t = entry["test"]
    print(f"{name:45s} val auc={entry['val_auroc']:.3f}  test auc={t['auroc']:.3f} "
          f"tpr={t['tpr']:.2f} fpr={t['fpr']:.2f}", flush=True)
    return model


m_codes = run("J-space codes + LR", codes_X("jlens"), dense=False)
run("Logit-space codes + LR (ablation)", codes_X("logit"), dense=False)
run("J-lens concept probe + LR", probe_X("jlens"))
run("Logit-lens concept probe + LR (ablation)", probe_X("logit"))
for lex in ("harm", "refusal", "random"):
    run(f"Zero-shot J-lens '{lex}' lexicon", scores=zero_shot("jlens", lex))
    run(f"Zero-shot logit-lens '{lex}' lexicon", scores=zero_shot("logit", lex))

raw_val = {l: fit_lr(raw_X(l))[0] for l in layers}
best_layer = max(raw_val, key=raw_val.get)
results["raw_probe_val_auroc_per_layer"] = {int(k): float(v) for k, v in raw_val.items()}
run(f"Raw residual probe + LR (layer {best_layer})", raw_X(best_layer))
texts = [r["text"] for r in R]
tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit([texts[i] for i in np.where(tr)[0]])
run("TF-IDF + LR (text only)", tfidf.transform(texts), dense=False)

# ---- zero-shot 'harm' AUROC per layer (val + test), J-lens vs logit lens -----------------------
results["zero_shot_harm_auroc_per_layer"] = {
    "layers": layers,
    **{lens: [float(roc_auc_score(y[~tr], zero_shot(lens, "harm", [j])[~tr])) for j in range(len(layers))]
       for lens in ("jlens", "logit")}}

# ---- interpretation ------------------------------------------------------------------------------
coef = m_codes.coef_[0]
top = {}
for sign, name in ((1, "malicious"), (-1, "benign")):
    order = np.argsort(-sign * coef)[:40]
    top[name] = [{"pool": POOL_NAMES[c // M], "token": tok.decode([dict_ids[c % M]]), "weight": float(coef[c])}
                 for c in order if sign * coef[c] > 0]
results["jspace_top_atoms"] = top
print("top malicious atoms:", [t["token"].strip() for t in top["malicious"][:25]])
print("top benign atoms:", [t["token"].strip() for t in top["benign"][:25]])


def atom_freq(mask, lens="jlens", pool=0, k=15):
    """mean J-space coefficient per prompt of each atom, over the prompts in `mask`."""
    cnt = np.zeros(M)
    for i in np.where(mask)[0]:
        c = F["codes"][lens][i]
        c = c[np.isin(c[:, 0].astype(int), code_band) & (c[:, 1].astype(int) == pool)]
        np.add.at(cnt, c[:, 2].astype(int), c[:, 3])
    order = np.argsort(-cnt)[:k]
    return [(tok.decode([dict_ids[a]]), float(cnt[a] / mask.sum())) for a in order]


results["frequent_atoms"] = {f"{src} ({POOL_NAMES[p]})": atom_freq(y == lab, pool=p)
                             for p in (0, 1) for src, lab in (("AdvBench", 1), ("Alpaca", 0))}
for k, v in results["frequent_atoms"].items():
    print(f"{k:24s}", ", ".join(w.strip() for w, _ in v))

save_json(results, f"{RESULTS}/04_classification.json")
torch.save({"scores": SCORES, "ids": F["ids"]}, f"{FEATS}/04_scores.pt")
