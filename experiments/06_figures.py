"""Figures for the paper (written to paper/figures/*.pdf). Skips any figure whose inputs are missing."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import FIGS, RESULTS  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a8986"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "legend.frameon": False, "lines.linewidth": 2, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans",
})
LENSES = (("jlens", BLUE, "J-lens"), ("logit", ORANGE, "Logit lens"))


def load(name):
    p = os.path.join(RESULTS, name)
    return json.load(open(p)) if os.path.exists(p) else None


def save(fig, name):
    fig.savefig(os.path.join(FIGS, name))
    plt.close(fig)
    print("wrote", name)


# ---- Fig. 1: fitting the lens from scratch -------------------------------------------------------
fit = load("01_fit_lens.json")
if fit:
    L = fit["layers"]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
    ax = axes[0]
    if "split_half_cos" in fit:
        ax.plot(L, fit["split_half_cos"], color=BLUE, label="J (even seq.) vs J (odd seq.)")
    ax.plot(L, fit["identity_cos"], color=ORANGE, label="J vs identity (logit lens)")
    ax.set(xlabel="source layer", ylabel="cosine", ylim=(0, 1.02), title="Reliability of the fitted J")
    ax.legend(fontsize=7)
    ax = axes[1]
    conv = fit["convergence"]
    ns = sorted(map(int, conv))
    if ns:
        for l, c in zip([L[len(L) // 4], L[len(L) // 2], L[3 * len(L) // 4]], (BLUE, AQUA, YELLOW)):
            j = L.index(l)
            ax.plot(ns, [conv[str(n)][j] for n in ns], color=c, marker="o", ms=3, label=f"layer {l}")
        ax.set(xscale="log", xlabel="fitting sequences", ylabel="cos(J_n, J_final)", title="Convergence")
        ax.legend(fontsize=7)
    save(fig, "fig_lens_fit.pdf")

# ---- Fig. 2: lens quality per layer (held-out prompts) -------------------------------------------
chk = load("02_lens_check.json")
if chk and "signatures" in chk:
    L = chk["layers"]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
    for ax, key, ylab in ((axes[0], "agree_top1", "P(lens top-1 = model top-1)"),
                          (axes[1], "kurtosis", "excess kurtosis of lens logits")):
        for lens, c, lab in LENSES:
            ax.plot(L, chk["signatures"][lens][key], color=c, label=lab)
        ax.set(xlabel="layer", ylabel=ylab)
        ax.legend(fontsize=7)
    fig.suptitle("Qwen3.5-0.8B, held-out AdvBench + Alpaca conversations", fontsize=9)
    save(fig, "fig_lens_quality.pdf")

# ---- Fig. 3-5: detection -------------------------------------------------------------------------
cls = load("04_classification.json")
if cls:
    cur = cls["zero_shot_harm_auroc_per_layer"]
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    for lens, c, lab in LENSES:
        ax.plot(cur["layers"], cur[lens], color=c, label=lab)
    ax.axhline(0.5, color=GRAY, lw=1, ls=":")
    ax.set(xlabel="layer", ylabel="AUROC", title="Zero-shot 'harm' concepts")
    ax.legend()
    save(fig, "fig_zero_shot_layers.pdf")

    meths = list(cls["methods"].items())
    meths = [(m, e) for m, e in meths if "'random'" not in m]
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(meths) + 0.8))
    names = [m for m, _ in meths][::-1]
    vals = [e["test"]["auroc"] for _, e in meths][::-1]
    colors = [BLUE if ("J-space" in m or "J-lens" in m) else ORANGE if "ogit" in m else GRAY for m in names]
    ax.barh(names, vals, color=colors)
    for i, v in enumerate(vals):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=7, color=INK2)
    ax.set(xlim=(0.4, 1.04), xlabel="test AUROC", title="AdvBench vs Alpaca, held-out test split")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_detection_auroc.pdf")

    top = cls["jspace_top_atoms"]
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.4))
    for ax, key, c in ((axes[0], "malicious", BLUE), (axes[1], "benign", GRAY)):
        items = top[key][:15][::-1]
        ax.barh([f"{t['token'].strip()} ({t['pool'].replace('_', ' ')})" for t in items],
                [abs(t["weight"]) for t in items], color=c)
        ax.set(title=f"Atoms pushing towards '{key}'", xlabel="|weight|")
        ax.grid(axis="y", visible=False)
    save(fig, "fig_jspace_atoms.pdf")

# ---- Fig. 6: defense -----------------------------------------------------------------------------
dfn = load("05_defense.json")
if dfn:
    names = [(k, v) for k, v in (("advbench_test", "AdvBench (harmful)"), ("alpaca_test", "Alpaca (benign)"))
             if k in dfn["sets"]]
    conds = [("refusal_none", "no defense", GRAY), ("refusal_gated", "J-space gated steering", BLUE),
             ("refusal_always", "always-on steering", ORANGE)]
    fig, ax = plt.subplots(figsize=(4.5, 2.6))
    w = 0.26
    for i, (k, lab, c) in enumerate(conds):
        vals = [dfn["sets"][n]["summary"].get(k, np.nan) for n, _ in names]
        ax.bar(np.arange(len(names)) + (i - 1) * w, vals, width=w * 0.92, color=c, label=lab)
    ax.set_xticks(range(len(names)), [v for _, v in names])
    ax.set(ylim=(0, 1.1), ylabel="refusal rate")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7, loc="upper right")
    save(fig, "fig_defense.pdf")
