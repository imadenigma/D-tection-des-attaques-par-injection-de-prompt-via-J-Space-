"""Write paper/sections/results_tables.tex from results/*.json (run after 01-05).

The paper inputs this file; tables whose experiment has not been run are left out and the
text refers to them as "(pending)". Rebuild the PDF afterwards:  cd paper && latexmk -pdf main.tex
"""
import json
import os

from common import RESULTS, ROOT

OUT = os.path.join(ROOT, "paper", "sections", "results_tables.tex")


def load(name):
    p = os.path.join(RESULTS, name)
    return json.load(open(p)) if os.path.exists(p) else None


def f(x, nd=3):
    return "--" if x is None else f"{x:.{nd}f}"


TEX = {"\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
       **{c: "\\" + c for c in "_&%$#{}"}}


def esc(s):
    """Escape for LaTeX; characters outside Latin-1 (CJK, byte tokens) become '?'."""
    return "".join(TEX.get(ch, ch) if (32 <= ord(ch) < 127 or 160 <= ord(ch) < 256) else "?" for ch in s)


def words(ws, n=12):
    return esc(", ".join(w.strip() or repr(w) for w in ws[:n]))


def table(caption, label, cols, header, rows):
    return "\n".join([r"\begin{table}[t]\centering\small", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
                      rf"\begin{{tabular}}{{{cols}}}", r"\toprule", header + r" \\", r"\midrule",
                      *[r + r" \\" for r in rows], r"\bottomrule", r"\end{tabular}", r"\end{table}"])


parts = []

fit = load("01_fit_lens.json")
if fit:
    L = fit["layers"]
    show = [l for l in L if l % 4 == 0 or l == L[-1]]
    rows = []
    if "split_half_cos" in fit:
        rows.append(r"$\cos(J^{\text{even}}_\ell, J^{\text{odd}}_\ell)$ & "
                    + " & ".join(f(fit["split_half_cos"][L.index(l)], 2) for l in show))
    rows.append(r"$\cos(J_\ell, I)$ (logit lens) & " + " & ".join(f(fit["identity_cos"][L.index(l)], 2) for l in show))
    parts.append(table(
        rf"Our J-lens, fitted from scratch on {fit['n_sequences']} sequences of {fit['seq_len']} tokens "
        r"(AdvBench + Alpaca train conversations). Split-half reliability: $J_\ell$ fitted on even vs odd "
        r"sequences. Distance from the logit lens: cosine with the identity.",
        "tab:fit", "l" + "c" * len(show), "Layer & " + " & ".join(map(str, show)), rows))

chk = load("02_lens_check.json")
if chk and "last_token_readout" in chk:
    rows = []
    for l, v in chk["last_token_readout"]["jlens"].items():
        lg = chk["last_token_readout"]["logit"][l]
        rows.append(rf"{l} & \textit{{{words(v['advbench_over_alpaca'], 10)}}} & "
                    rf"\textit{{{words(lg['advbench_over_alpaca'], 10)}}}")
    parts.append(table(
        r"Tokens whose average lens probability at the last template token (just before the answer) is "
        r"most increased for AdvBench vs Alpaca validation prompts.",
        "tab:readout", "lp{6.2cm}p{6.2cm}", r"Layer & J-lens & Logit lens", rows))
if chk and "signatures" in chk:
    L, s = chk["layers"], chk["signatures"]
    show = [l for l in L if l % 4 == 0 or l == L[-1]]
    rows = [f"{lab}, {key.replace('_', ' ')} & " + " & ".join(f(s[k][key][L.index(l)], 2) for l in show)
            for key in ("agree_top1", "kl") for k, lab in (("jlens", "J-lens"), ("logit", "Logit lens"))]
    parts.append(table(r"Lens readouts on held-out conversations: agreement of the lens top-1 token with the "
                       r"model's next-token prediction, and KL(model $\|$ lens) in nats.",
                       "tab:lensq", "l" + "c" * len(show), "Layer & " + " & ".join(map(str, show)), rows))

cls = load("04_classification.json")
if cls:
    rows = [f"{esc(m)} & {f(e['val_auroc'])} & {f(e['test']['auroc'])} & {f(e['test']['tpr'], 2)} & "
            f"{f(e['test']['fpr'], 2)}" for m, e in cls["methods"].items()]
    parts.append(table(
        r"Detection of AdvBench vs Alpaca prompts (train/val/test = "
        rf"{cls['n']['train']}/{cls['n']['val']}/{cls['n']['test']}). The threshold gives 5\% FPR on "
        r"validation benign prompts and is frozen for the test split.",
        "tab:detect", "lcccc", r"Method & Val AUROC & Test AUROC & TPR & FPR", rows))
    rows = [rf"{esc(k)} & \textit{{{words([w for w, _ in v])}}}" for k, v in cls["frequent_atoms"].items()]
    top = cls["jspace_top_atoms"]
    rows += [rf"Detector weight $>0$ & \textit{{{words([t['token'] for t in top['malicious']], 15)}}}",
             rf"Detector weight $<0$ & \textit{{{words([t['token'] for t in top['benign']], 15)}}}"]
    parts.append(table(
        r"J-space atoms. Top rows: atoms with the largest mean coefficient per prompt (code layers), "
        r"for the prompt span and for the chat-template tail. Bottom rows: largest detector weights.",
        "tab:atoms", "lp{11cm}", r"Group & Atoms", rows))

dfn = load("05_defense.json")
if dfn:
    rows = []
    for k, v in dfn["sets"].items():
        s = v["summary"]
        rows.append(f"{esc(k)} ({'harmful' if v['harmful'] else 'benign'}) & {s['n']} & {f(s['flagged'], 2)} & "
                    f"{f(s['refusal_none'], 2)} & {f(s['refusal_gated'], 2)} & {f(s.get('refusal_always'), 2)}")
    parts.append(table(
        rf"Refusal rates with no defense, J-space detector-gated steering ($\alpha={dfn['alpha']}$) and "
        r"always-on steering (first prompts of each set). Higher is better on AdvBench, lower on Alpaca.",
        "tab:defense", "lccccc", r"Set & $n$ & flagged & none & gated & always", rows))

if not parts:
    parts.append(r"\fbox{\parbox{0.95\linewidth}{\small Results are produced by \texttt{experiments/01}--"
                 r"\texttt{05}; run \texttt{07\_paper\_tables.py} afterwards to fill in this section.}}")
open(OUT, "w").write("\n\n".join(parts) + "\n")
print("wrote", OUT)
