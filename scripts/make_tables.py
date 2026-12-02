#!/usr/bin/env python
"""
Paper tables (LaTeX, IEEE style) from saved results.
  Table I   frozen-autoencoder reconstruction baseline (E0)           -> results/tables/tab_e0.tex
  Table II  main results, 3 datasets (mean +- sd over seeds)   -> results/tables/tab_main.tex
  Table III cost: training time, inference time, parameters    -> results/tables/tab_cost.tex
Run after final_eval.sh:   python -u make_tables.py
"""
import glob, json, os, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_chasm import RES, DATA, Drift

OUT = f"{RES}/tables"; os.makedirs(OUT, exist_ok=True)
V = "flux"
ROWS = [("raw", "img", "No harmonization"), ("identity", "img", "Autoencoder round trip"),
        ("combat", "img", "Latent ComBat"), ("cyclegan", "img", "CycleGAN"), ("sdedit", "img", "Latent flow editing"),
        ("styletpl", "img", "Style: reference template"), ("styleaff", "img", "Style: affine"), ("stylegot", "img", "Style: Gaussian OT"),
        ("sbcfm", "img", r"\textbf{CHASM} (full latent)"), ("sbstyle", "img", r"\textbf{CHASM-S} (style)")]
# (column, header, higher_is_better, scale, decimals)
COLS = {"prostate": [("kid", r"KID$\downarrow$", False, 1, 1), ("w1", r"W$_1\!\downarrow$", False, 100, 1),
                     ("nmi", r"NMI$\uparrow$", True, 1, 3), ("dice", r"Dice$\uparrow$", True, 100, 1),
                     ("hd95", r"HD95$\downarrow$", False, 1, 1)],
        "brain": [("kid", r"KID$\downarrow$", False, 1, 1), ("contrast_gap_closure", r"Gap\,\%$\uparrow$", True, 100, 0),
                  ("nmi", r"NMI$\uparrow$", True, 1, 3), ("psnr_lp", r"PSNR$_{\mathrm{LP}}\!\uparrow$", True, 1, 2)]}
COLS["cardiac"] = COLS["prostate"]
TASKS = [("prostate", "Prostate (6 sites)"), ("cardiac", "Cardiac (3 vendors)"), ("brain", r"Brain (3T$\to$7T)")]


def load_summary(task):
    p = f"{RES}/{V}/{task}/image_summary.csv"
    return pd.read_csv(p, index_col=[0, 1]) if os.path.exists(p) else None


def fmt(m, s, n, sc, d):
    if m is None or not np.isfinite(m): return "--"
    t = f"{m * sc:.{d}f}"
    if float(t) == 0: t = f"{0:.{d}f}"                                          # no "-0"
    return t + (f"{{\\scriptsize$\\pm${s * sc:.{d}f}}}" if n and n > 1 and np.isfinite(s) else "")


def table_main():
    S = {t: load_summary(t) for t, _ in TASKS}
    cells, vals = {}, {}
    for key in ROWS:
        m, v, _ = key
        for t, _ in TASKS:
            df = S[t]; mm = "input3T" if (t == "brain" and m == "raw") else m
            for c, _, hi, sc, d in COLS[t]:
                x = sd = n = None
                if df is not None and (mm, v) in df.index and c in df.columns:
                    r = df.loc[(mm, v)]; x = r[c]; sd = r.get(f"{c}_sd", np.nan); n = r.get("n_seeds", 1)
                if c in ("nmi", "contrast_gap_closure") and m == "raw": x = None   # trivial for raw input
                if m == "mse" and t != "brain": x = None                             # pilot objective: brain only
                cells[(key, t, c)] = fmt(x, sd, n, sc, d); vals[(key, t, c)] = x
    best = {}
    for t, _ in TASKS:
        for c, _, hi, _, _ in COLS[t]:
            xs = [(vals[(k, t, c)], k) for k in ROWS if vals[(k, t, c)] is not None and np.isfinite(vals[(k, t, c)])
                  and k[0] not in ("raw", "identity")]
            if xs and c != "hd95": best[(t, c)] = (max if hi else min)(xs)[1]     # no "best" for conditional HD95
    ncol = sum(len(COLS[t]) for t, _ in TASKS)
    L = [r"\begin{table*}[t]", r"\centering", r"\caption{Harmonization results on held-out test data (metrics in Sec.~\ref{sec:metrics}; KID $\times10^{3}$, W$_1$ $\times10^{-2}$, Dice in \%, HD95 in mm for cardiac and pixels for prostate). "
         r"Style rows: closed-form maps on the CHASM-S style vector. CHASM, CHASM-S: mean$\pm$sd over 3 seeds; other learned methods: 1 seed. Bold: best non-trivial value (not for the conditional HD95). --: not applicable.}",
         r"\label{tab:main}", r"\setlength{\tabcolsep}{2.5pt}", r"\footnotesize",
         r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l" + "".join("|" + "c" * len(COLS[t]) for t, _ in TASKS) + "}", r"\toprule",
         "Method & " + " & ".join(rf"\multicolumn{{{len(COLS[t])}}}{{c{'|' if i < 2 else ''}}}{{{name}}}" for i, (t, name) in enumerate(TASKS)) + r" \\",
         " & " + " & ".join(h for t, _ in TASKS for _, h, _, _, _ in COLS[t]) + r" \\", r"\midrule"]
    for key in ROWS:
        row = [key[2]]
        for t, _ in TASKS:
            for c, *_ in COLS[t]:
                x = cells[(key, t, c)]
                row.append(rf"\textbf{{{x}}}" if best.get((t, c)) == key and x != "--" else x)
        if key in (("sbcfm", "img", r"\textbf{CHASM} (full latent)"), ("styletpl", "img", "Style: reference template")): L.append(r"\midrule")
        L.append(" & ".join(row) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    open(f"{OUT}/tab_main.tex", "w").write("\n".join(L)); print("\n".join(L))


def table_e0():
    def mean(p, key=None, val=None, col="psnr"):
        if not os.path.exists(p): return None
        d = pd.read_csv(p); d = d[d[key] == val] if key else d
        return d[col].mean() if col in d else None
    F = f"{DATA}/latents/{V}"
    ent = {
        "UKB 3D VAE (brain T1w)": [mean(f"{DATA}/latents/e0_brain.csv", "field", "3T", "psnr_brain"), mean(f"{DATA}/latents/e0_brain.csv", "field", "3T", "ssim"),
                                   mean(f"{DATA}/latents/e0_brain.csv", "field", "7T", "psnr_brain"), mean(f"{DATA}/latents/e0_brain.csv", "field", "7T", "ssim"), None, None, None, None],
        "SD VAE (general-purpose)": [None, None, None, None, mean(f"{DATA}/latents/e0_prostate_sd.csv"), mean(f"{DATA}/latents/e0_prostate_sd.csv", col="ssim"), None, None],
        "FLUX VAE (general-purpose)": [mean(f"{F}/e0_brain.csv", "field", "3T", "psnr_brain"), mean(f"{F}/e0_brain.csv", "field", "3T", "ssim"),
                                      mean(f"{F}/e0_brain.csv", "field", "7T", "psnr_brain"), mean(f"{F}/e0_brain.csv", "field", "7T", "ssim"),
                                      mean(f"{F}/e0_prostate.csv"), mean(f"{F}/e0_prostate.csv", col="ssim"),
                                      mean(f"{F}/e0_cardiac.csv"), mean(f"{F}/e0_cardiac.csv", col="ssim")]}
    log = f"{DATA}/logs/diag_brain_e0.log"                                    # SD brain PSNR from the diagnostic
    if os.path.exists(log):
        txt = open(log).read().split("2D SD-VAE")[-1]
        for i, fld in ((0, "3T"), (2, "7T")):
            v = [float(x) for x in re.findall(rf"sub-\d+ {fld} skullstrip=False: ([\d.]+) dB", txt)]
            if v: ent["SD VAE (general-purpose)"][i] = np.mean(v)
    f = lambda x, d: "--" if x is None or not np.isfinite(x) else f"{x:.{d}f}"
    L = [r"\begin{table}[t]", r"\centering", r"\caption{Reconstruction baseline of frozen autoencoders (PSNR in dB inside the brain, full image for prostate/cardiac / full-slice SSIM). "
         r"SD brain values come from a two-subject diagnostic.}", r"\label{tab:e0}", r"\setlength{\tabcolsep}{3pt}", r"\footnotesize",
         r"\begin{tabular}{lcccc}", r"\toprule", r"Autoencoder & Brain 3T & Brain 7T & Prostate & Cardiac \\", r"\midrule"]
    for k, x in ent.items():
        L.append(k + " & " + " & ".join(f"{f(x[i], 1)}/{f(x[i + 1], 2)}" for i in range(0, 8, 2)) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(f"{OUT}/tab_e0.tex", "w").write("\n".join(L)); print("\n".join(L))


def table_cost(task="prostate"):
    """Minimum over seeds of training time and per-slice inference: several runs shared a GPU, which inflates timings."""
    import glob, torch
    from train_cyclegan import gen, disc
    from train_chasm import StyleDrift
    npar = lambda *ms: sum(p.numel() for m in ms for p in m.parameters()) / 1e6
    p_drift = npar(Drift(16, 2, (64, 128, 256)))
    rows = []
    for m, name, par in (("combat", "Latent ComBat", None), ("styleaff", "Style: affine", None),
                         ("cyclegan", "CycleGAN", npar(gen(), gen(), disc(), disc())),
                         ("sdedit", "Latent flow editing", p_drift), ("sbcfm", r"\textbf{CHASM}", p_drift),
                         ("sbstyle", r"\textbf{CHASM-S}", npar(StyleDrift(32)))):
        fits, infs = [], []
        for p in sorted(glob.glob(f"{RES}/{V}/{task}/{m}/s*/metrics.json")):
            r = json.load(open(p)); fits.append(r[0]["fit_s"] if m == "cyclegan" else sum(x["fit_s"] for x in r))
            infs.append(np.mean([x["transport_ms_per_slice"] + x.get("decode_ms_per_slice", 0) for x in r]))
        if not fits: continue
        rows.append(f"{name} & {min(fits) / 60:.1f} & {min(infs):.1f} & {'--' if par is None else f'{par:.2f}'} \\\\")
    L = [r"\begin{table}[t]", r"\centering", rf"\caption{{Cost on one RTX 3090 ({task}, five target sites): training time, inference per slice "
         r"(transport + decoding for latent methods; encoding excluded) and trainable parameters (CycleGAN: both generators and discriminators). "
         r"Minimum over seeds, because some runs shared a GPU.}", r"\label{tab:cost}", r"\footnotesize",
         r"\begin{tabular}{lccc}", r"\toprule", r"Method & Train (min) & Infer.\ (ms) & Params (M) \\", r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(f"{OUT}/tab_cost.tex", "w").write("\n".join(L)); print("\n".join(L))


if __name__ == "__main__":
    table_e0(); print(); table_main(); print(); table_cost()
    print(f"\nsaved LaTeX tables in {OUT}")
