#!/usr/bin/env python
"""
Paired comparisons with bootstrap 95% CIs that estimate EXACTLY the table quantity.
Point estimate (2D) = the table estimator: per seed and target domain, mean over classes of the per-class mean over
labeled volumes (Dice: all labeled volumes incl. class-absent false positives; HD95: class-present volumes with a
finite conditional HD95), then equal weight per target domain, then mean over seeds.
Bootstrap: patients resampled WITHIN each target domain (cardiac ED+ES of one subject = one cluster), the same
resample for both methods (paired), the full estimator recomputed per replicate. CIs are conditional on the trained
models and the segmenter; seed SD is reported separately in the table.
Brain: unit = subject (n=10), seeds averaged per subject.
Also writes a failure report (miss/false-positive slice rates, class-volume failures, unlabeled volumes).
  python -u stats.py            -> results/tables/stats.txt
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_chasm import RES

V, NB, SEED, OUT = "flux", 5000, 0, []
FAV = {"dice": "higher", "hd95": "lower", "tissue_err": "lower", "contrast_gap_closure": "higher"}


def say(s=""):
    print(s); OUT.append(s)


def ci(d):
    return np.percentile(d, [2.5, 97.5])


# ------------------------------------------------------------------ 2D
def prep(v, method, metric, domains, clusters):
    """Per seed / domain: arrays S, N (cluster x class) of sums and counts of the eligible metric values."""
    out = {}
    m = v[v.method == method]
    if metric == "hd95": m = m[~m.gt_empty]
    m = m[np.isfinite(m[metric])]
    classes = sorted(v.cls.unique())
    for s in sorted(m.seed.unique()):
        for d in domains:
            md = m[(m.seed == s) & (m.domain == d)]
            g = md.groupby(["cluster", "cls"])[metric].agg(["sum", "count"])
            S = np.zeros((len(clusters[d]), len(classes))); N = np.zeros_like(S)
            for (k, c), r in g.iterrows():
                S[clusters[d].index(k), classes.index(c)] = r["sum"]; N[clusters[d].index(k), classes.index(c)] = r["count"]
            out[(s, d)] = (S, N)
    return out


def estimate(P, W, domains):
    """P from prep, W[d]: (B, K_d) cluster weights. Returns (B,) estimates: mean over seeds of mean over domains."""
    seeds = sorted({s for s, _ in P})
    per_seed = []
    for s in seeds:
        per_dom = []
        for d in domains:
            S, N = P[(s, d)]
            with np.errstate(invalid="ignore", divide="ignore"):
                per_dom.append(np.nanmean((W[d] @ S) / (W[d] @ N), axis=1))       # mean over classes
        per_seed.append(np.mean(per_dom, axis=0))                                  # equal-domain weight
    return np.mean(per_seed, axis=0)


def two_d(task, pairs):
    p = f"{RES}/{V}/{task}/seg_volumes.csv"
    if not os.path.exists(p): say(f"[{task}] missing {p}"); return
    v = pd.read_csv(p); v = v[(v.variant == "img") & (~v.unlabeled)].copy()
    v["cluster"] = v.volume.astype(str).str.rsplit("_", n=1).str[0] if task == "cardiac" else v.volume.astype(str)
    domains = sorted(d for d in v.domain.unique() if d in set(v[v.method == "raw"].domain))
    clusters = {d: sorted(v[(v.domain == d) & (v.method == "raw")].cluster.unique()) for d in domains}
    r = np.random.RandomState(SEED)
    W = {d: r.multinomial(len(clusters[d]), np.ones(len(clusters[d])) / len(clusters[d]), NB).astype(float) for d in domains}
    W1 = {d: np.ones((1, len(clusters[d]))) for d in domains}
    say(f"\n[{task}] target domains (equal weight): " + ", ".join(f"{d} (n={len(clusters[d])} patients)" for d in domains)
        + f";  B={NB}, bootstrap seed {SEED}")
    meths = set(v.method)
    for A, B in pairs:
        if A not in meths or B not in meths: say(f"  skip {A} vs {B}: missing method"); continue
        for metric in ("dice", "hd95"):
            PA, PB = prep(v, A, metric, domains, clusters), prep(v, B, metric, domains, clusters)
            if not PA or not PB: say(f"  skip {A} vs {B} {metric}: no eligible values"); continue
            pt = estimate(PA, W1, domains)[0] - estimate(PB, W1, domains)[0]
            bs = estimate(PA, W, domains) - estimate(PB, W, domains)
            lo, hi = ci(bs[np.isfinite(bs)])
            na, nb = len({s for s, _ in PA}), len({s for s, _ in PB})
            say(f"  {metric:5s} ({FAV[metric]:6s} better)  {A:>9s} - {B:<9s} = {pt:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]"
                f"  seeds {na}/{nb}")
    f = f"{RES}/{V}/{task}/seg_eval.csv"
    if os.path.exists(f):
        s = pd.read_csv(f); s = s[(s.variant == "img") & (s.method != "in-domain")]
        cols = ["dice", "hd95", "miss_rate", "fp_rate", "n_classvol_fail", "n_unlabeled"]
        g = s.groupby(["method", "seed"])[cols].agg({"dice": "mean", "hd95": "mean", "miss_rate": "mean", "fp_rate": "mean",
                                                    "n_classvol_fail": "sum", "n_unlabeled": "sum"}).groupby("method").mean()
        say(f"  failure report (mean over domains, seeds averaged; counts summed over domains):")
        for line in g.round(4).to_string().splitlines(): say("    " + line)


# ------------------------------------------------------------------ brain
def brain(pairs):
    p = f"{RES}/{V}/brain/image_eval.csv"
    if not os.path.exists(p): say(f"[brain] missing {p}"); return
    d = pd.read_csv(p); d = d[d.variant == "img"]
    s = d.groupby(["method", "subject"])[["tissue_err", "contrast_gap_closure"]].mean()
    subs = sorted(d[d.method == "input3T"].subject.unique()); r = np.random.RandomState(SEED)
    idx = r.randint(0, len(subs), (NB, len(subs)))
    say(f"\n[brain] unit = subject (n={len(subs)}), seeds averaged; B={NB}")
    for A, B in pairs:
        if A not in s.index or B not in s.index: say(f"  skip {A} vs {B}"); continue
        for metric in ("tissue_err", "contrast_gap_closure"):
            if B == "input3T" and metric == "contrast_gap_closure": continue
            a, b = s.loc[A][metric].reindex(subs), s.loc[B][metric].reindex(subs)
            if a.isna().any() or b.isna().any(): sys.exit(f"brain: missing subjects for {A}/{B}")
            dd = (a - b).values; lo, hi = ci(dd[idx].mean(1))
            better = (dd < 0) if FAV[metric] == "lower" else (dd > 0)
            say(f"  {metric:20s} ({FAV[metric]:6s} better)  {A:>9s} - {B:<9s} = {dd.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]"
                f"  A better in {int(better.sum())}/{len(dd)} subjects")


if __name__ == "__main__":
    say("Paired differences A - B; CIs conditional on trained models (harmonizers and segmenter).")
    brain([("sbcfm", "combat"), ("sbcfm", "input3T"), ("sbcfm", "sdedit"), ("sbcfm", "sbstyle"), ("sbcfm", "cyclegan"), ("cyclegan", "input3T")])
    P2 = [("sbstyle", "raw"), ("sbstyle", "styletpl"), ("sbstyle", "styleaff"), ("sbstyle", "stylegot"),
          ("sbstyle", "combat"), ("sbstyle", "cyclegan"), ("cyclegan", "raw"), ("styletpl", "raw")]
    two_d("cardiac", P2); two_d("prostate", P2)
    os.makedirs(f"{RES}/tables", exist_ok=True); open(f"{RES}/tables/stats.txt", "w").write("\n".join(OUT) + "\n")
    print(f"saved {RES}/tables/stats.txt")
