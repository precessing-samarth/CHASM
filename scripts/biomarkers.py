#!/usr/bin/env python
"""
Biomarker agreement from the reference-only segmenter, per harmonization method (uses seg_volumes.csv).
  cardiac : LV and RV ejection fraction EF = (V_ED - V_ES) / V_ED (slice thickness cancels within a subject),
            relative volume error of LV, MYO, RV per phase
  prostate: relative gland-volume error (pixel spacing cancels)
Unit = patient; seeds averaged per patient; target (source) domains weighted equally; paired bootstrap of the
mean absolute error difference with patients resampled within each domain. Output: results/tables/biomarkers.txt
  python -u biomarkers.py
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_chasm import RES

NB, SEED, OUT = 5000, 0, []
METHODS = ["raw", "identity", "combat", "cyclegan", "styletpl", "styleaff", "stylegot", "sbcfm", "sbstyle"]
PAIRS = [("sbstyle", "raw"), ("sbstyle", "styleaff"), ("sbstyle", "combat"), ("sbstyle", "cyclegan"), ("cyclegan", "raw")]


def say(s=""):
    print(s); OUT.append(s)


def icc_a1(x, y):
    """ICC(A,1), absolute agreement, two-way random, single measurement (McGraw & Wong)."""
    X = np.c_[x, y]; n, k = X.shape; m = X.mean()
    msr = k * ((X.mean(1) - m) ** 2).sum() / (n - 1); msc = n * ((X.mean(0) - m) ** 2).sum() / (k - 1)
    mse = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + m) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def per_patient(task):
    v = pd.read_csv(f"{RES}/flux/{task}/seg_volumes.csv")
    v = v[(v.variant == "img") & (~v.unlabeled) & (v.method.isin(METHODS))]
    rows = []
    if task == "cardiac":
        v["subject"] = v.volume.astype(str).str.rsplit("_", n=1).str[0]; v["phase"] = v.volume.astype(str).str.rsplit("_", n=1).str[1]
        for (m, s, d, sub), g in v.groupby(["method", "seed", "domain", "subject"]):
            r = dict(method=m, seed=s, domain=d, patient=sub)
            for c, name in ((1, "LV"), (3, "RV")):
                e = g[(g.cls == c) & (g.phase == "ED")]; t = g[(g.cls == c) & (g.phase == "ES")]
                if len(e) == 1 and len(t) == 1 and e.gt_vox.iloc[0] > 0:
                    ef_g = 100 * (e.gt_vox.iloc[0] - t.gt_vox.iloc[0]) / e.gt_vox.iloc[0]
                    ef_p = 100 * (e.pred_vox.iloc[0] - t.pred_vox.iloc[0]) / max(e.pred_vox.iloc[0], 1)
                    r.update({f"{name}EF_gt": ef_g, f"{name}EF_pred": ef_p, f"{name}EF_err": ef_p - ef_g})
            for c, name in ((1, "LV"), (2, "MYO"), (3, "RV")):
                q = g[(g.cls == c) & (g.gt_vox > 0)]
                if len(q): r[f"{name}vol_relerr"] = float((100 * (q.pred_vox - q.gt_vox) / q.gt_vox).abs().mean())
            rows.append(r)
    else:
        q = v[(v.cls == 1) & (v.gt_vox > 0)]
        for _, x in q.iterrows():
            rows.append(dict(method=x.method, seed=x.seed, domain=x.domain, patient=str(x.volume),
                             vol_relerr=abs(100 * (x.pred_vox - x.gt_vox) / x.gt_vox), vol_gt=x.gt_vox, vol_pred=x.pred_vox))
    P = pd.DataFrame(rows)
    return P.groupby(["method", "domain", "patient"]).mean(numeric_only=True).reset_index()   # seeds averaged


def summarize(task, P, endpoints):
    say(f"\n[{task}] equal weight per source domain; unit = patient (seeds averaged); B={NB}")
    doms = sorted(P.domain.unique())
    for ep, kind in endpoints:
        say(f"  {ep}:")
        for m in METHODS:
            q = P[P.method == m]
            if q.empty or (f"{ep}_err" if kind == "ef" else ep) not in q: continue
            if kind == "ef":
                err = q[f"{ep}_err"]; mae = q.groupby("domain")[f"{ep}_err"].apply(lambda e: e.abs().mean()).mean()
                ok = q[[f"{ep}_gt", f"{ep}_pred"]].dropna()
                say(f"    {m:9s} MAE {mae:6.2f} pts  bias {err.mean():+6.2f}  LoA [{err.mean() - 1.96 * err.std():+.1f}, {err.mean() + 1.96 * err.std():+.1f}]"
                    f"  ICC(A,1) {icc_a1(ok.iloc[:, 0].values, ok.iloc[:, 1].values):.3f}  n={len(ok)}")
            else:
                mae = q.groupby("domain")[ep].mean().mean(); say(f"    {m:9s} mean |rel. error| {mae:6.2f} %  n={q[ep].notna().sum()}")
        r = np.random.RandomState(SEED)
        for A, B in PAIRS:
            col = f"{ep}_err" if kind == "ef" else ep
            a = P[P.method == A].set_index(["domain", "patient"])[col].abs()
            b = P[P.method == B].set_index(["domain", "patient"])[col].abs()
            d = (a - b).dropna()
            if d.empty: continue
            pt = d.groupby(level=0).mean().mean(); bs = np.zeros(NB)
            for dom in doms:
                x = d.loc[dom].values; bs += x[r.randint(0, len(x), (NB, len(x)))].mean(1) / len(doms)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            say(f"    |err| {A:>8s} - {B:<8s} = {pt:+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]  (negative favors {A}; n={len(d)} patients)")


if __name__ == "__main__":
    say("Biomarker agreement with ground truth (segmenter trained on the reference scanner only). CIs conditional on trained models.")
    summarize("cardiac", per_patient("cardiac"), [("LVEF", "ef"), ("RVEF", "ef"), ("LVvol_relerr", "vol"), ("MYOvol_relerr", "vol"), ("RVvol_relerr", "vol")])
    summarize("prostate", per_patient("prostate"), [("vol_relerr", "vol")])
    os.makedirs(f"{RES}/tables", exist_ok=True); open(f"{RES}/tables/biomarkers.txt", "w").write("\n".join(OUT) + "\n")
    print(f"saved {RES}/tables/biomarkers.txt")
