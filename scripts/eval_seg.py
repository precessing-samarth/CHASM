#!/usr/bin/env python
"""
E2 evaluation: source-only U-Net on target-domain TEST volumes, for every input variant:
  raw        original target images (no harmonization)
  hist       per-volume quantile (histogram) matching to source train intensities
  <method>   every results/<vae>/<task>/<method>/s<seed>/harmonized_<tgt>.pt  -> 'img' and 'img_R' (CHASM-R)
  (in-domain) source test split = upper bound
Volume-level Dice per class (prostate: gland; cardiac: LV, MYO, RV).
HD95 (v2): 2D per slice, in physical units (cardiac: mm, in-plane 1.25 mm; prostate: pixels, in-plane spacing not
resampled), averaged over slices where both masks are non-empty. Misses are counted, never dropped silently:
  miss_rate = fraction of GT-positive slices with an empty prediction; fp_rate = fraction of GT-negative slices with a prediction;
  vol_fail = class absent from the whole predicted volume although present in GT (counted per class-volume).
  hd95 = CONDITIONAL 2D HD95 (mean over slices with both masks non-empty) - always read together with miss_rate / vol_fail.
Volumes with no annotated class at all are treated as UNLABELED (missing annotation), excluded and counted - never scored as empty organs.
Harmonized outputs are checked against the current test set (saved masks and groups must match exactly), else the run aborts.
Per-volume rows -> seg_volumes.csv; domain summary -> seg_eval.csv

  python -u eval_seg.py --task prostate --gpu 0
Output: results/<vae>/<task>/seg_eval.csv  + printed summary (mean over target domains)
"""
import argparse, glob, os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_chasm import load_2d, SRC, RES, DATA
from train_seg import build_unet, predict, dice_per_class, NCLS

CLS = {"prostate": ["prostate"], "cardiac": ["LV", "MYO", "RV"]}


def volume_ids(task, vae, dom, test):
    if task == "prostate":
        return None
    x = torch.load(f"{DATA}/latents/{vae}/{task}/{dom}.pt", weights_only=False)
    return np.array([f"{m['subject']}_{m['phase']}" for m in x["meta"]])[test]


SPACING = {"cardiac": (1.25, 1.25), "prostate": (1.0, 1.0)}     # prostate: pixel units


def _surf(m):
    from scipy.ndimage import binary_erosion
    return m & ~binary_erosion(m)


def hd95_2d(p, g, sp):
    """Symmetric 95th-percentile Hausdorff distance (MONAI convention: max of the two directed 95th percentiles)."""
    from scipy.ndimage import distance_transform_edt
    ps, gs = _surf(p), _surf(g)
    dg = distance_transform_edt(~gs, sampling=sp); dp = distance_transform_edt(~ps, sampling=sp)
    return float(max(np.percentile(dg[ps], 95), np.percentile(dp[gs], 95)))


def score(P, Y, vids, nc, sp):
    """Per-volume, per-class rows: dice, hd95 (mean over slices with both masks non-empty), miss/fail counts."""
    rows = []
    for v in sorted(set(vids)):
        i = vids == v; d = dice_per_class(P[i], Y[i], nc)
        for c in range(1, nc):
            p, g = P[i] == c, Y[i] == c
            gpos, ppos = g.reshape(len(g), -1).any(1), p.reshape(len(p), -1).any(1)
            both = np.where(gpos & ppos)[0]
            h = [hd95_2d(p[k], g[k], sp) for k in both]
            rows.append(dict(volume=str(v), cls=c, dice=float(d[c - 1]), hd95=float(np.mean(h)) if h else np.nan,
                             n_slices=int(len(g)), gt_slices=int(gpos.sum()), pred_slices=int(ppos.sum()), pair_slices=int(len(both)),
                             gt_vox=int(g.sum()), pred_vox=int(p.sum()),
                             miss_slices=int((gpos & ~ppos).sum()),
                             fp_slices=int((~gpos & ppos).sum()), gt_empty=bool(gpos.sum() == 0),
                             vol_fail=bool(gpos.sum() > 0 and ppos.sum() == 0)))
    return rows


def quantile_match(x, vids, ref, q=np.linspace(0.5, 99.5, 200)):
    out = x.clone().numpy(); rq = np.percentile(ref, q)
    for v in sorted(set(vids)):
        i = vids == v; vals = out[i]; fg = vals[vals > 0.02]
        if len(fg) < 100: continue
        tq = np.percentile(fg, q)
        out[i] = np.where(vals > 0.02, np.interp(vals, tq, rq), vals)
    return torch.from_numpy(out.clip(0, 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["prostate", "cardiac"], required=True)
    ap.add_argument("--vae", default="flux"); ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seg_seed", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device(f"cuda:{a.gpu}"); nc = NCLS[a.task]; src = SRC[a.task]; base = f"{RES}/{a.vae}/{a.task}"
    net = build_unet(nc).to(dev); net.load_state_dict(torch.load(f"{base}/seg/unet_s{a.seg_seed}.pt", map_location=dev)); net.eval()
    D = load_2d(a.task, a.vae); S = D[src]
    ref = S["img"][~S["test"]].float().numpy(); ref = ref[ref > 0.02][::50]
    rows, vrows = [], []; sp = SPACING[a.task]

    def add(method, seed, variant, dom, X, Y, vids):
        P = predict(net, X, dev).numpy(); vr = pd.DataFrame(score(P, Y, vids, nc, sp))
        vr["unlabeled"] = vr.groupby("volume").gt_empty.transform("all")      # no annotated class -> missing annotation
        vr = vr.assign(method=method, seed=seed, variant=variant, domain=dom, seg_seed=a.seg_seed); vrows.append(vr)
        n_unl = int(vr[vr.unlabeled].volume.nunique()); vr = vr[~vr.unlabeled]
        ev = vr[~vr.gt_empty]                                                   # classes present in the GT volume
        pc = ev.groupby("cls")
        r = dict(method=method, seed=seed, variant=variant, domain=dom, n_vol=int(vr.volume.nunique()),
                 dice=float(vr.groupby("cls").dice.mean().mean()), hd95=float(pc.hd95.mean().mean()),
                 miss_rate=float(ev.miss_slices.sum() / max(ev.gt_slices.sum(), 1)),
                 fp_rate=float(vr.fp_slices.sum() / max((vr.n_slices - vr.gt_slices).sum(), 1)),
                 n_classvol_fail=int(ev.vol_fail.sum()), n_vol_anyfail=int(ev[ev.vol_fail].volume.nunique()),
                 n_gt_empty=int(vr.gt_empty.sum()), n_unlabeled=n_unl, seg_seed=a.seg_seed)
        r.update({f"dice_{CLS[a.task][c - 1]}": float(x) for c, x in vr.groupby("cls").dice.mean().items()})
        rows.append(r)
        print(f"  {method:10s} s{seed} {variant:6s} {dom:8s} Dice {r['dice']:.4f}  HD95 {r['hd95']:.2f}  "
              f"miss {r['miss_rate']:.3f}  fp {r['fp_rate']:.3f}  fail {r['n_classvol_fail']}  unlabeled {r['n_unlabeled']}", flush=True)

    # in-domain upper bound
    te = S["test"]; vids = volume_ids(a.task, a.vae, src, te.numpy())
    add("in-domain", 0, "img", src, S["img"][te], S["mask"][te].numpy(), vids if vids is not None else S["groups"][te.numpy()])

    for tgt in [k for k in D if k != src]:
        T = D[tgt]; te = T["test"]; Y = T["mask"][te].numpy()
        vids = volume_ids(a.task, a.vae, tgt, te.numpy())
        vids = vids if vids is not None else T["groups"][te.numpy()]
        Xraw = T["img"][te]
        add("raw", 0, "img", tgt, Xraw, Y, vids)
        add("hist", 0, "img", tgt, quantile_match(Xraw.float(), vids, ref), Y, vids)
        for f in sorted(glob.glob(f"{base}/*/s*/harmonized_{tgt}.pt")):
            method, seed = f.split("/")[-3], int(f.split("/")[-2][1:])
            if "smoke" in method or "test" in method: continue
            H = torch.load(f, weights_only=False)
            ok = len(H["img"]) == len(Y) and np.array_equal(np.asarray(H["mask"]), Y) and \
                 ("groups" not in H or np.array_equal(np.asarray(H["groups"]).astype(str), T["groups"][te.numpy()].astype(str)))
            if not ok: sys.exit(f"ALIGNMENT ERROR: {f} does not match the current {tgt} test set (masks/groups/order)")
            add(method, seed, "img", tgt, H["img"], Y, vids)
            if "img_R" in H and method == "sbcfm": add(method, seed, "img_R", tgt, H["img_R"], Y, vids)

    pd.concat(vrows).to_csv(f"{base}/seg_volumes.csv", index=False)       # includes unlabeled volumes (flagged)
    df = pd.DataFrame(rows); df.to_csv(f"{base}/seg_eval.csv", index=False)
    tg = df[df.domain != src]
    summ = (tg.groupby(["method", "variant", "seed"])[["dice", "hd95", "miss_rate", "fp_rate", "n_classvol_fail", "n_unlabeled"]].mean()        # mean over targets
              .groupby(["method", "variant"]).agg(["mean", "std"]).round(4))          # mean/std over seeds
    print("\n=== mean over target domains (std over seeds) ===\n", summ.to_string())
    print("\nin-domain:", df[df.method == "in-domain"][["dice", "hd95", "miss_rate"]].round(4).to_dict("records"))
    print(f"saved {base}/seg_eval.csv")
