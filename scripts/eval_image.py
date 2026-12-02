#!/usr/bin/env python
"""
Harmonization metric suite (all computed metrics are saved to CSV; the paper table shows a subset):
  1 appearance : KID (x1e3, unbiased, primary) + FID   [Inception-v3 pool features, torchvision ImageNet weights]
  2 contrast   : tissue-intensity W1 (same tissue across scanners); brain: tissue-mean error + contrast-gap closure
  3 structure  : input-output NMI = (H(X)+H(Y))/H(X,Y) inside the body/brain; NMI(x,x)=2 (auxiliary dependence metric)
  4 downstream : Dice, HD95 (2D, physical units), miss rate, volume failures (from seg_eval.csv);
                 legacy Dice gap closure kept in the CSV only (ill-conditioned when the raw gap is small)
  secondary    : brain full + low-pass (Gaussian sigma=2 vox) PSNR/SSIM vs 7T

  python -u eval_image.py --task prostate --gpu 0
  python -u eval_image.py --task cardiac  --gpu 0
  python -u eval_image.py --task brain    --gpu 0
Output: results/flux/<task>/image_eval.csv and image_summary.csv (+ printed table)
"""
import argparse, glob, os, sys
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from scipy import linalg
from scipy.ndimage import gaussian_filter
from scipy.stats import wasserstein_distance
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_chasm import load_2d, SRC, RES, DATA
import preprocess_encode as pe

SKIP = ("smoke", "test", "f0sig")
TISSUE = {"prostate": {"gland": [1]}, "cardiac": {"LV": [1], "MYO": [2], "RV": [3]},
          "brain": {"GM": [3, 42], "WM": [2, 41], "CSF": [4, 43, 24]}}


# ------------------------------------------------------------------ features / distances
class Feat:
    def __init__(s, dev):
        from torchvision.models import inception_v3, Inception_V3_Weights
        m = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1); m.fc = torch.nn.Identity()
        s.m, s.dev = m.eval().to(dev), dev
        s.mu = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        s.sd = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    @torch.no_grad()
    def __call__(s, x, bs=64):
        out = []
        for b in range(0, len(x), bs):
            xb = torch.as_tensor(x[b:b + bs]).float().to(s.dev)[:, None].repeat(1, 3, 1, 1)
            xb = F.interpolate(xb, size=(299, 299), mode="bilinear", align_corners=False)
            out.append(s.m((xb - s.mu) / s.sd).float().cpu())
        return torch.cat(out).double().numpy()


def fid(f1, f2):
    m1, m2 = f1.mean(0), f2.mean(0); C1, C2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    cs, _ = linalg.sqrtm(C1 @ C2, disp=False)
    return float(((m1 - m2) ** 2).sum() + np.trace(C1 + C2 - 2 * cs.real))


def kid(f1, f2, n_sub=100, size=100, seed=0):
    rng = np.random.RandomState(seed); d = f1.shape[1]; m = min(size, len(f1), len(f2)); v = []
    for _ in range(n_sub):
        x, y = f1[rng.choice(len(f1), m, False)], f2[rng.choice(len(f2), m, False)]
        kxx, kyy, kxy = (x @ x.T / d + 1) ** 3, (y @ y.T / d + 1) ** 3, (x @ y.T / d + 1) ** 3
        v.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())
    return 1e3 * float(np.mean(v))


def w1(a, b, n=20000, seed=0):
    if len(a) == 0 or len(b) == 0: return np.nan
    r = np.random.RandomState(seed)
    a = a[r.choice(len(a), min(n, len(a)), False)]; b = b[r.choice(len(b), min(n, len(b)), False)]
    return float(wasserstein_distance(a, b))


def nmi(a, b, m, bins=64):
    h, _, _ = np.histogram2d(a[m], b[m], bins=bins, range=[[0, 1], [0, 1]]); p = h / h.sum()
    H = lambda q: -np.sum(q[q > 0] * np.log(q[q > 0]))
    return float((H(p.sum(1)) + H(p.sum(0))) / H(p))


def method_files(base, key):
    for f in sorted(glob.glob(f"{base}/*/s*/harmonized_{key}.pt")):
        meth, seed = f.split("/")[-3], int(f.split("/")[-2][1:])
        if not any(k in meth for k in SKIP): yield meth, seed, f


# ------------------------------------------------------------------ prostate / cardiac
def run_2d(a, dev, fe):
    from eval_seg import volume_ids, quantile_match
    base = f"{RES}/{a.vae}/{a.task}"; D = load_2d(a.task, a.vae); src = SRC[a.task]; S = D[src]
    Xs, Ms = S["img"][S["test"]].float().numpy(), S["mask"][S["test"]].numpy()
    fs = fe(Xs); ref = S["img"][~S["test"]].float().numpy(); ref = ref[ref > 0.02][::50]
    rows = []
    for tgt in [k for k in D if k != src]:
        T = D[tgt]; te = T["test"]; Xin = T["img"][te].float(); Mt = T["mask"][te].numpy()
        vids = volume_ids(a.task, a.vae, tgt, te.numpy()); vids = vids if vids is not None else T["groups"][te.numpy()]
        body = Xin.numpy() > 0.02
        variants = [("raw", 0, "img", Xin.numpy()), ("hist", 0, "img", quantile_match(Xin, vids, ref).numpy())]
        for meth, seed, f in method_files(base, tgt):
            H = torch.load(f, weights_only=False)
            if len(H["img"]) != len(Mt) or not np.array_equal(np.asarray(H["mask"]), Mt):
                sys.exit(f"ALIGNMENT ERROR: {f} does not match the current {tgt} test set")
            variants.append((meth, seed, "img", H["img"].float().numpy()))
            if "img_R" in H and meth == "sbcfm": variants.append((meth, seed, "img_R", H["img_R"].float().numpy()))
        for meth, seed, var, X in variants:
            fx = fe(X); r = dict(method=meth, seed=seed, variant=var, domain=tgt, kid=kid(fx, fs), fid=fid(fx, fs),
                                 nmi=nmi(Xin.numpy(), X, body))
            ws = {k: w1(X[np.isin(Mt, c)], Xs[np.isin(Ms, c)]) for k, c in TISSUE[a.task].items()}
            r.update({f"w1_{k}": v for k, v in ws.items()}); r["w1"] = float(np.nanmean(list(ws.values())))
            rows.append(r)
            print(f"  {tgt:8s} {meth:10s} s{seed} {var:6s} KID {r['kid']:7.2f}  FID {r['fid']:7.1f}  W1 {r['w1']:.4f}  NMI {r['nmi']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    sp = f"{base}/seg_eval.csv"
    if os.path.exists(sp):                                                     # Dice gap closure
        sg = pd.read_csv(sp)
        if sg.duplicated(["method", "seed", "variant", "domain"]).any(): sys.exit(f"duplicate keys in {sp}")
        ind = sg[sg.method == "in-domain"].dice.mean()
        raw = sg[sg.method == "raw"].set_index("domain").dice
        sg = sg[sg.method != "in-domain"].copy()
        sg["gap_closure"] = (sg.dice - sg.domain.map(raw)) / (ind - sg.domain.map(raw))
        df = df.merge(sg[["method", "seed", "variant", "domain", "dice", "hd95", "miss_rate", "fp_rate", "n_classvol_fail", "n_unlabeled", "gap_closure"]],
                      on=["method", "seed", "variant", "domain"], how="left")
    return df, ["kid", "fid", "w1", "nmi"] + (["dice", "hd95", "miss_rate", "fp_rate", "n_classvol_fail", "n_unlabeled", "gap_closure"] if "dice" in df else [])


# ------------------------------------------------------------------ brain
def brain_labels(sub, slices):
    from monai import transforms as T
    out = {}
    for fld in ("3T", "7T"):
        for sesd in sorted(glob.glob(f"{pe.BR}/Aligned/{sub}/ses-*")):
            if pe.session_field(sub, os.path.basename(sesd)) != fld: continue
            aseg = glob.glob(f"{sesd}/anat/aseg.nii*")[0]
            tf = T.Compose([T.LoadImage(image_only=True), T.EnsureChannelFirst(), T.Orientation(axcodes="RAS"),
                            T.Spacing(pixdim=(1, 1, 1), mode="nearest")])
            out[fld] = np.rint(tf(aseg)[0].numpy()).astype(np.int32)
    c = np.round(np.argwhere(out["3T"] > 0).mean(0)).astype(int)              # same crop as preprocess_encode
    L = pe.center_fit(out["7T"], (192, 224, 160), c)
    return np.stack([L[:, :, k] for k in slices])


def run_brain(a, dev, fe):
    base = f"{RES}/{a.vae}/brain"; subs = sorted(os.path.basename(p)[:-3] for p in glob.glob(f"{DATA}/latents/{a.vae}/brain/sub-*.pt"))
    rows, feats7, featsV = [], [], {}
    lp = lambda X: np.stack([gaussian_filter(x, 2.0) for x in X])
    for s in subs:
        b = torch.load(f"{DATA}/latents/{a.vae}/brain/{s}.pt", weights_only=False)
        X3, X7, M = b["img3"].float().numpy(), b["img7"].float().numpy(), b["mask"].numpy()
        L = brain_labels(s, b["slices"]); X7lp = lp(X7)
        mu7 = {k: X7[np.isin(L, c)].mean() for k, c in TISSUE["brain"].items()}
        cr = lambda mu: (mu["WM"] - mu["GM"]) / (mu["WM"] + mu["GM"] + 1e-8)
        feats7.append(fe(X7[::2]))
        variants = [("input3T", 0, "img", X3)]
        for meth, seed, f in method_files(base, s):
            H = torch.load(f, weights_only=False); variants.append((meth, seed, "img", H["img"].float().numpy()))
            if "img_R" in H and meth in ("sbcfm", "sdedit", "mse", "sbstyle"):
                variants.append((meth, seed, "img_R", H["img_R"].float().numpy()))
        err_in = None
        for meth, seed, var, X in variants:
            mu = {k: X[np.isin(L, c)].mean() for k, c in TISSUE["brain"].items()}
            err = float(np.mean([abs(mu[k] - mu7[k]) for k in mu]))
            if meth == "input3T": err_in = err
            r = dict(method=meth, seed=seed, variant=var, subject=s, tissue_err=err,
                     contrast_gap_closure=(err_in - err) / err_in if err_in else np.nan,
                     cr_err=abs(cr(mu) - cr(mu7)),
                     w1=float(np.nanmean([w1(X[np.isin(L, c)], X7[np.isin(L, c)]) for c in TISSUE["brain"].values()])),
                     nmi=nmi(X3, X, M), psnr=pe.psnr(X, X7, M), ssim=pe.mean_ssim(X, X7, 4),
                     psnr_lp=pe.psnr(lp(X), X7lp, M), ssim_lp=pe.mean_ssim(lp(X), X7lp, 4))
            rows.append(r); featsV.setdefault((meth, seed, var), []).append(fe(X[::2]))
            print(f"  {s} {meth:10s} s{seed} tissue_err {err:.4f} gap_closed {r['contrast_gap_closure']:+.2f} "
                  f"W1 {r['w1']:.4f} NMI {r['nmi']:.3f} PSNR {r['psnr']:.2f} LP {r['psnr_lp']:.2f}", flush=True)
    df = pd.DataFrame(rows); f7 = np.concatenate(feats7)
    kd = {k: (kid(np.concatenate(v), f7), fid(np.concatenate(v), f7)) for k, v in featsV.items() if len(v) == len(subs)}
    df["kid"] = [kd.get((m, s, v), (np.nan, np.nan))[0] for m, s, v in zip(df.method, df.seed, df.variant)]
    df["fid"] = [kd.get((m, s, v), (np.nan, np.nan))[1] for m, s, v in zip(df.method, df.seed, df.variant)]
    return df, ["kid", "fid", "tissue_err", "contrast_gap_closure", "cr_err", "w1", "nmi", "psnr_lp", "ssim_lp", "psnr", "ssim"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["brain", "prostate", "cardiac"], required=True)
    ap.add_argument("--vae", default="flux"); ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args(); dev = torch.device(f"cuda:{a.gpu}"); fe = Feat(dev)
    df, cols = run_brain(a, dev, fe) if a.task == "brain" else run_2d(a, dev, fe)
    base = f"{RES}/{a.vae}/{a.task}"; df.to_csv(f"{base}/image_eval.csv", index=False)
    g = df.groupby(["method", "variant", "seed"])[cols].mean().groupby(["method", "variant"])
    summ = g.mean().round(4).join(g.std().round(4).add_suffix("_sd")).join(g.size().rename("n_seeds"))
    summ.to_csv(f"{base}/image_summary.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print("\n=== mean over domains/subjects, then over seeds (sd = across seeds) ===\n", summ[cols + ["n_seeds"]].to_string())
    print(f"saved {base}/image_eval.csv, image_summary.csv")
