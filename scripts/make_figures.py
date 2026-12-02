#!/usr/bin/env python
"""
Paper figures (PDF + PNG) from saved results. Case selection is a fixed rule (no cherry-picking):
  2D: the target test volume with MEDIAN organ size (cardiac: ED phase), slice with the largest organ area;
      reference = same rule on the source-site test split.
  brain: the test subject with MEDIAN raw 3T-vs-7T PSNR, middle slice.
Figures:
  fig_qual.pdf    rows: brain / prostate / cardiac; cols: input, latent ComBat, CycleGAN, latent flow editing, CHASM, CHASM-S, reference (different subject for 2D)
  fig_bridge.pdf  decoded bridge states z_t, t = 0 .. 1 (brain + prostate), for Fig. 1
  fig_tradeoff.pdf  KID (appearance) vs input-output NMI (auxiliary structural dependence), one panel per dataset
  python -u make_figures.py --gpu 0 [--rot 1] [--prostate_tgt BMC] [--cardiac_tgt GE]
"""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_chasm import load_2d, load_brain, Norm, Drift, SRC, RES, DATA
import preprocess_encode as pe
from eval_seg import volume_ids

V = "flux"; FIG = f"{RES}/figures"; os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.titlesize": 7})
COLS = [("input", "Input"), ("combat", "Latent ComBat"), ("cyclegan", "CycleGAN"), ("sdedit", "Flow edit."),
        ("sbcfm", "CHASM"), ("sbstyle", "CHASM-S"), ("ref", "Reference")]


def hfile(task, m, key):
    p = f"{RES}/{V}/{task}/{m}/s0/harmonized_{key}.pt"
    return torch.load(p, weights_only=False) if os.path.exists(p) else None


def pick(task, D, dom):
    T = D[dom]; te = T["test"].numpy()
    vids = volume_ids(task, V, dom, te); vids = vids if vids is not None else T["groups"][te]
    M = T["mask"][T["test"]].numpy() > 0
    vols = sorted(set(vids))
    if task == "cardiac": vols = [v for v in vols if str(v).endswith("_ED")] or vols
    vols = sorted(vols, key=lambda v: M[vids == v].sum()); v = vols[len(vols) // 2]
    idx = np.where(vids == v)[0]
    return int(idx[np.argmax(M[idx].reshape(len(idx), -1).sum(1))]), v


def crop(x, m, half):
    if half is None or not m.any(): return x
    c = np.round(np.argwhere(m).mean(0)).astype(int)
    c = [int(np.clip(c[i], half, x.shape[i] - half)) for i in range(2)]
    return x[c[0] - half:c[0] + half, c[1] - half:c[1] + half]


def row_2d(task, tgt, D, half):
    src = SRC[task]; T, S = D[tgt], D[src]
    k, vol = pick(task, D, tgt); ks, _ = pick(task, D, src)
    m = T["mask"][T["test"]].numpy()[k] > 0; ms = S["mask"][S["test"]].numpy()[ks] > 0
    out = {"input": crop(T["img"][T["test"]].float().numpy()[k], m, half),
           "ref": crop(S["img"][S["test"]].float().numpy()[ks], ms, half)}
    for mm in ("combat", "cyclegan", "sdedit", "sbcfm", "sbstyle"):
        H = hfile(task, mm, tgt)
        if H is not None: out[mm] = crop(H["img"].float().numpy()[k], m, half)
    return out, f"{task.capitalize()}\n{tgt}$\\to${src}", k


def row_brain():
    B = load_brain(V); ident = json.load(open(f"{RES}/{V}/brain/identity/s0/metrics.json"))
    ident = sorted(ident, key=lambda r: r["psnr_input3T"]); s = ident[len(ident) // 2]["subject"]
    b = B[s]; k = len(b["slices"]) // 2
    out = {"input": b["img3"].float().numpy()[k], "ref": b["img7"].float().numpy()[k]}
    for mm in ("combat", "cyclegan", "sdedit", "sbcfm", "sbstyle"):
        H = hfile("brain", mm, s)
        if H is not None: out[mm] = H["img"].float().numpy()[k]
    return out, f"Brain ({s})\n3T$\\to$7T", s, k


def fig_qual(rows, rot):
    n, c = len(rows), len(COLS)
    f, ax = plt.subplots(n, c, figsize=(7.16, 1.05 * n + 0.15), gridspec_kw=dict(wspace=0.02, hspace=0.04))
    ax = np.atleast_2d(ax)
    for i, (imgs, label) in enumerate(rows):
        for j, (key, title) in enumerate(COLS):
            a = ax[i, j]; a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values(): sp.set_visible(False)
            if key in imgs: a.imshow(np.rot90(imgs[key], rot), cmap="gray", vmin=0, vmax=1, interpolation="none")
            else: a.text(0.5, 0.5, "n/a", ha="center", va="center", transform=a.transAxes, color="0.5")
            if i == 0: a.set_title(title, fontweight="bold" if "CHASM" in title else "normal")
            if j == 0: a.set_ylabel(label, fontsize=6.5, linespacing=1.1)
    for ext in ("pdf", "png"): f.savefig(f"{FIG}/fig_qual.{ext}", dpi=300, bbox_inches="tight")
    print(f"saved {FIG}/fig_qual.pdf")


@torch.no_grad()
def trajectory(net, x, nfe=20, keep=(0, 5, 10, 15, 20)):
    zs, dt = [x.clone()], 1.0 / nfe
    for k in range(nfe):
        t = torch.full((x.shape[0],), k * dt, device=x.device)
        with torch.autocast("cuda", dtype=torch.bfloat16): v = net(x, t)
        x = x + dt * v.float()
        if k + 1 in keep: zs.append(x.clone())
    return zs


def load_drift(path, dev):
    net = Drift(16, 2, (64, 128, 256)).to(dev); net.load_state_dict(torch.load(path, map_location=dev)); return net.eval()


def fig_bridge(dev, D2, ptgt, brain_s, brain_k, rot):
    vae = pe.load_2d_vae(V, dev); rows = []
    B = load_brain(V); subs = sorted(B); folds = np.array_split(np.array(subs), 5)
    fi = [i for i, f in enumerate(folds) if brain_s in f][0]; train = [s for s in subs if s not in folds[fi]]
    N = Norm(torch.cat([B[s]["z3"].float() for s in train]), torch.cat([B[s]["z7"].float() for s in train]))
    p = f"{RES}/{V}/brain/sbcfm/s0/drift_fold{fi}.pt"
    if os.path.exists(p):
        zs = trajectory(load_drift(p, dev), N.f(B[brain_s]["z3"].float()[brain_k:brain_k + 1]).to(dev))
        rows.append(("brain 3T$\\to$7T", [pe.decode(vae, N.b(z).cpu(), dev)[0].numpy() for z in zs], None))
    if not rows: print("no drift checkpoints found; skip fig_bridge"); return
    f, ax = plt.subplots(len(rows), 5, figsize=(3.5, 0.85 * len(rows) + 0.15), gridspec_kw=dict(wspace=0.02, hspace=0.04))
    ax = np.atleast_2d(ax)
    for i, (lab, ims, m) in enumerate(rows):
        for j, im in enumerate(ims):
            a = ax[i, j]; a.imshow(np.rot90(crop(im, m, 96) if m is not None else im, rot), cmap="gray", vmin=0, vmax=1)
            a.set_xticks([]); a.set_yticks([]); [sp.set_visible(False) for sp in a.spines.values()]
            if i == 0: a.set_title(f"$t={j / 4:.2f}$")
            if j == 0: a.set_ylabel(lab, fontsize=6)
    for ext in ("pdf", "png"): f.savefig(f"{FIG}/fig_bridge.{ext}", dpi=300, bbox_inches="tight")
    print(f"saved {FIG}/fig_bridge.pdf")


def fig_tradeoff():
    sty = {("raw", "img"): ("No harm.", "x", "0.3"), ("input3T", "img"): ("No harm.", "x", "0.3"),
           ("hist", "img"): ("Hist.", "v", "C7"), ("gaussot", "img"): ("Gauss. OT", "<", "C5"),
           ("combat", "img"): ("ComBat", "s", "C1"), ("cyclegan", "img"): ("CycleGAN", "D", "C2"),
           ("sdedit", "img"): ("Latent flow editing", "^", "C4"), ("mse", "img"): ("CHASM-MSE", "P", "C8"),
           ("styleaff", "img"): ("Style: affine", "h", "C9"),
           ("sbcfm", "img"): ("CHASM", "*", "C3"), ("sbstyle", "img"): ("CHASM-S", "o", "C0")}
    f, ax = plt.subplots(1, 3, figsize=(7.16, 1.7)); handles = {}
    for a, (t, name) in zip(ax, (("prostate", "Prostate"), ("cardiac", "Cardiac"), ("brain", r"Brain 3T$\to$7T"))):
        p = f"{RES}/{V}/{t}/image_summary.csv"
        if not os.path.exists(p): a.set_title(name + " (missing)"); continue
        d = pd.read_csv(p, index_col=[0, 1])
        for key, (lab, mk, col) in sty.items():
            if key not in d.index or (key[0] == "mse" and t != "brain"): continue
            r = d.loc[key]
            h = a.errorbar(r["nmi"], r["kid"], yerr=r.get("kid_sd", np.nan) if r.get("n_seeds", 1) > 1 else None,
                           fmt=mk, color=col, ms=6 if "CHASM" in lab else 4.5, capsize=1.5, lw=0.8)
            handles[lab] = h
        a.set_title(name); a.set_xlabel(r"input--output NMI $\rightarrow$"); a.grid(alpha=0.3, lw=0.4); a.set_yscale("log")
    ax[0].set_ylabel(r"KID$\times10^3$ (appearance) $\downarrow$")
    f.legend(handles.values(), handles.keys(), loc="lower center", ncol=(len(handles) + 1) // 2, frameon=False, bbox_to_anchor=(0.5, -0.2), fontsize=6.5)
    f.tight_layout()
    for ext in ("pdf", "png"): f.savefig(f"{FIG}/fig_tradeoff.{ext}", dpi=300, bbox_inches="tight")
    print(f"saved {FIG}/fig_tradeoff.pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--rot", type=int, default=1)
    ap.add_argument("--prostate_tgt", default="BMC"); ap.add_argument("--cardiac_tgt", default="GE")
    a = ap.parse_args(); dev = torch.device(f"cuda:{a.gpu}")
    Dp, Dc = load_2d("prostate", V), load_2d("cardiac", V)
    rb, lb, s, k = row_brain()
    rp, lp, _ = row_2d("prostate", a.prostate_tgt, Dp, 96)
    rc, lc, _ = row_2d("cardiac", a.cardiac_tgt, Dc, 64)
    fig_qual([(rb, lb), (rp, lp), (rc, lc)], a.rot)
    fig_bridge(dev, Dp, a.prostate_tgt, s, k, a.rot)
    fig_tradeoff()
