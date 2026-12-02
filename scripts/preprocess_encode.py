#!/usr/bin/env python
"""
CHASM v2: preprocess + encode with a frozen 2D KL autoencoder (default FLUX.1-schnell VAE, 16 ch, f8),
and run E0 (reconstruction ceiling).

  brain:    UNC paired 3T/7T T1w (Aligned/), RAS 1 mm, 192x224 axial slices, same crop for 3T and 7T
  prostate: 6-site T2w (+ masks), 384x384 axial slices
  cardiac:  M&Ms-2 short-axis ED/ES (+ masks), 1.25 mm, 256x256

Usage (tmux, one GPU each):
  python -u preprocess_encode.py --task brain    --gpu 1
  python -u preprocess_encode.py --task prostate --gpu 1
  python -u preprocess_encode.py --task cardiac  --gpu 1
Outputs: DATA/latents/<vae>/<task>/*.pt ,  DATA/latents/<vae>/e0_<task>.csv
"""
import argparse, glob, json, os, re, csv
import numpy as np, torch, nibabel as nib
from skimage.metrics import structural_similarity as ssim

DATA = os.environ.get("CHASM_DATA", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")))
BR = f"{DATA}/brain3t7t/23706033_UNC_Paired_3T-7T_Dataset/dataset"
EXCL = re.compile(r"aseg|aparc|mask|seg|brain|label", re.I)
VAES = {"flux": f"{DATA}/weights/flux_schnell/vae", "sd": f"{DATA}/weights/sd-vae-ft-mse"}


# ------------------------------------------------------------------ utils
def psnr(a, b, m=None, rng=1.0):
    if m is not None: a, b = a[m], b[m]
    return float(10 * np.log10(rng ** 2 / max(np.mean((a - b) ** 2), 1e-12)))


def pct_norm(x, m=None, lo=0.5, hi=99.5):
    v = x[m] if m is not None and m.any() else x[x > 0] if (x > 0).any() else x
    a, b = np.percentile(v, [lo, hi])
    return np.clip((x - a) / (b - a + 1e-8), 0, 1).astype(np.float32)


def mean_ssim(X, R, step=1):
    return float(np.mean([ssim(a, b, data_range=1.0) for a, b in zip(X[::step], R[::step])]))


def load_2d_vae(name, dev):
    from diffusers import AutoencoderKL
    return AutoencoderKL.from_pretrained(VAES[name]).to(dev).eval()


@torch.no_grad()
def encode(vae, x, dev, bs=8):
    """x: (N,1,H,W) in [0,1] -> latent mean (N,C,h,w), fp32 cpu."""
    Z = []
    for b in range(0, len(x), bs):
        Z.append(vae.encode((x[b:b + bs].to(dev) * 2 - 1).repeat(1, 3, 1, 1)).latent_dist.mean.float().cpu())
    return torch.cat(Z)


@torch.no_grad()
def decode(vae, z, dev, bs=8):
    """latent (N,C,h,w) -> images (N,H,W) in [0,1], fp32 cpu."""
    R = []
    for b in range(0, len(z), bs):
        r = vae.decode(z[b:b + bs].to(dev).float()).sample.mean(1)
        R.append(((r + 1) / 2).clamp(0, 1).float().cpu())
    return torch.cat(R)


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(f"saved {path}")


# ------------------------------------------------------------------ brain (2D paired slices)
def session_field(sub, ses):
    for j in glob.glob(f"{BR}/Nifti/{sub}/{ses}/anat/*T1w*.json"):
        f = json.load(open(j)).get("MagneticFieldStrength")
        if f: return f"{round(float(f))}T"
    return None


def pick_t1(anat_dir):
    c = [p for p in glob.glob(f"{anat_dir}/*.nii*") if "T1w" in os.path.basename(p) and not EXCL.search(os.path.basename(p))]
    if not c: return None
    c.sort(key=lambda p: ("aligned" not in p.lower(), len(p)))
    return c[0]


def load_ras_1mm(sub, field):
    from monai import transforms as T
    for sesd in sorted(glob.glob(f"{BR}/Aligned/{sub}/ses-*")):
        if session_field(sub, os.path.basename(sesd)) != field: continue
        anat = f"{sesd}/anat"; t1 = pick_t1(anat); aseg = glob.glob(f"{anat}/aseg.nii*")[0]
        tf = T.Compose([T.LoadImaged(["i", "s"]), T.EnsureChannelFirstd(["i", "s"]),
                        T.Orientationd(["i", "s"], axcodes="RAS"),
                        T.Spacingd(["i", "s"], pixdim=(1, 1, 1), mode=("bilinear", "nearest"))])
        d = tf({"i": t1, "s": aseg})
        return d["i"][0].numpy().astype(np.float32), d["s"][0].numpy() > 0, t1
    raise FileNotFoundError(sub, field)


def center_fit(x, shape, c):
    out = np.zeros(shape, x.dtype); src, dst = [], []
    for ax, n in enumerate(shape):
        lo = c[ax] - n // 2; s0, s1 = max(lo, 0), min(lo + n, x.shape[ax]); d0 = s0 - lo
        src.append(slice(s0, s1)); dst.append(slice(d0, d0 + (s1 - s0)))
    out[tuple(dst)] = x[tuple(src)]; return out


def brain(args, dev, vae, out):
    roi = (192, 224, 160); rows = []
    subs = sorted(os.path.basename(p) for p in glob.glob(f"{BR}/Aligned/sub-*"))
    for sub in subs:
        r3, m3, p3 = load_ras_1mm(sub, "3T"); r7, m7, p7 = load_ras_1mm(sub, "7T")
        c = np.round(np.argwhere(m3).mean(0)).astype(int)                 # same crop for both fields
        m3, m7 = center_fit(m3, roi, c), center_fit(m7, roi, c)
        x3, x7 = pct_norm(center_fit(r3, roi, c), m3), pct_norm(center_fit(r7, roi, c), m7)
        m = m3 | m7
        ks = [k for k in range(roi[2]) if m[:, :, k].sum() > 500]
        X3 = torch.from_numpy(np.stack([x3[:, :, k] for k in ks]))[:, None]
        X7 = torch.from_numpy(np.stack([x7[:, :, k] for k in ks]))[:, None]
        M = np.stack([m[:, :, k] for k in ks])
        Z3, Z7 = encode(vae, X3, dev), encode(vae, X7, dev)
        R3, R7 = decode(vae, Z3, dev).numpy(), decode(vae, Z7, dev).numpy()
        for fld, X, R in (("3T", X3, R3), ("7T", X7, R7)):
            xs = X[:, 0].numpy()
            rows.append(dict(subject=sub, field=fld, n_slices=len(ks), psnr_brain=round(psnr(xs, R, M), 3),
                             ssim=round(mean_ssim(xs, R, 4), 4)))
            print(f"{sub} {fld}: {len(ks)} slices  E0 PSNR(brain)={rows[-1]['psnr_brain']:.2f} SSIM={rows[-1]['ssim']:.4f}")
        print(f"   input 3T vs 7T: PSNR(brain)={psnr(X3[:,0].numpy(), X7[:,0].numpy(), M):.2f}  z={tuple(Z3.shape[1:])}")
        torch.save(dict(img3=X3[:, 0].half(), img7=X7[:, 0].half(), mask=torch.from_numpy(M),
                        z3=Z3.half(), z7=Z7.half(), slices=ks, subject=sub, src3=p3, src7=p7), f"{out}/{sub}.pt")
    return rows


# ------------------------------------------------------------------ prostate
def prostate(args, dev, vae, out):
    rows = []
    for site in sorted(os.listdir(f"{DATA}/prostate")):
        sd = f"{DATA}/prostate/{site}"
        if not os.path.isdir(sd): continue
        imgs = sorted(p for p in glob.glob(f"{sd}/*.nii*") if "seg" not in os.path.basename(p).lower())
        I, M, C, S = [], [], [], []
        for p in imgs:
            case = re.sub(r"\.nii(\.gz)?$", "", os.path.basename(p))
            segp = (glob.glob(f"{sd}/{case}_[Ss]egmentation.nii*") or [None])[0]
            v = nib.load(p).get_fdata().astype(np.float32)
            if v.ndim == 4: v = v[..., 0]
            g = (nib.load(segp).get_fdata() > 0) if segp else np.zeros_like(v, bool)
            v = pct_norm(v)
            for k in range(v.shape[2]):
                I.append(v[:, :, k]); M.append(g[:, :, k]); C.append(case); S.append(k)
        x = torch.from_numpy(np.stack(I))[:, None]
        Z = encode(vae, x, dev); R = decode(vae, Z, dev).numpy(); xs = x[:, 0].numpy()
        rows.append(dict(site=site, n_vol=len(imgs), n_slices=len(x), psnr=round(psnr(xs, R), 3), ssim=round(mean_ssim(xs, R, 5), 4)))
        print(f"{site}: {len(imgs)} vols {len(x)} slices  E0 PSNR={rows[-1]['psnr']:.2f} SSIM={rows[-1]['ssim']:.4f}  z={tuple(Z.shape[1:])}")
        torch.save(dict(img=x[:, 0].half(), mask=torch.from_numpy(np.stack(M)), z_mu=Z.half(), case=C, slice=S), f"{out}/{site}.pt")
    return rows


# ------------------------------------------------------------------ cardiac
def cardiac(args, dev, vae, out):
    import pandas as pd
    from monai import transforms as T
    root = f"{DATA}/mnms2/MnM2"
    info = pd.read_csv(f"{root}/dataset_information.csv", dtype=str, low_memory=False).dropna(subset=["SUBJECT_CODE", "VENDOR"])
    info["SUBJECT_CODE"] = info["SUBJECT_CODE"].str.zfill(3)
    vmap = {"SIEMENS": "SIEMENS", "Philips Medical Systems": "PHILIPS", "GE MEDICAL SYSTEMS": "GE"}
    tf = T.Compose([T.LoadImaged(["img", "seg"]), T.EnsureChannelFirstd(["img", "seg"]),
                    T.Spacingd(["img", "seg"], pixdim=(1.25, 1.25, -1), mode=("bilinear", "nearest")),
                    T.ResizeWithPadOrCropd(["img", "seg"], spatial_size=(256, 256, -1))])
    rows = []
    for vend, grp in info.groupby(info["VENDOR"].map(vmap)):
        I, M, meta = [], [], []
        for _, r in grp.iterrows():
            sid = r["SUBJECT_CODE"]
            for ph in ("ED", "ES"):
                im = (glob.glob(f"{root}/dataset/{sid}/*SA_{ph}.nii*") or [None])[0]
                gt = (glob.glob(f"{root}/dataset/{sid}/*SA_{ph}_gt.nii*") or [None])[0]
                if not im: continue
                d = tf({"img": im, "seg": gt or im})
                v = pct_norm(d["img"][0].numpy())
                g = d["seg"][0].numpy().astype(np.uint8) if gt else np.zeros(v.shape, np.uint8)
                for k in range(v.shape[2]):
                    I.append(v[:, :, k]); M.append(g[:, :, k])
                    meta.append(dict(subject=sid, phase=ph, slice=k, disease=r["DISEASE"], field=r["FIELD"],
                                     scanner=r["SCANNER"], has_gt=bool(gt)))
        x = torch.from_numpy(np.stack(I))[:, None]
        Z = encode(vae, x, dev); R = decode(vae, Z, dev).numpy(); xs = x[:, 0].numpy()
        rows.append(dict(vendor=vend, n_subj=len(grp), n_slices=len(x), psnr=round(psnr(xs, R), 3), ssim=round(mean_ssim(xs, R, 5), 4)))
        print(f"{vend}: {len(grp)} subj {len(x)} slices  E0 PSNR={rows[-1]['psnr']:.2f} SSIM={rows[-1]['ssim']:.4f}  z={tuple(Z.shape[1:])}")
        torch.save(dict(img=x[:, 0].half(), mask=torch.from_numpy(np.stack(M)), z_mu=Z.half(), meta=meta), f"{out}/{vend}.pt")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["brain", "prostate", "cardiac"], required=True)
    ap.add_argument("--vae", choices=list(VAES), default="flux")
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    dev = torch.device(f"cuda:{a.gpu}")
    out = f"{DATA}/latents/{a.vae}/{a.task}"; os.makedirs(out, exist_ok=True)
    vae = load_2d_vae(a.vae, dev)
    rows = {"brain": brain, "prostate": prostate, "cardiac": cardiac}[a.task](a, dev, vae, out)
    write_csv(rows, f"{DATA}/latents/{a.vae}/e0_{a.task}.csv")
