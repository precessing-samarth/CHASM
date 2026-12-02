#!/usr/bin/env python
"""
E2: source-only 2D U-Net segmenter (prostate: RUNMC, cardiac: SIEMENS).
Trains on the SOURCE train split only (same split as train_chasm.py), 15% of train cases for validation.
No intensity augmentation (so any cross-domain gain comes from harmonization, not from augmentation).

  python -u train_seg.py --task prostate --gpu 0
  python -u train_seg.py --task cardiac  --gpu 0
Output: results/<vae>/<task>/seg/unet_s<seed>.pt  (+ log)
"""
import argparse, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_chasm import load_2d, split_test, SRC, RES

NCLS = {"prostate": 2, "cardiac": 4}


def build_unet(ncls):
    from monai.networks.nets import UNet
    return UNet(spatial_dims=2, in_channels=1, out_channels=ncls, channels=(32, 64, 128, 256, 512),
                strides=(2, 2, 2, 2), num_res_units=2, norm="instance", dropout=0.1)


def dice_per_class(pred, gt, ncls):
    d = []
    for c in range(1, ncls):
        p, g = pred == c, gt == c
        s = p.sum() + g.sum()
        d.append(np.nan if s == 0 else 2.0 * (p & g).sum() / s)
    return d


@torch.no_grad()
def predict(net, x, dev, bs=32):
    """x: (N,H,W) float in [0,1] -> labels (N,H,W) uint8."""
    out = []
    for b in range(0, len(x), bs):
        xb = x[b:b + bs].float()[:, None].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo = net(xb) + net(xb.flip(-1)).flip(-1)                    # flip TTA
        out.append(lo.argmax(1).to(torch.uint8).cpu())
    return torch.cat(out)


def augment(x, y):
    """x: (B,1,H,W), y: (B,H,W) long. Geometric only."""
    if torch.rand(1) < 0.5: x, y = x.flip(-1), y.flip(-1)
    if torch.rand(1) < 0.5: x, y = x.flip(-2), y.flip(-2)
    B = x.shape[0]
    ang = (torch.rand(B, device=x.device) - 0.5) * (np.pi / 6)            # +-15 deg
    sc = 1 + (torch.rand(B, device=x.device) - 0.5) * 0.2                # +-10 %
    th = torch.zeros(B, 2, 3, device=x.device)
    th[:, 0, 0], th[:, 0, 1] = torch.cos(ang) / sc, -torch.sin(ang) / sc
    th[:, 1, 0], th[:, 1, 1] = torch.sin(ang) / sc, torch.cos(ang) / sc
    g = F.affine_grid(th, x.shape, align_corners=False)
    x = F.grid_sample(x, g, mode="bilinear", align_corners=False)
    y = F.grid_sample(y[:, None].float(), g, mode="nearest", align_corners=False)[:, 0].long()
    return x, y


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["prostate", "cardiac"], required=True)
    ap.add_argument("--vae", default="flux"); ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--iters", type=int, default=8000)
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device(f"cuda:{a.gpu}"); nc = NCLS[a.task]
    out = f"{RES}/{a.vae}/{a.task}/seg"; os.makedirs(out, exist_ok=True)

    S = load_2d(a.task, a.vae)[SRC[a.task]]
    tr = ~S["test"].numpy(); groups = S["groups"]
    va = np.zeros_like(tr)
    va[tr] = split_test(list(groups[tr]), frac=0.15, seed=1)              # validation cases inside train
    tr = tr & ~va
    X, Y = S["img"].float(), S["mask"].long(); trt, vat = torch.from_numpy(tr), torch.from_numpy(va)
    Xtr, Ytr, Xva, Yva = X[trt].to(dev), Y[trt].to(dev), X[vat], Y[vat].numpy()
    fg = (Ytr.flatten(1).amax(1) > 0).nonzero()[:, 0]; allidx = torch.arange(len(Xtr), device=dev)
    print(f"source {SRC[a.task]}: train {len(Xtr)} slices ({len(fg)} with fg), val {len(Xva)} slices "
          f"({len(set(groups[va]))} cases)")

    from monai.losses import DiceCELoss
    net = build_unet(nc).to(dev)
    lossf = DiceCELoss(to_onehot_y=True, softmax=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.iters, pct_start=0.05)
    best, t0 = -1, time.time()
    for it in range(1, a.iters + 1):
        net.train()
        k = a.bs // 2                                                    # half the batch with foreground
        idx = torch.cat([fg[torch.randint(len(fg), (k,), device=dev)], allidx[torch.randint(len(allidx), (a.bs - k,), device=dev)]])
        x, y = augment(Xtr[idx][:, None], Ytr[idx])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = lossf(net(x).float(), y[:, None])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
        if it % 500 == 0 or it == a.iters:
            net.eval(); P = predict(net, Xva, dev).numpy()
            dv = np.nanmean([np.nanmean(dice_per_class(P[groups[va] == g], Yva[groups[va] == g], nc))
                             for g in sorted(set(groups[va]))])
            tag = ""
            if dv > best:
                best = dv; torch.save(net.state_dict(), f"{out}/unet_s{a.seed}.pt"); tag = "  *saved"
            print(f"  it {it}/{a.iters} loss {loss.item():.4f} val Dice {dv:.4f}  {time.time()-t0:.0f}s{tag}", flush=True)
    print(f"best val Dice {best:.4f}  -> {out}/unet_s{a.seed}.pt")
