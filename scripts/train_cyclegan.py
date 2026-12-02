#!/usr/bin/env python
"""
E3 baseline: 2D CycleGAN in image space. All target domains pooled (A) <-> source domain (B).
Train on train splits (same split as train_chasm.py); harmonize each target TEST split with G_AB.
Writes results/<vae>/<task>/cyclegan/s<seed>/harmonized_<tgt>.pt  (same format as CHASM -> eval_seg.py reads it).

  python -u train_cyclegan.py --task prostate --gpu 0
  python -u train_cyclegan.py --task brain --fold 0 --gpu 0      # brain: unpaired 3T<->7T per CV fold (pairing NOT used)
"""
import argparse, itertools, json, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_chasm import load_2d, load_brain, SRC, RES


class ResBlk(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.b = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3), nn.InstanceNorm2d(c), nn.ReLU(True),
                            nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3), nn.InstanceNorm2d(c))
    def forward(s, x): return x + s.b(x)


def gen(ngf=32, nres=6):
    L = [nn.ReflectionPad2d(3), nn.Conv2d(1, ngf, 7), nn.InstanceNorm2d(ngf), nn.ReLU(True)]
    c = ngf
    for _ in range(2): L += [nn.Conv2d(c, 2 * c, 3, 2, 1), nn.InstanceNorm2d(2 * c), nn.ReLU(True)]; c *= 2
    L += [ResBlk(c) for _ in range(nres)]
    for _ in range(2): L += [nn.ConvTranspose2d(c, c // 2, 3, 2, 1, output_padding=1), nn.InstanceNorm2d(c // 2), nn.ReLU(True)]; c //= 2
    L += [nn.ReflectionPad2d(3), nn.Conv2d(c, 1, 7), nn.Tanh()]
    return nn.Sequential(*L)


def disc(ndf=64):
    L, c = [nn.Conv2d(1, ndf, 4, 2, 1), nn.LeakyReLU(0.2, True)], ndf
    for st in (2, 2, 1):
        L += [nn.Conv2d(c, 2 * c, 4, st, 1), nn.InstanceNorm2d(2 * c), nn.LeakyReLU(0.2, True)]; c *= 2
    return nn.Sequential(*L, nn.Conv2d(c, 1, 4, 1, 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["prostate", "cardiac", "brain"], required=True)
    ap.add_argument("--fold", type=int, default=-1)
    ap.add_argument("--vae", default="flux"); ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=4); ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lam_cyc", type=float, default=10.0); ap.add_argument("--lam_id", type=float, default=5.0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    dev = torch.device(f"cuda:{a.gpu}")
    out = f"{RES}/{a.vae}/{a.task}/cyclegan/s{a.seed}"; os.makedirs(out, exist_ok=True)
    json.dump({k: v for k, v in vars(a).items() if k != "fold"}, open(f"{out}/args.json", "w"), indent=1)

    if a.task == "brain":                       # A = 3T training slices, B = 7T training slices (shuffled -> unpaired)
        assert 0 <= a.fold < 5, "--fold 0..4 required for brain"
        B = load_brain(a.vae); subs = sorted(B); test = list(np.array_split(np.array(subs), 5)[a.fold])
        train = [s for s in subs if s not in test]; src = "7T"; tgts = test
        XA = torch.cat([B[s]["img3"].float() for s in train]).to(dev) * 2 - 1
        XB = torch.cat([B[s]["img7"].float() for s in train]).to(dev) * 2 - 1
    else:
        src = SRC[a.task]; D = load_2d(a.task, a.vae); S = D[src]; tgts = [k for k in D if k != src]
        XA = torch.cat([D[t]["img"][~D[t]["test"]] for t in tgts]).float().to(dev) * 2 - 1     # targets pooled
        XB = S["img"][~S["test"]].float().to(dev) * 2 - 1                                       # source
    print(f"A ({'3T fold ' + str(a.fold) if a.task == 'brain' else tgts}): {len(XA)} slices | B ({src}): {len(XB)} slices | size {tuple(XA.shape[1:])}")

    GAB, GBA, DA, DB = gen().to(dev), gen().to(dev), disc().to(dev), disc().to(dev)
    oG = torch.optim.Adam(itertools.chain(GAB.parameters(), GBA.parameters()), a.lr, betas=(0.5, 0.999))
    oD = torch.optim.Adam(itertools.chain(DA.parameters(), DB.parameters()), a.lr, betas=(0.5, 0.999))
    decay = lambda it: 1.0 if it < a.iters // 2 else max(0.0, 2.0 * (1 - it / a.iters))
    sG, sD = torch.optim.lr_scheduler.LambdaLR(oG, decay), torch.optim.lr_scheduler.LambdaLR(oD, decay)
    mse, l1 = nn.MSELoss(), nn.L1Loss()
    t0, hist = time.time(), []
    for it in range(1, a.iters + 1):
        ra = XA[torch.randint(len(XA), (a.bs,), device=dev)][:, None]
        rb = XB[torch.randint(len(XB), (a.bs,), device=dev)][:, None]
        if torch.rand(1) < 0.5: ra, rb = ra.flip(-1), rb.flip(-1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fb, fa = GAB(ra), GBA(rb)
            pb, pa = DB(fb), DA(fa)
            lg = (mse(pb.float(), torch.ones_like(pb.float())) + mse(pa.float(), torch.ones_like(pa.float()))
                  + a.lam_cyc * (l1(GBA(fb).float(), ra) + l1(GAB(fa).float(), rb))
                  + a.lam_id * (l1(GAB(rb).float(), rb) + l1(GBA(ra).float(), ra)))
        oG.zero_grad(set_to_none=True); lg.backward(); oG.step()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ld = 0.5 * sum(mse(Dn(r).float(), torch.ones_like(Dn(r).float())) + mse(Dn(f.detach()).float(), torch.zeros_like(Dn(f.detach()).float()))
                           for Dn, r, f in ((DB, rb, fb), (DA, ra, fa)))
        oD.zero_grad(set_to_none=True); ld.backward(); oD.step(); sG.step(); sD.step()
        hist.append((lg.item(), ld.item()))
        if it % 1000 == 0 or it == 1:
            g, d = np.mean(hist[-1000:], 0)
            print(f"  it {it}/{a.iters}  G {g:.4f}  D {d:.4f}  {time.time()-t0:.0f}s", flush=True)
    torch.save(dict(GAB=GAB.state_dict(), GBA=GBA.state_dict()), f"{out}/cyclegan{'' if a.task != 'brain' else f'_fold{a.fold}'}.pt")
    fit_s = time.time() - t0

    GAB.eval(); rows = []
    for t in tgts:
        if a.task == "brain": X = B[t]["img3"].float()
        else: T = D[t]; te = T["test"]; X = T["img"][te].float()
        outs = []; torch.cuda.synchronize(dev); t1 = time.time()
        with torch.no_grad():
            for b in range(0, len(X), 16):
                y = GAB(X[b:b + 16][:, None].to(dev) * 2 - 1)[:, 0]
                outs.append(((y + 1) / 2).clamp(0, 1).half().cpu())
        torch.cuda.synchronize(dev); ms = 1e3 * (time.time() - t1) / len(X)
        if a.task == "brain": torch.save(dict(img=torch.cat(outs), slices=B[t]["slices"]), f"{out}/harmonized_{t}.pt")
        else: torch.save(dict(img=torch.cat(outs), mask=T["mask"][te], groups=T["groups"][te.numpy()].tolist()), f"{out}/harmonized_{t}.pt")
        rows.append(dict(target=t, source=src, n_test=len(X), fit_s=round(fit_s, 1), transport_ms_per_slice=round(ms, 3)))
        print(f"  {t}->{src}: {len(X)} slices, {ms:.2f} ms/slice")
    json.dump(rows, open(f"{out}/metrics{'' if a.task != 'brain' else f'_fold{a.fold}'}.json", "w"), indent=1)
    print(f"saved {out}")
