#!/usr/bin/env python
"""
CHASM: latent transport + baselines (E1 brain 3T->7T, E2 prostate/cardiac target->source).

Methods (all act on per-channel standardized latents):
  identity  no transport (VAE round trip only)
  meanstd   per-channel mean/std matching
  gaussot   closed-form Gaussian OT map on channel vectors (Monge, Bures)
  combat    reference-batch ComBat with empirical-Bayes shrinkage (per latent feature)
  mse       pilot objective: K-step neural SDE, terminal MSE to (random / paired) target
  sbcfm     SB-inspired conditional flow matching (Brownian-bridge interpolant), exact minibatch-OT or paired coupling
  sbstyle   CHASM-S: Schroedinger bridge on per-sample latent style (channel mean/log-std); structure kept
  sdedit    latent diffusion baseline: noise->target flow prior, SDEdit from t0 (same latents/net)

Usage:
  python train_chasm.py --task brain    --method sbcfm --gpu 1 --seed 0          # all 5 folds
  python train_chasm.py --task prostate --method sbcfm --gpu 1 --seed 0          # all targets -> RUNMC
  python train_chasm.py --task cardiac  --method gaussot --gpu 0
Outputs: $CHASM_RESULTS/<vae>/<task>/<method>/s<seed>/
  metrics.json, loss_<key>.csv, harmonized_<key>.pt (latents + decoded images, test split)
"""
import argparse, copy, glob, json, math, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import ot

DATA = os.environ.get("CHASM_DATA", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")))
RES = os.environ.get("CHASM_RESULTS", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")))
SRC = {"prostate": "RUNMC", "cardiac": "SIEMENS"}
SPLIT_SEED, TEST_FRAC = 0, 0.3


# =============================================================== data
def split_test(groups, strat=None, frac=TEST_FRAC, seed=SPLIT_SEED):
    """Subject/case-level split, optionally stratified. Returns bool mask of test rows."""
    u = sorted(set(groups)); rng = np.random.RandomState(seed)
    s = {g: (strat.get(g, 0) if strat else 0) for g in u}
    test = set()
    for k in sorted(set(s.values()), key=str):
        gs = [g for g in u if s[g] == k]; rng.shuffle(gs)
        test |= set(gs[:max(1, int(round(len(gs) * frac)))])
    return np.array([g in test for g in groups])


def load_2d(task, vae):
    D = {}
    for f in sorted(glob.glob(f"{DATA}/latents/{vae}/{task}/*.pt")):
        name = os.path.basename(f)[:-3]; x = torch.load(f, weights_only=False)
        if task == "prostate":
            groups, strat = list(x["case"]), None
        else:
            groups = [m["subject"] for m in x["meta"]]
            strat = {m["subject"]: m["disease"] for m in x["meta"]}
        te = split_test(groups, strat)
        D[name] = dict(z=x["z_mu"].float(), img=x["img"], mask=x["mask"], groups=np.array(groups), test=torch.from_numpy(te))
    splits = {k: sorted(set(v["groups"][v["test"].numpy()].tolist())) for k, v in D.items()}
    os.makedirs(f"{RES}/{vae}/{task}", exist_ok=True)
    json.dump(splits, open(f"{RES}/{vae}/{task}/splits_test.json", "w"), indent=1)
    return D


def load_brain(vae):
    return {x["subject"]: x for x in (torch.load(f, weights_only=False)
            for f in sorted(glob.glob(f"{DATA}/latents/{vae}/brain/sub-*.pt")))}


class Norm:
    def __init__(self, *zs):
        z = torch.cat(zs); dims = [0] + list(range(2, z.dim()))
        self.m = z.mean(dims, keepdim=True)[0:1]; self.s = z.std(dims, keepdim=True)[0:1] + 1e-6
    def f(self, z): return (z - self.m.to(z.device)) / self.s.to(z.device)
    def b(self, z): return z * self.s.to(z.device) + self.m.to(z.device)


# =============================================================== drift network
def temb(t, dim):
    half = dim // 2
    fr = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = 1000 * t[:, None] * fr[None]
    return torch.cat([a.sin(), a.cos()], 1)


class Block(nn.Module):
    def __init__(s, cin, cout, tdim, nd):
        super().__init__(); C = nn.Conv2d if nd == 2 else nn.Conv3d; s.nd = nd
        s.n1, s.c1 = nn.GroupNorm(8, cin), C(cin, cout, 3, padding=1)
        s.t = nn.Linear(tdim, cout)
        s.n2, s.c2 = nn.GroupNorm(8, cout), C(cout, cout, 3, padding=1)
        s.sk = C(cin, cout, 1) if cin != cout else nn.Identity()
    def forward(s, x, te):
        h = s.c1(F.silu(s.n1(x))) + s.t(te).view(te.shape[0], -1, *([1] * s.nd))
        return s.c2(F.silu(s.n2(h))) + s.sk(x)


class Drift(nn.Module):
    """Small time-conditioned U-Net; fully convolutional (2D or 3D latents)."""
    def __init__(s, cin, nd, ch):
        super().__init__(); C = nn.Conv2d if nd == 2 else nn.Conv3d
        s.nd, s.c0 = nd, ch[0]; td = 4 * ch[0]
        s.tm = nn.Sequential(nn.Linear(ch[0], td), nn.SiLU(), nn.Linear(td, td))
        s.stem = C(cin, ch[0], 3, padding=1)
        s.down, s.up, c, sk = nn.ModuleList(), nn.ModuleList(), ch[0], []
        for co in ch: s.down.append(Block(c, co, td, nd)); sk.append(co); c = co
        s.mid = Block(c, c, td, nd)
        for i in reversed(range(len(ch))): s.up.append(Block(c + sk[i], ch[i], td, nd)); c = ch[i]
        s.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), C(c, cin, 3, padding=1))
        nn.init.zeros_(s.out[-1].weight); nn.init.zeros_(s.out[-1].bias)
    def forward(s, x, t):
        te = s.tm(temb(t, s.c0)); h = s.stem(x); hs = []
        pool = F.avg_pool2d if s.nd == 2 else F.avg_pool3d
        for i, b in enumerate(s.down):
            h = b(h, te); hs.append(h)
            if i < len(s.down) - 1: h = pool(h, 2, ceil_mode=True)
        h = s.mid(h, te)
        for b in s.up:
            k = hs.pop()
            if h.shape[2:] != k.shape[2:]: h = F.interpolate(h, size=k.shape[2:], mode="nearest")
            h = b(torch.cat([h, k], 1), te)
        return s.out(h)


# =============================================================== objectives
def ot_couple(z0, z1, sigma):
    B = z0.shape[0]; a = np.full(B, 1.0 / B)
    M = torch.cdist(z0.flatten(1).double(), z1.flatten(1).double()).pow(2).cpu().numpy()
    # Exact minibatch OT plan (the eps -> 0 limit of entropic OT). This is an approximation of the
    # entropic plan; equivalence is NOT claimed (only cost differences relative to eps matter).
    P = ot.emd(a, a, M)
    j = torch.multinomial(torch.from_numpy(P).float().clamp_min(0) + 1e-12, 1).squeeze(1)
    return z1[j.to(z1.device)]


def anat_feat(z):
    """Instance-normalized latent: removes per-sample channel mean/scale (scanner style), keeps structure."""
    d = list(range(2, z.dim()))
    zn = (z - z.mean(d, keepdim=True)) / (z.std(d, keepdim=True) + 1e-6)
    return F.avg_pool2d(zn, 2).flatten(1) if z.dim() == 4 else zn.flatten(1)


@torch.no_grad()
def anat_couple(z0, pool):
    """Nearest neighbour of each source sample in a large target pool under the anatomy metric."""
    D = torch.cdist(anat_feat(z0).float(), anat_feat(pool).float())
    return pool[D.argmin(1)]


class StyleDrift(nn.Module):
    """Time-conditioned MLP drift on the low-dimensional style vector."""
    def __init__(s, d, h=512, td=64):
        super().__init__(); s.td = td
        s.net = nn.Sequential(nn.Linear(d + td, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                              nn.Linear(h, h), nn.SiLU(), nn.Linear(h, d))
        nn.init.zeros_(s.net[-1].weight); nn.init.zeros_(s.net[-1].bias)
    def forward(s, x, t): return s.net(torch.cat([x, temb(t, s.td)], 1))


def split_style(z):
    """z (N,C,...) -> structure (instance-normalized) and style vector [channel means, log channel stds] (N,2C)."""
    d = list(range(2, z.dim())); m = z.mean(d, keepdim=True); sd = z.std(d, keepdim=True) + 1e-6
    return (z - m) / sd, torch.cat([m.flatten(1), sd.log().flatten(1)], 1)


def merge_style(n, s):
    C = n.shape[1]; sh = [n.shape[0], C] + [1] * (n.dim() - 2)
    return n * s[:, C:].exp().view(sh) + s[:, :C].view(sh)


STYLE_CTRL = ("styletpl", "styleaff", "stylegot")


def fit_style_control(method, x_src_tr, x_tgt_tr):
    """Training-free maps on the same 2C-dim style vector as CHASM-S (fitted on training data only).
    styletpl: AdaIN with the reference-template style (mean reference style vector, the same for every input)
    styleaff: per-coordinate affine (mean/std) matching of style vectors
    stylegot: closed-form Gaussian OT (Bures-Monge map) between the joint 2C-dim style distributions, fitted in the
              SAME per-coordinate standardized coordinates (Norm over both domains) that CHASM-S uses for its cost"""
    _, S0 = split_style(x_src_tr); _, S1 = split_style(x_tgt_tr); S0, S1 = S0.double().cpu(), S1.double().cpu()
    m0, m1 = S0.mean(0), S1.mean(0)
    if method == "styletpl":
        return lambda s: m1.to(s.device, s.dtype).expand_as(s).clone()
    if method == "styleaff":
        s0, s1 = S0.std(0) + 1e-6, S1.std(0) + 1e-6
        return lambda s: ((s.double().cpu() - m0) / s0 * s1 + m1).to(s.device, s.dtype)
    NS = Norm(S0, S1); U0, U1 = NS.f(S0), NS.f(S1); u0, u1 = U0.mean(0), U1.mean(0)
    C0 = torch.cov(U0.T) + 1e-6 * torch.eye(U0.shape[1], dtype=U0.dtype)
    C1 = torch.cov(U1.T) + 1e-6 * torch.eye(U1.shape[1], dtype=U1.dtype)
    Ch = _sqrtm(C0); Chi = torch.linalg.inv(Ch); A = Chi @ _sqrtm(Ch @ C1 @ Ch) @ Chi
    return lambda s: NS.b((NS.f(s.double().cpu()) - u0) @ A.T + u1).to(s.device, s.dtype)


def fit_style_bridge(a, dev, x_src_tr, x_tgt_tr, key, out_dir, paired=False):
    """Schroedinger bridge on style vectors only; anatomy (structure) is never transported."""
    _, S0 = split_style(x_src_tr); _, S1 = split_style(x_tgt_tr)
    NS = Norm(S0, S1); A, B = NS.f(S0).to(dev), NS.f(S1).to(dev)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    net = StyleDrift(A.shape[1]).to(dev); ema = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    bs, log, t0 = max(a.bs, 256), [], time.time()
    for it in range(1, a.steps + 1):
        i = torch.randint(len(A), (bs,), device=dev); z0 = A[i]
        z1 = B[i] if paired else ot_couple(z0, B[torch.randint(len(B), (bs,), device=dev)], a.sigma)
        loss = sbcfm_loss(net, z0, z1, a.sigma)
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), net.parameters()): pe.lerp_(p, 1 - a.ema)
        log.append(loss.item())
        if it % 1000 == 0 or it == 1:
            print(f"  [{key}] style it {it}/{a.steps} loss {np.mean(log[-1000:]):.4f}  {time.time()-t0:.0f}s", flush=True)
    np.savetxt(f"{out_dir}/loss_{key}.csv", np.array(log), delimiter=",")
    torch.save(dict(net=ema.state_dict(), m=NS.m, s=NS.s), f"{out_dir}/style_{key}.pt")
    def f(x):
        n, s = split_style(x)
        return merge_style(n, NS.b(integrate(ema, NS.f(s), a.nfe, bs=4096)))
    return f, time.time() - t0


def sbcfm_loss(net, z0, z1, sigma):
    B = z0.shape[0]; sh = [B] + [1] * (z0.dim() - 1)
    t = torch.rand(B, device=z0.device) * 0.998 + 1e-3; tt = t.view(sh)
    mu = (1 - tt) * z0 + tt * z1
    if sigma > 0:
        zt = mu + sigma * (tt * (1 - tt)).sqrt() * torch.randn_like(z0)
        ut = (1 - 2 * tt) / (2 * tt * (1 - tt)) * (zt - mu) + (z1 - z0)
    else:
        zt, ut = mu, z1 - z0
    return F.mse_loss(net(zt, t).float(), ut.float())


def mse_pilot_loss(net, z0, z1, sigma, K=10):
    z, dt = z0, 1.0 / K
    for k in range(K):
        t = torch.full((z.shape[0],), k * dt, device=z.device)
        z = z + dt * net(z, t) + sigma * math.sqrt(dt) * torch.randn_like(z)
    return F.mse_loss(z.float(), z1.float())


@torch.no_grad()
def integrate(net, z, nfe, bs=64, t0=0.0):
    out = []
    for b in range(0, len(z), bs):
        x = z[b:b + bs]; dt = (1.0 - t0) / nfe
        for k in range(nfe):
            t = torch.full((x.shape[0],), t0 + k * dt, device=x.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v = net(x, t)
            x = x + dt * v.float()
        out.append(x)
    return torch.cat(out)


def train_drift(a, dev, nd, cin, sample_batch, key, out_dir):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    ch = (32, 64, 128) if nd == 3 else (64, 128, 256)
    net = Drift(cin, nd, ch).to(dev); ema = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    log, t0 = [], time.time()
    for it in range(1, a.steps + 1):
        z0, z1 = sample_batch()
        if a.method == "sbcfm" and a.coupling == "ot": z1 = ot_couple(z0, z1, a.sigma)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if a.method == "sdedit": loss = sbcfm_loss(net, z0, z1, 0.0)          # noise -> target-domain flow prior
            elif a.method == "sbcfm": loss = sbcfm_loss(net, z0, z1, a.sigma)
            else: loss = mse_pilot_loss(net, z0, z1, a.sigma)
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), net.parameters()): pe.lerp_(p, 1 - a.ema)
        log.append(loss.item())
        if it % 250 == 0 or it == 1:
            print(f"  [{key}] it {it}/{a.steps} loss {np.mean(log[-250:]):.4f}  {time.time()-t0:.0f}s", flush=True)
    np.savetxt(f"{out_dir}/loss_{key}.csv", np.array(log), delimiter=",")
    torch.save(ema.state_dict(), f"{out_dir}/drift_{key}.pt")
    return ema, time.time() - t0


# =============================================================== closed-form baselines
def _sqrtm(S):
    w, V = torch.linalg.eigh(S); return V @ torch.diag(w.clamp_min(1e-10).sqrt()) @ V.T


def _chvec(x): return x.transpose(0, 1).reshape(x.shape[1], -1).double()


def fit_closed(method, zt, zs):
    """Return f: target-domain latent -> source-domain latent (standardized space)."""
    if method == "identity": return lambda x: x
    if method == "meanstd":
        d = [0] + list(range(2, zt.dim()))
        mt, st, ms, ss = zt.mean(d, keepdim=True), zt.std(d, keepdim=True) + 1e-6, zs.mean(d, keepdim=True), zs.std(d, keepdim=True) + 1e-6
        return lambda x: (x - mt.to(x.device)) / st.to(x.device) * ss.to(x.device) + ms.to(x.device)
    if method == "gaussot":
        vt, vs = _chvec(zt), _chvec(zs); mt, ms = vt.mean(1), vs.mean(1)
        Ct, Cs = torch.cov(vt), torch.cov(vs); Ch = _sqrtm(Ct); Chi = torch.linalg.inv(Ch)
        A = Chi @ _sqrtm(Ch @ Cs @ Ch) @ Chi
        def f(x):
            v = _chvec(x.cpu()); y = A @ (v - mt[:, None]) + ms[:, None]
            return y.float().reshape(x.shape[1], x.shape[0], *x.shape[2:]).transpose(0, 1).to(x.device)
        return f
    if method == "combat":
        Xt, Xs = zt.flatten(1).double().numpy(), zs.flatten(1).double().numpy()
        mref, sref = Xs.mean(0), Xs.std(0) + 1e-6
        Z = (Xt - mref) / sref; n = len(Z)
        gh, dh = Z.mean(0), Z.var(0) + 1e-8
        gbar, t2 = gh.mean(), gh.var() + 1e-12
        m, v = dh.mean(), dh.var() + 1e-12; ap, bp = (2 * v + m ** 2) / v, (m * v + m ** 3) / v
        g, d = gh.copy(), dh.copy()
        for _ in range(50):
            g = (t2 * n * gh + d * gbar) / (t2 * n + d)
            d = (0.5 * ((Z - g) ** 2).sum(0) + bp) / (n / 2 + ap - 1)
        def f(x):
            X = x.flatten(1).double().cpu().numpy()
            Y = ((X - mref) / sref - g) / np.sqrt(d) * sref + mref
            return torch.from_numpy(Y).float().reshape(x.shape).to(x.device)
        return f
    raise ValueError(method)


# =============================================================== latent metrics
def _sub(x, n=2000, seed=0):
    x = x.flatten(1).float()
    if len(x) > n: x = x[torch.from_numpy(np.random.RandomState(seed).choice(len(x), n, replace=False))]
    return x


def swd(a, b, nproj=256, seed=0):
    a, b = _sub(a), _sub(b); g = torch.Generator().manual_seed(seed)
    P = torch.randn(a.shape[1], nproj, generator=g); P /= P.norm(dim=0, keepdim=True)
    pa, pb = (a @ P).sort(0)[0], (b @ P).sort(0)[0]
    n = min(len(pa), len(pb)); q = torch.linspace(0, 1, n)
    ia, ib = (q * (len(pa) - 1)).long(), (q * (len(pb) - 1)).long()
    return float(((pa[ia] - pb[ib]) ** 2).mean().sqrt())


def mmd_rbf(a, b):
    a, b = _sub(a, 1000), _sub(b, 1000, 1); x = torch.cat([a, b])
    d = torch.cdist(x, x).pow(2); s = d[d > 0].median()
    K = torch.exp(-d / s); n = len(a)
    return float(K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, n:].mean())


def domain_acc(a, b):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    n = min(len(a), len(b), 1500); a, b = _sub(a, n), _sub(b, n, 1)
    X = torch.cat([a, b]).numpy(); y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    clf = make_pipeline(StandardScaler(), PCA(min(50, len(X) - 1)), LogisticRegression(max_iter=2000))
    return float(cross_val_score(clf, X, y, cv=5).mean())


# =============================================================== tasks
def _helpers():
    import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import preprocess_encode as pe
    return pe


def _transport(a, dev, x_src_tr, x_tgt_tr, key, out_dir, paired=False):
    """Fit map x_src -> x_tgt (standardized latents). Returns (f, fit_seconds)."""
    if a.method == "sbstyle":
        return fit_style_bridge(a, dev, x_src_tr, x_tgt_tr, key, out_dir, paired)
    if a.method in STYLE_CTRL:
        t0 = time.time(); g = fit_style_control(a.method, x_src_tr, x_tgt_tr)
        def f(x):
            n, s = split_style(x); return merge_style(n, g(s))
        return f, time.time() - t0
    if a.method == "sdedit":
        B = x_tgt_tr.to(dev)
        def batch():
            j = torch.randint(len(B), (a.bs,), device=dev); x1 = B[j]
            return torch.randn_like(x1), x1
        net, t = train_drift(a, dev, 2, B.shape[1], batch, key, out_dir)
        def f(x):
            g = torch.Generator(device=x.device).manual_seed(a.seed)
            xs = (1 - a.t0) * torch.randn(x.shape, device=x.device, generator=g) + a.t0 * x
            return integrate(net, xs, a.nfe, t0=a.t0)
        return f, t
    if a.method in ("sbcfm", "mse"):
        A, B = x_src_tr.to(dev), x_tgt_tr.to(dev)
        def batch():
            i = torch.randint(len(A), (a.bs,), device=dev)
            if paired: return A[i], B[i]
            if a.coupling == "anat":
                pool = B[torch.randint(len(B), (min(a.pool, len(B)),), device=dev)]
                return A[i], anat_couple(A[i], pool)
            return A[i], B[torch.randint(len(B), (a.bs,), device=dev)]
        coupling = a.coupling
        if paired: a.coupling = "paired"
        net, t = train_drift(a, dev, 2, A.shape[1], batch, key, out_dir); a.coupling = coupling
        return (lambda x: integrate(net, x, a.nfe)), t
    t0 = time.time(); f = fit_closed(a.method, x_src_tr, x_tgt_tr); return f, time.time() - t0


def _apply(f, N, z, dev):
    x = N.f(z).to(dev); torch.cuda.synchronize(dev); t0 = time.time()
    h = f(x); torch.cuda.synchronize(dev)
    return N.b(h).cpu(), (time.time() - t0) / len(z)


def run_2d(a, dev, out_dir):
    """Target domains -> source domain (prostate: RUNMC, cardiac: SIEMENS)."""
    pe = _helpers(); D = load_2d(a.task, a.vae); src = SRC[a.task]; S = D[src]
    vae = pe.load_2d_vae(a.vae, dev); rows = []
    for tgt in [k for k in D if k != src]:
        T = D[tgt]
        zt_tr, zt_te = T["z"][~T["test"]], T["z"][T["test"]]
        zs_tr, zs_te = S["z"][~S["test"]], S["z"][S["test"]]
        N = Norm(zt_tr, zs_tr)
        f, t_fit = _transport(a, dev, N.f(zt_tr), N.f(zs_tr), tgt, out_dir)
        zh, t_tr = _apply(f, N, zt_te, dev)
        t0 = time.time(); img = pe.decode(vae, zh, dev); t_dec = (time.time() - t0) / len(zh)
        rec = pe.decode(vae, zt_te, dev)                                  # D(z) of the input
        x_in = T["img"][T["test"]].float()
        img_R = (x_in + img - rec).clamp(0, 1)                            # CHASM-R residual decoding
        row = dict(target=tgt, source=src, n_test=len(zh), fit_s=round(t_fit, 1),
                   transport_ms_per_slice=round(1e3 * t_tr, 3), decode_ms_per_slice=round(1e3 * t_dec, 3),
                   swd=swd(zh, zs_te), mmd=mmd_rbf(zh, zs_te), dom_acc=domain_acc(zh, zs_te),
                   swd_raw=swd(zt_te, zs_te), dom_acc_raw=domain_acc(zt_te, zs_te),
                   psnr_vs_input=pe.psnr(img.numpy(), x_in.numpy()), psnr_R_vs_input=pe.psnr(img_R.numpy(), x_in.numpy()))
        print(f"  {tgt}->{src}: " + " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
        rows.append(row)
        torch.save(dict(z=zh.half(), img=img.half(), img_R=img_R.half(), mask=T["mask"][T["test"]],
                        groups=T["groups"][T["test"].numpy()].tolist()), f"{out_dir}/harmonized_{tgt}.pt")
    return rows


def run_brain(a, dev, out_dir):
    """3T -> 7T on paired axial slices; 5 folds over 10 subjects."""
    pe = _helpers(); B = load_brain(a.vae); subs = sorted(B); folds = np.array_split(np.array(subs), 5)
    vae = pe.load_2d_vae(a.vae, dev); rows = []
    for fi, test in enumerate(folds):
        if a.fold >= 0 and fi != a.fold: continue
        train = [s for s in subs if s not in test]
        z3 = torch.cat([B[s]["z3"].float() for s in train]); z7 = torch.cat([B[s]["z7"].float() for s in train])
        N = Norm(z3, z7)
        f, t_fit = _transport(a, dev, N.f(z3), N.f(z7), f"fold{fi}", out_dir, paired=(a.coupling == "paired"))
        for s in test:
            b = B[s]; zin, z7t = b["z3"].float(), b["z7"].float()
            zh, t_tr = _apply(f, N, zin, dev)
            img = pe.decode(vae, zh, dev); rec3 = pe.decode(vae, zin, dev); rec7 = pe.decode(vae, z7t, dev)
            x3, x7, m = b["img3"].float(), b["img7"].float(), b["mask"].numpy()
            img_R = (x3 + img - rec3).clamp(0, 1)
            I, IR, X3, X7, R7 = (t.numpy() for t in (img, img_R, x3, x7, rec7))
            row = dict(fold=fi, subject=s, n_slices=len(zh), fit_s=round(t_fit, 1), transport_ms_per_slice=round(1e3 * t_tr, 3),
                       psnr=pe.psnr(I, X7, m), ssim=pe.mean_ssim(I, X7, 4),
                       psnr_R=pe.psnr(IR, X7, m), ssim_R=pe.mean_ssim(IR, X7, 4),
                       psnr_vs_rec7=pe.psnr(I, R7, m),
                       psnr_input3T=pe.psnr(X3, X7, m), ssim_input3T=pe.mean_ssim(X3, X7, 4),
                       latent_mse=float(F.mse_loss(zh, z7t)))
            print(f"  fold{fi} {s}: PSNR {row['psnr']:.2f} | R {row['psnr_R']:.2f} | vs D(E(7T)) {row['psnr_vs_rec7']:.2f}"
                  f" | 3T input {row['psnr_input3T']:.2f}   SSIM {row['ssim']:.4f} / R {row['ssim_R']:.4f}")
            rows.append(row)
            torch.save(dict(z=zh.half(), img=img.half(), img_R=img_R.half()), f"{out_dir}/harmonized_{s}.pt")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["brain", "prostate", "cardiac"], required=True)
    ap.add_argument("--method", choices=["identity", "meanstd", "gaussot", "combat", "mse", "sbcfm", "sdedit", "sbstyle",
                                         "styletpl", "styleaff", "stylegot"], required=True)
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=-1, help="brain: -1 = all 5 folds")
    ap.add_argument("--steps", type=int, default=None); ap.add_argument("--bs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--sigma", type=float, default=0.5, help="SB noise (0 = OT-CFM / rectified flow)")
    ap.add_argument("--nfe", type=int, default=20, help="Euler steps at inference")
    ap.add_argument("--coupling", choices=["ot", "paired", "anat"], default=None)
    ap.add_argument("--pool", type=int, default=1024, help="anat coupling: target pool size")
    ap.add_argument("--vae", choices=["flux", "sd"], default="flux")
    ap.add_argument("--t0", type=float, default=0.5, help="sdedit: start time (1-t0 = noise strength)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    brain = a.task == "brain"
    a.steps = a.steps or 5000
    a.bs = a.bs or 64
    a.coupling = a.coupling or ("paired" if brain else "ot")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    dev = torch.device(f"cuda:{a.gpu}")
    out_dir = f"{RES}/{a.vae}/{a.task}/{a.method}{a.tag}/s{a.seed}"; os.makedirs(out_dir, exist_ok=True)
    json.dump(vars(a), open(f"{out_dir}/args.json", "w"), indent=1)
    rows = run_brain(a, dev, out_dir) if brain else run_2d(a, dev, out_dir)
    json.dump(rows, open(f"{out_dir}/metrics.json", "w"), indent=1)
    keys = [k for k in rows[0] if isinstance(rows[0][k], float)]
    print("\nMEAN " + "  ".join(f"{k}={np.mean([r[k] for r in rows]):.4g}" for k in keys))
    print(f"saved {out_dir}")
