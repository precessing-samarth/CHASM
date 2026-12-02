#!/usr/bin/env python
"""
Publication gate: iterates the EXPECTED experiment matrix (not discovered folders) and validates every artifact.
Checks per required run: folder, exact seed, exact output names per target domain / subject, non-zero size,
readable tensors with the expected keys, finite images, mask/group identity vs the current test split (2D),
metrics.json (CHASM-family runs), and stated settings. Pilot/ablation folders are listed but never required.
Exit 1 on any problem.          python -u manifest.py [--quick]   (--quick: skip tensor loading)
Output: results/tables/run_manifest.csv
"""
import glob, hashlib, json, os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_chasm import RES, DATA, SRC, load_2d

QUICK = "--quick" in sys.argv
CORE = {"sbcfm": [0, 1, 2], "sbstyle": [0, 1, 2], "combat": [0], "sdedit": [0],
        "styletpl": [0], "styleaff": [0], "stylegot": [0]}
SPEC = {"brain": dict(CORE, cyclegan=[0]),
        "prostate": dict(CORE, cyclegan=[0], gaussot=[0], identity=[0]),
        "cardiac": dict(CORE, cyclegan=[0], gaussot=[0], identity=[0])}
SETTINGS = {"sbstyle": {"sigma": 0.1, "steps": 5000}, "sbcfm": {"sigma": 0.5, "steps": 20000}}
NO_METRICS = {"cyclegan"}

bad, rows = [], []
for task, spec in SPEC.items():
    base = f"{RES}/flux/{task}"
    if task == "brain":
        keys = sorted(os.path.basename(p)[:-3] for p in glob.glob(f"{DATA}/latents/flux/brain/sub-*.pt")); D = None
    else:
        D = load_2d(task, "flux"); keys = [k for k in D if k != SRC[task]]
    if not keys: bad.append(f"{task}: no expected domains/subjects found"); continue
    for meth, seeds in spec.items():
        for sd in seeds:
            d = f"{base}/{meth}/s{sd}"; r = dict(task=task, method=meth, seed=sd, ok=True)
            if not os.path.isdir(d): bad.append(f"{task}/{meth}/s{sd}: MISSING run"); r["ok"] = False; rows.append(r); continue
            A = json.load(open(f"{d}/args.json")) if os.path.exists(f"{d}/args.json") else {}
            r.update({k: A.get(k) for k in ("sigma", "steps", "bs", "coupling", "nfe")})
            for k, v in SETTINGS.get(meth, {}).items():
                if A.get(k) != v: bad.append(f"{task}/{meth}/s{sd}: {k}={A.get(k)} (paper: {v})"); r["ok"] = False
            if meth not in NO_METRICS and not os.path.exists(f"{d}/metrics.json"):
                bad.append(f"{task}/{meth}/s{sd}: no metrics.json"); r["ok"] = False
            have = {os.path.basename(p)[11:-3] for p in glob.glob(f"{d}/harmonized_*.pt")}
            miss = [k for k in keys if k not in have]
            if miss: bad.append(f"{task}/{meth}/s{sd}: missing outputs {miss}"); r["ok"] = False
            h = hashlib.md5()
            for k in keys:
                f = f"{d}/harmonized_{k}.pt"
                if not os.path.exists(f): continue
                if os.path.getsize(f) == 0: bad.append(f"{f}: zero bytes"); r["ok"] = False; continue
                with open(f, "rb") as fh: h.update(fh.read(1 << 20))
                if QUICK: continue
                try: H = torch.load(f, weights_only=False)
                except Exception as e: bad.append(f"{f}: unreadable ({e})"); r["ok"] = False; continue
                if "img" not in H or not torch.isfinite(H["img"].float()).all():
                    bad.append(f"{f}: missing or non-finite 'img'"); r["ok"] = False
                if D is not None:
                    T = D[k]; te = T["test"]
                    if "mask" not in H or not np.array_equal(np.asarray(H["mask"]), T["mask"][te].numpy()):
                        bad.append(f"{f}: mask/order differs from the current test split"); r["ok"] = False
            r["outputs_md5_1MB"] = h.hexdigest()[:10]; rows.append(r)
    extra = sorted({os.path.basename(os.path.dirname(p)) for p in glob.glob(f"{base}/*/s*")} - set(spec))
    if extra: print(f"{task}: not required (pilot/ablation, ignored): {', '.join(extra)}")

df = pd.DataFrame(rows); os.makedirs(f"{RES}/tables", exist_ok=True); df.to_csv(f"{RES}/tables/run_manifest.csv", index=False)
print(df.groupby(["task", "method"]).agg(seeds=("seed", lambda s: list(s)), ok=("ok", "all")).to_string())
if bad: print("\nPUBLICATION GATE FAILED:\n  " + "\n  ".join(bad)); sys.exit(1)
print("\nPUBLICATION GATE OK")
