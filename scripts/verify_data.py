#!/usr/bin/env python
"""CHASM: verify all datasets + weights are complete and readable.  python verify_data.py"""
import glob, json, os, re
import numpy as np, nibabel as nib, pandas as pd, torch

DATA = os.environ.get("CHASM_DATA", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")))
BR = f"{DATA}/brain3t7t/23706033_UNC_Paired_3T-7T_Dataset/dataset"
EXCL = re.compile(r"aseg|aparc|mask|seg|brain|label", re.I)
fails = []
def bad(msg): fails.append(msg); print("  FAIL", msg)

# ---------------- brain
print("== BRAIN (UNC paired 3T/7T) ==")
subs = sorted(os.path.basename(p) for p in glob.glob(f"{BR}/Aligned/sub-*"))
print(f"  subjects: {len(subs)} (expect 10)")
if len(subs) != 10: bad(f"brain subjects={len(subs)}")
for s in subs:
    fields, shapes = {}, {}
    for sesd in sorted(glob.glob(f"{BR}/Aligned/{s}/ses-*")):
        ses = os.path.basename(sesd)
        js = glob.glob(f"{BR}/Nifti/{s}/{ses}/anat/*T1w*.json")
        f = json.load(open(js[0])).get("MagneticFieldStrength") if js else None
        t1 = [p for p in glob.glob(f"{sesd}/anat/*.nii*") if "T1w" in os.path.basename(p) and not EXCL.search(os.path.basename(p))]
        aseg = glob.glob(f"{sesd}/anat/aseg.nii*")
        if not (f and t1 and aseg): bad(f"{s}/{ses} field={f} t1={len(t1)} aseg={len(aseg)}"); continue
        try: shapes[ses] = nib.load(t1[0]).shape; nib.load(aseg[0]).shape
        except Exception as e: bad(f"{s}/{ses} unreadable: {e}"); continue
        fields[ses] = f"{round(float(f))}T"
    ok = sorted(fields.values()) == ["3T", "7T"] and len(set(shapes.values())) == 1
    print(f"  {s}: {fields} shapes={set(shapes.values())} {'OK' if ok else ''}")
    if not ok: bad(f"{s} needs one 3T + one 7T on same grid")

# ---------------- prostate
print("== PROSTATE (6 sites) ==")
exp = {"BIDMC": 12, "BMC": 30, "HK": 12, "I2CVB": 19, "RUNMC": 30, "UCL": 13}
for site, n in exp.items():
    imgs = [p for p in glob.glob(f"{DATA}/prostate/{site}/*.nii*") if "seg" not in os.path.basename(p).lower()]
    nm = nonempty = 0
    for p in imgs:
        case = re.sub(r"\.nii(\.gz)?$", "", os.path.basename(p))
        sp = glob.glob(f"{DATA}/prostate/{site}/{case}_[Ss]egmentation.nii*")
        if not sp: bad(f"{site}/{case} no mask"); continue
        a, m = nib.load(p), nib.load(sp[0])
        if a.shape[:3] != m.shape[:3]: bad(f"{site}/{case} shape {a.shape} vs {m.shape}")
        nm += 1; nonempty += int(np.asarray(m.dataobj).any())
    print(f"  {site}: {len(imgs)} imgs, {nm} masks, {nonempty} non-empty (expect ~{n})")
    if len(imgs) == 0 or nm != len(imgs): bad(f"prostate {site} incomplete")

# ---------------- cardiac
print("== CARDIAC (M&Ms-2) ==")
root = f"{DATA}/mnms2/MnM2"
if os.path.exists(f"{root}/dataset_information.csv"):
    info = pd.read_csv(f"{root}/dataset_information.csv", dtype=str, low_memory=False).dropna(subset=["SUBJECT_CODE", "VENDOR"])
    info["SUBJECT_CODE"] = info["SUBJECT_CODE"].str.zfill(3)
    cnt = {}
    for _, r in info.iterrows():
        d, v = f"{root}/dataset/{r.SUBJECT_CODE}", r.VENDOR
        c = cnt.setdefault(v, dict(subj=0, img=0, gt=0))
        c["subj"] += 1
        for ph in ("ED", "ES"):
            im, gt = glob.glob(f"{d}/*SA_{ph}.nii*"), glob.glob(f"{d}/*SA_{ph}_gt.nii*")
            c["img"] += bool(im); c["gt"] += bool(gt)
    for v, c in cnt.items(): print(f"  {v}: {c}  (img/gt expect 2x subj)")
    one = sorted(glob.glob(f"{root}/dataset/*/*SA_ED_gt.nii*"))[:1]
    if one: print(f"  label values in {os.path.basename(one[0])}: {np.unique(np.asarray(nib.load(one[0]).dataobj)).tolist()} (expect 0,1,2,3)")
    else: bad("cardiac: no *SA_ED_gt files -> check names: ls dataset/001")
else: bad("cardiac csv missing")

# ---------------- weights
print("== WEIGHTS ==")
try:
    sd = torch.load(f"{DATA}/weights/brain_ldm/models/autoencoder.pt", map_location="cpu")
    print(f"  brain VAE: {len(sd)} tensors OK")
except Exception as e: bad(f"brain VAE: {e}")
cfg = f"{DATA}/weights/sd-vae-ft-mse/config.json"
print(f"  SD VAE config: {'OK' if os.path.exists(cfg) else 'MISSING'}")
if not os.path.exists(cfg): bad("SD VAE missing")

# ---------------- disk / gpu
st = os.statvfs(DATA); print(f"== DISK free: {st.f_bavail*st.f_frsize/1e9:.0f} GB ==")
print(f"== GPUs: {[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]} ==")
print("\nALL CHECKS PASSED" if not fails else f"\n{len(fails)} FAIL(S):\n  " + "\n  ".join(fails))
