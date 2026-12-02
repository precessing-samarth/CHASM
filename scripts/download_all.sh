#!/usr/bin/env bash
# CHASM: download datasets + frozen autoencoder weights.
# Usage (on lab machine, inside tmux):  bash download_all.sh /path/to/chasm_data
set -euo pipefail
ROOT=${1:-$HOME/chasm_data}
mkdir -p "$ROOT"/{brain3t7t,prostate,weights,logs}
LOG="$ROOT/logs/download_$(date +%Y%m%d_%H%M).log"
exec > >(tee -a "$LOG") 2>&1

pip install -q gdown "monai[nibabel]" huggingface_hub requests

# ---------------------------------------------------------------
# 1) Paired 3T/7T T1w+T2w brain (Chen et al., Sci Data 2023)
#    Figshare collection 10.6084/m9.figshare.c.6485272 (BIDS NIfTI)
# ---------------------------------------------------------------
python - "$ROOT/brain3t7t" <<'PY'
import sys, os, hashlib, requests
out = sys.argv[1]; api = "https://api.figshare.com/v2"
arts = requests.get(f"{api}/collections/6485272/articles", params={"page_size": 1000}).json()
print(f"[figshare] {len(arts)} articles in collection")
def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
for a in arts:
    d = os.path.join(out, f"{a['id']}_{a['title'][:60].replace('/', '_').replace(' ', '_')}")
    os.makedirs(d, exist_ok=True)
    for f in requests.get(f"{api}/articles/{a['id']}/files").json():
        p = os.path.join(d, f["name"])
        if os.path.exists(p) and md5(p) == f.get("computed_md5"):
            print("  ok (cached)", f["name"]); continue
        print(f"  get {f['name']}  {f['size']/1e6:.1f} MB")
        with requests.get(f["download_url"], stream=True) as r:
            r.raise_for_status()
            with open(p, "wb") as fh:
                for chunk in r.iter_content(1 << 20): fh.write(chunk)
        assert md5(p) == f.get("computed_md5"), f"MD5 FAIL {p}"
print("[figshare] done")
PY
# Unpack any archives in place
find "$ROOT/brain3t7t" -name "*.zip" -execdir unzip -nq {} \;
find "$ROOT/brain3t7t" \( -name "*.tar.gz" -o -name "*.tgz" \) -execdir tar -xzf {} \;

# ---------------------------------------------------------------
# 2) Multi-site prostate T2w with masks (Liu et al., SAML), 6 sites, .nii
# ---------------------------------------------------------------
cd "$ROOT/prostate"
gdown --fuzzy "https://drive.google.com/file/d/1TtrjnlnJ1yqr5m4LUGMelKTQXtvZaru-/view" -O prostate_6site.zip || \
  echo "!! gdown blocked (Drive quota). Download manually from https://liuquande.github.io/SAML"
[ -f prostate_6site.zip ] && unzip -nq prostate_6site.zip

# ---------------------------------------------------------------
# 3) Frozen autoencoders
#    3D: MONAI Brain LDM KL-VAE (UK Biobank T1w, 1 mm, 160x224x160, latent 3x20x28x20)
#    2D: Stable Diffusion sd-vae-ft-mse (for prostate / cardiac slices)
# ---------------------------------------------------------------
cd "$ROOT/weights"
python -m monai.bundle download --name brain_image_synthesis_latent_diffusion_model --bundle_dir .
huggingface-cli download stabilityai/sd-vae-ft-mse --local-dir sd-vae-ft-mse

# ---------------------------------------------------------------
# Summary
# ---------------------------------------------------------------
echo "== SUMMARY =="
echo "brain  NIfTI : $(find "$ROOT/brain3t7t" -name '*.nii*' | wc -l)"
echo "prostate NIfTI: $(find "$ROOT/prostate" -name '*.nii*' | wc -l)"
find "$ROOT/weights" -name "*.pt" -o -name "*.safetensors" | sed 's/^/weight: /'
du -sh "$ROOT"/*
echo "Log: $LOG"
