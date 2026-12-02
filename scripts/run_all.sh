#!/usr/bin/env bash
# Reproduce all CHASM experiments of the Asilomar 2026 paper (two GPUs assumed: 0 and 1).
# Prerequisites: datasets and the FLUX.1-schnell VAE under $CHASM_DATA (see README), Python env from requirements.txt.
# Every step stops the pipeline on failure. Total time on 2x RTX 3090: ~1.5-2 days.
set -euo pipefail
cd "$(dirname "$0")"; export PYTHONUNBUFFERED=1
R=${CHASM_RESULTS:-../results}; mkdir -p "$R/logs"; L="$R/logs"
run() { echo "[$(date +%H:%M)] $*"; "$@" > "$L/$(echo "$*" | tr ' /' '__' | cut -c1-120).log" 2>&1; }

# 1) preprocess + encode (frozen FLUX.1-schnell VAE) and autoencoder reconstruction diagnostic
python -u verify_data.py
for t in brain prostate cardiac; do run python -u preprocess_encode.py --task $t --gpu 0; done

# 2) reference-only segmenters (downstream evaluation)
for t in prostate cardiac; do run python -u train_seg.py --task $t --gpu 1; done

# 3) harmonizers
for t in brain prostate cardiac; do
  for m in identity meanstd gaussot combat styletpl styleaff stylegot; do run python -u train_chasm.py --task $t --method $m --gpu 0; done
  run python -u train_chasm.py --task $t --method sdedit --gpu 0
  run python -u train_chasm.py --task $t --method mse --gpu 0
  for s in 0 1 2; do
    run python -u train_chasm.py --task $t --method sbcfm   --gpu 0 --seed $s --steps 20000 --sigma 0.5
    run python -u train_chasm.py --task $t --method sbstyle --gpu 1 --seed $s --steps 5000  --sigma 0.1
  done
done
for t in prostate cardiac; do run python -u train_cyclegan.py --task $t --gpu 1; done
for f in 0 1 2 3 4; do run python -u train_cyclegan.py --task brain --fold $f --gpu $(( f % 2 )); done
# ablations reported in the text
run python -u train_chasm.py --task brain --method sbcfm --coupling ot --gpu 0 --tag _ot
for sg in 0.1 0; do run python -u train_chasm.py --task brain --method sbcfm --fold 0 --sigma $sg --gpu 0 --tag _f0sig$sg; done
run python -u train_chasm.py --task cardiac --method sbcfm --coupling anat --gpu 0 --tag _anat

# 4) publication gate, evaluation, statistics, biomarkers, figures, tables
run python -u manifest.py
for t in prostate cardiac; do run python -u eval_seg.py --task $t --gpu 0; done
for t in prostate cardiac brain; do run python -u eval_image.py --task $t --gpu 0; done
run python -u stats.py
run python -u biomarkers.py
run python -u make_figures.py --gpu 0
run python -u make_tables.py
echo "ALL DONE $(date)"
