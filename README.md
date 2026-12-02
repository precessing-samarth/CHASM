# CHASM: Cross-Scanner Image Harmonization via Approximate Schrödinger Matching

Code for the paper

> S. Singh, J. McGee, S. T. Acton, "CHASM: Cross-Scanner Image Harmonization via Approximate Schrödinger Matching," *Asilomar Conference on Signals, Systems, and Computers*, 2026.

CHASM transports MRI slices between scanner-specific distributions in the latent space of a **frozen, general-purpose autoencoder** (FLUX.1-schnell VAE) with **Schrödinger-bridge-inspired conditional flow matching**:

- **CHASM** (full latent): paired coupling for co-registered data (brain 3T→7T), exact minibatch OT coupling otherwise.
- **CHASM-S** (style subspace): transports only the per-channel latent statistics `s = [μ; log σ]` (32-D) and keeps the normalized latent content `n` unchanged; for unpaired data.

No image model is trained: only a small drift network on latents (5.5 M parameters for CHASM, 0.6 M for CHASM-S).

## Main findings (honest summary)

| Setting | Result |
|---|---|
| Brain 3T→7T, paired | CHASM removes 45.2% of the tissue-contrast error vs. 22.3% for latent ComBat (better in 10/10 subjects), but **image-space CycleGAN removes 70.0%** and has far lower KID. |
| Cardiac (vendor), unpaired | Full-latent transport degrades segmentation (Dice 48%). CHASM-S keeps the input Dice (86.9%), halves tissue W1, and has higher Dice than ComBat and CycleGAN — **but closed-form maps on the same style vector match it**. |
| Prostate (site), unpaired | No latent method changes Dice; only CycleGAN improves it (+8.3 points). |

All numbers, bootstrap confidence intervals and the exploratory ejection-fraction analysis are in [`results/tables/`](results/tables).

## Repository layout

```
scripts/
  download_all.sh        public datasets + autoencoder weights (see "Data")
  verify_data.py         dataset checks
  preprocess_encode.py   preprocessing, latent encoding, autoencoder reconstruction diagnostic
  train_chasm.py         CHASM, CHASM-S, latent baselines (ComBat, flow editing, ...) and style controls
  train_cyclegan.py      CycleGAN baseline (2D tasks pooled; brain per CV fold)
  train_seg.py           reference-scanner-only U-Net used for downstream evaluation
  manifest.py            publication gate: checks that every required run and output exists
  eval_seg.py            Dice, conditional 2D HD95, miss / false-positive rates (per volume)
  eval_image.py          KID/FID (Inception-v3), tissue W1, NMI, brain contrast metrics
  stats.py               paired, patient-level bootstrap CIs (same estimator as the table)
  biomarkers.py          ejection fraction / volume agreement (exploratory)
  make_figures.py        Fig. 1 bridge strip, Fig. 2 qualitative panel
  make_tables.py         LaTeX tables
  run_all.sh             full reproduction, in order
docs/                    project page (GitHub Pages: Settings > Pages > branch main, folder /docs)
results/
  tables/                Table I (LaTeX), statistics and biomarker reports
  summaries/             aggregate metric CSVs (no images)
```

## Installation

```bash
conda create -n chasm python=3.10 -y && conda activate chasm
pip install -r requirements.txt   # install the torch build that matches your CUDA version first
```

## Data

No images are distributed with this repository. Obtain each dataset from its owner and accept its terms:

| Task | Dataset | Access |
|---|---|---|
| Brain 3T/7T | Chen et al., *Sci. Data* 2023 (paired T1w/T2w) | Figshare collection 6485272 (`download_all.sh`) |
| Prostate | Multi-site T2w (Liu et al., SAML, MICCAI 2020) | public download (`download_all.sh`) |
| Cardiac | M&Ms-2 challenge | request from the organizers; data-use agreement required |
| Autoencoder | FLUX.1-schnell VAE | accept the license on Hugging Face, then `hf download black-forest-labs/FLUX.1-schnell --include "vae/*"` into `$CHASM_DATA/weights/flux_schnell` |

Paths are set with environment variables (defaults: `./data`, `./results`):

```bash
export CHASM_DATA=/path/to/data CHASM_RESULTS=/path/to/results
```

## Reproduction

```bash
bash scripts/run_all.sh     # ~1.5-2 days on 2x RTX 3090; stops at the first failure
```

Single runs, for example:

```bash
python scripts/train_chasm.py --task cardiac --method sbstyle --seed 0 --steps 5000 --sigma 0.1 --gpu 0
python scripts/train_chasm.py --task brain   --method sbcfm   --seed 0 --steps 20000 --sigma 0.5 --gpu 0
```

## Known limitations

- Slice-wise (2D) processing; HD95 is a conditional, slice-wise distance (cardiac in mm, prostate in pixels).
- KID/FID use ImageNet Inception-v3 features, which are not validated for MRI.
- Confidence intervals are conditional on the trained models; baselines other than CHASM/CHASM-S use one seed.
- Right-ventricular ejection fraction in `biomarkers.txt` is dominated by segmentation misses and is not reported in the paper.

## Citation

Project page: https://precessing-samarth.github.io/CHASM/

```bibtex
@inproceedings{singh2026chasm,
  title     = {{CHASM}: Cross-Scanner Image Harmonization via Approximate
               {Schr\"odinger} Matching},
  author    = {Singh, Samarth and McGee, Jonathan and Acton, Scott T.},
  booktitle = {Proc. 60th Asilomar Conference on Signals, Systems, and Computers},
  publisher = {IEEE},
  year      = {2026}
}
```

## License

Code: MIT. Datasets and model weights keep their own licenses.
