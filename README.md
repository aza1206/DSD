# DSD: Dual Stochastic Diversification for Transferable Adversarial Attacks on Vision Transformers

![License](https://img.shields.io/badge/License-CC_BY_4.0-lightgrey.svg)
![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026_(under_review)-blue.svg)
![Python](https://img.shields.io/badge/Python-3.10-yellow.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1-red.svg)
![Anonymous](https://img.shields.io/badge/Submission-Anonymous-grey.svg)

> **Anonymous code archive for NeurIPS 2026 double-blind review.**
> Author identities, affiliations, and links to author-owned repositories
> have been removed in compliance with the NeurIPS 2026 code-submission
> policy. Please do not attempt to de-anonymize this archive (e.g., by
> searching the web for distinctive strings) until reviews are submitted.

---

## News

- **\[2026-05\]** Initial anonymous code release for NeurIPS 2026 review.
- **\[Pending\]** Camera-ready release with author attribution will be
  posted upon acceptance.

---

## Overview

DSD attacks the **two complementary failure modes** of transferable
adversarial perturbations on Vision Transformers as a single, coupled
estimator:

| Axis | Failure mode addressed | Mechanisms |
|------|------------------------|------------|
| **Axis-1** &nbsp; *Perturbation-space smoothing* | crafted δ contains surrogate-specific high-frequency noise | FFF (feature-frequency low-pass) · GFF (gradient-frequency low-pass) · PGN (penalizing-gradient-norm neighborhood averaging) |
| **Axis-2** &nbsp; *Model-space diversification* | δ overfits to a single surrogate's idiosyncratic heads / MLP channels | per-PGN-forward stochastic resampling of three light-weight ops: sparse-attention drop, head shuffle, MLP feature drop |

Because PGN already runs `2 × num_neighbor` forwards per outer iteration,
per-forward resampling turns its existing Monte-Carlo estimator into a
*joint* expectation
&nbsp;&nbsp;`E_{M ~ P_DSD , ξ ~ N}[ ∇L( x + ξ ; M ∘ f_θ ) ]`
at zero extra compute — about 200 distinct surrogate configurations per
attack.

> **Headline result (Table 2, ViT-B surrogate, 13 targets):** **90.7 % mean ASR.**
> 2×2 orthogonality (Fig. 2): MI-FGSM 55.8 → Axis-2 only 74.4 → Axis-1 only 81.5 → **DSD 90.8**.

A method overview figure is provided in the paper (Figure 1).

---

## Installation

### Requirements

- Linux (tested on Ubuntu 22.04)
- NVIDIA GPU with at least 24 GB VRAM (RTX 4090 used in the paper)
- CUDA 12.1 + cuDNN 8.9
- Python 3.10
- conda or pip

### Setup

**1. Clone the anonymized repo**

```bash
git clone <anonymous-repo-url>
cd DSD
```

**2. Create the conda environment**

```bash
conda env create -f environment.yml
conda activate dsd
```

Or with pip:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**3. Verify the install**

```bash
python -c "import transferattack; print(list(transferattack.attack_zoo))"
# expected: ['dsd', 'mifgsm', 'nifgsm', 'emifgsm', 'vmifgsm', 'pgn', 'dta',
#            'gra', 'gff', 'sia', 'bsr', 'gns', 'pna_patchout', 'tgr',
#            'll2s', 'fpr']
```

---

## Data

### Download

We use the **NeurIPS 2017 Adversarial Competition development set**
(1,000 ImageNet-aligned images), which is the de facto benchmark in the
transferable-attack literature. ImageNet itself is **not redistributed**
in this archive.

```bash
mkdir -p data
# Place the 1,000 PNG images under data/images/
# and the CSV label file at data/labels.csv (one row per image, ImageNet
# class index).
```

### Preprocessing

No additional preprocessing is required — `AdvDataset` in
`transferattack/utils.py` reads PNG files at native 224×224 resolution and
applies the standard ImageNet normalization at attack time.

```
data/
├── images/      # 00000001.png, 00000002.png, ...
└── labels.csv   # image_name, label
```

Pretrained surrogate / target weights are auto-downloaded by `timm` to
`~/.cache/torch/hub/checkpoints/` on first use. For air-gapped clusters,
point the cache to a local mirror via the `HUGGINGFACE_HUB_CACHE`
environment variable.

---

## Adversarial Generation

### Custom

```bash
python main.py \
    --attack dsd \
    --model vit_base_patch16_224 \
    --input_dir ./data \
    --output_dir ./adv_data/dsd/vitb \
    --batchsize 2 \
    --epoch 10
```

### Parameters

| Flag | Description | Default |
|---|---|---|
| `--attack` | One of the 16 registered attacks (see `transferattack/__init__.py`) | `dsd` |
| `--model` | timm name of the surrogate (e.g. `vit_base_patch16_224`, `deit_base_distilled_patch16_224`, `cait_s24_224`, `pit_ti_224`) | `vit_base_patch16_224` |
| `--epoch` | Outer iterations (PGN steps) | `10` |
| `--num_neighbor` | PGN inner samples per epoch | `20` |
| `--eps` | L∞ budget (16/255) | `0.0627` |
| `--alpha` | step size (1.6/255) | `0.0063` |
| `--batchsize` | attack-time batch size; TGR requires `1` | `2` |

DSD-specific Axis-2 hyperparameters (set inside
`transferattack/collection/DSD.py`) follow the paper §4 defaults:
`p_attn_none=0.4`, `p_mlp_none=0.6`, `sparse_p=0.4`, `shuffle_ratio=0.45`,
`feat_drop_p=0.3`.

### Output

PNG files are written to `--output_dir`, preserving the input filenames
for later evaluation.

---

## Evaluation

### Custom

After generating an adversarial folder, evaluate ASR on the 13-target zoo:

```bash
python main.py \
    --eval \
    --output_dir ./adv_data/dsd/vitb \
    --input_dir ./data \
    --batchsize 8
```

### Targets

The 13-target zoo (defined in `transferattack/utils.py`):

- **CNNs (6):** `resnet18`, `vgg16`, `densenet121`, `efficientnet_b0`,
  `mobilenet_v3_small`, `resnext50_32x4d`
- **ViTs (7):** `vit_base_patch16_224`, `cait_s24_224`, `pit_b_224`,
  `visformer_small`, `swin_tiny_patch4_window7_224`,
  `deit_tiny_patch16_224`, `coat_tiny`

### Metrics

The script prints per-target ASR (%) and a pipe-separated summary line.
ASR is `1 − accuracy` for untargeted attacks (the default).

### Reproducing Table 2 (DSD vs. baselines, ViT-B surrogate)

```bash
SRC=vit_base_patch16_224
for ATK in dsd mifgsm nifgsm emifgsm vmifgsm pgn dta tgr ll2s fpr; do
    python main.py --attack $ATK --model $SRC \
        --input_dir ./data --output_dir ./adv_data/$ATK/vitb
    python main.py --eval \
        --output_dir ./adv_data/$ATK/vitb --input_dir ./data
done
```

### Reproducing Figure 4 (cross-surrogate parity)

```bash
for SRC in deit_base_distilled_patch16_224 cait_s24_224; do
    python main.py --attack dsd --model $SRC \
        --input_dir ./data --output_dir ./adv_data/dsd/$SRC
    python main.py --eval \
        --output_dir ./adv_data/dsd/$SRC --input_dir ./data
done
```

---

## Hardware Budget

A single RTX 4090 (24 GB) is sufficient for every cell in the paper.

| Cell | Wall-clock (1000 images, batchsize 2) |
|---|---|
| MI-FGSM, ViT-B | ≈ 5 min |
| PGN, ViT-B (20 fwd × 10 epoch) | ≈ 1.4 h |
| **DSD, ViT-B** | **≈ 1.4 h** &nbsp;(per-forward Axis-2 resample is free vs. PGN) |
| DSD, CaiT-S | ≈ 8.3 h &nbsp;(24 blocks vs. 12) |

---

## Citation

```bibtex
@inproceedings{anonymous2026dsd,
  title     = {DSD: Dual Stochastic Diversification for Transferable
               Adversarial Attacks on Vision Transformers},
  author    = {Anonymous},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  note      = {Under double-blind review}
}
```

The BibTeX entry will be replaced with the final author list at
camera-ready time.

---

## License

This repository is released under
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/),
matching the licensing of the paper on OpenReview.

Third-party code retained from the projects acknowledged below remains
under each project's original MIT license.

---

## Contact

Author identities are withheld for double-blind review. For questions
about this code archive, please use the OpenReview discussion forum for
the paper.

---

## Acknowledgments

This codebase is built on top of two prior open-source projects, whose
authors we gratefully credit:

- **TransferAttack benchmark** — provides the `Attack` base class,
  `AdvDataset`, and the gradient / input-transformation / model-related
  comparison baselines (MI-FGSM, NI-FGSM, EMI-FGSM, VMI-FGSM, PGN, DTA,
  GRA, SIA, BSR, GNS, PNA-PatchOut, TGR, LL2S):
  <https://github.com/Trustworthy-AI-Group/TransferAttack>

- **FPR** (NeurIPS 2024) — source of the FFF / GFF formulations that
  constitute Axis-1, consolidated into `transferattack/collection/DSD.py`,
  and the FPR baseline in `transferattack/model_related/fpr.py`:
  <https://github.com/RYC-98/FPR>

The contribution of this archive is the file
`transferattack/collection/DSD.py` (Axis-2 ops + per-PGN-forward coupling)
and the registry entry in `transferattack/__init__.py`.

---

## Anonymity Statement

This archive contains no identifying metadata: no `.git/` history, no IDE
configuration, no OS metadata files (`.DS_Store`, `Thumbs.db`), and no
hard-coded paths to author machines or institutional clusters. If you
discover any residual identifying information, please disregard it as an
oversight and flag it through OpenReview.
