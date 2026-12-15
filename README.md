> **Didactic Branch:** You are viewing the pure-PyTorch didactic reference branch. For fast multi-GPU training, switch to [`optimized`](https://github.com/brownvc/R3GAN2/tree/optimized).

<h1 align="center">Magnitude-preserving Discriminators Enable Efficient GANs (R3GAN2)</h1>

<h3 align="center">Official PyTorch Implementation · NeurIPS 2026</h3>

<h4 align="center">
  Nick Yiwen Huang, Jackson Woodleigh<sup>*</sup>, Aaron Gokaslan<sup>*†</sup>, Xinjie Yi<sup>‡</sup>, James Tompkin
</h4>

<p align="center">
  <i>Brown University &emsp; <sup>†</sup>Modal &emsp; <sup>‡</sup>Independent &emsp; <sup>*</sup>Equal contribution</i>
</p>

<p align="center">
  <a href="https://github.com/brownvc/R3GAN2/releases/download/paper/r3gan2.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b"></a>
  <a href="https://openreview.net/forum?id=fnr7DvbHE3"><img src="https://img.shields.io/badge/OpenReview-NeurIPS_2026-8c1b13"></a>
  <a href="https://visual.cs.brown.edu/r3gan2"><img src="https://img.shields.io/badge/Project-Page-1f6feb"></a>
  <a href="https://huggingface.co/collections/brownvc/r3gan2"><img src="https://img.shields.io/badge/🤗-Weights-ffcc00"></a>
  <a href="https://github.com/brownvc/R3GAN2/tree/optimized"><img src="https://img.shields.io/badge/branch-optimized-2ea44f"></a>
</p>

## Branches: `main` vs `optimized`

This repository provides two interchangeable implementations of the same model and training recipe—a **didactic** pure-PyTorch reference on `main` (written for readability and directly following the paper) and a high-throughput backend on `optimized` for full-scale training:

| | [`main`](https://github.com/brownvc/R3GAN2/tree/main) (Didactic Reference) | [`optimized`](https://github.com/brownvc/R3GAN2/tree/optimized) (High-Throughput) |
| --- | --- | --- |
| **Best for** | Understanding the method, modifying layers, ablations, inference | Full-scale training |
| **Backend** | Clean PyTorch + autograd $R_1$ | Explicit BF16/FP32 mixed precision, explicit discriminator VJP, custom CUDA/CUTLASS kernels |
| **GPU support** | Any PyTorch CUDA GPU | NVIDIA `sm80` (A100), `sm86` (A6000), `sm89` (L40S), `sm90` (H100), `sm100` (B200), `sm120` (RTX PRO 6000 Blackwell) |
| **Training speed** | 1× baseline | **14×–60× faster step** (up to **209× faster $R_1$** on B200) |

- **Checkpoint & CLI compatible:** Both branches share the same `train.py` CLI, parameter layout, optimizer state, and EMA snapshot format; checkpoints can be resumed across branches (note that FP32 vs. BF16 trunk arithmetic changes the exact numerical trajectory).

## Pretrained Models & Results

All models are trained from scratch without pretrained discriminator features or guidance, and evaluated at **1 NFE** over 50k samples (mean of 5 seeds, `100–104`).

| Model | Dataset | Domain | Params | TFLOPs | FID ↓ | Checkpoint |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **R3GAN2-S** | ImageNet 256×256 | FLUX.2 AE | 17 M | 0.64\* | **2.12** | [Hugging Face](https://huggingface.co/brownvc/R3GAN2-ImageNet-256x256-S) |
| **R3GAN2-M** | ImageNet 256×256 | FLUX.2 AE | 61 M | 0.67\* | **1.60** | [Hugging Face](https://huggingface.co/brownvc/R3GAN2-ImageNet-256x256-M) |
| **R3GAN2-L** | ImageNet 256×256 | FLUX.2 AE | 131 M | 0.73\* | **1.52** | [Hugging Face](https://huggingface.co/brownvc/R3GAN2-ImageNet-256x256-L) |
| **R3GAN2** | CIFAR-10 | Pixel | 17 M | 0.015 | **1.65** | [Hugging Face](https://huggingface.co/brownvc/R3GAN2-CIFAR10) |
| **R3GAN2** | FFHQ 256×256 | Pixel | 27 M | 0.18 | **2.19** | [Hugging Face](https://huggingface.co/brownvc/R3GAN2-FFHQ-256x256) |

\*Includes 0.62 TFLOPs for the frozen FLUX.2 AE decode (generator alone is 0.02–0.11 TFLOPs). ImageNet FID uses ADM reference statistics.

## Setup

### Base environment (`main` and `optimized`)

Tested with Python 3.12, PyTorch 2.11 (`cu128`), and CUDA 12.8/12.9:

```bash
git clone https://github.com/brownvc/R3GAN2.git
cd R3GAN2
# Install PyTorch 2.11 (cu128) + torchvision, then core dependencies:
pip install numpy scipy pillow click psutil tqdm requests tensorboard diffusers
# Additional packages for full 21-metric evaluation (evaluate_checkpoint.py):
pip install scikit-learn pytorch-fid gdown git+https://github.com/openai/CLIP.git
```

### Additional setup for `optimized`

```bash
git checkout optimized
export CUTLASS_DIR=/path/to/cutlass                # required for custom CUTLASS kernels
export R3GAN_KERNEL_CACHE=~/.cache/r3gan/kernels   # optional cache override

# Recommended: prebuild kernels before multi-GPU training (avoids NCCL timeouts during JIT)
python R3GAN/kernels/prebuild.py --arch sm100      # sm80 | sm86 | sm89 | sm90 | sm100 | sm120
```

## Sampling

```bash
# Generate 16 images (random class per seed for conditional checkpoints)
python generate.py --checkpoint r3gan2-imagenet256-s-3111325-0.085.pkl --seeds 0-15 --outdir out

# Generate a specific class (e.g., ImageNet class 207)
python generate.py --checkpoint r3gan2-imagenet256-s-3111325-0.085.pkl --seeds 0-7 --class 207 --outdir out

# Save raw normalized latents (.npy) without loading the FLUX.2 autoencoder
python generate.py --checkpoint r3gan2-imagenet256-s-3111325-0.085.pkl --seeds 0-99 --latents --outdir latents
```

Use `--ema-std` to select a specific EMA when a checkpoint packs several. For ImageNet-256 checkpoints, generated 32×32×32 latents are decoded with the frozen [FLUX.2 [dev] autoencoder](https://huggingface.co/black-forest-labs/FLUX.2-dev) (downloaded separately via `diffusers` under its license; set `HF_TOKEN` if needed).

## Dataset Preparation

Use [`dataset_tool.py`](dataset_tool.py) to prepare pixel and latent datasets:

- **Pixel space (CIFAR-10, FFHQ-256):** Convert into a standard StyleGAN/EDM2 image folder or `.zip` archive (with `dataset.json` for class labels) and train with `--mirror=1`:
  ```bash
  python dataset_tool.py convert --source=/path/to/raw_images --dest=/path/to/dataset.zip \
      --resolution=256x256 --transform=center-crop-dhariwal
  ```
- **Latent space (ImageNet-256):**
  1. Convert RGB images to 256×256 (`--transform=center-crop-dhariwal`), then encode them **and** their horizontal mirrors (`--mirror`) with the FLUX.2 autoencoder into 64-channel posterior `(mean, std)` tensors (`32×32×32` latent space). Use `--mirror=0` during latent training:
     ```bash
     python dataset_tool.py encode --encoder=flux2 --mirror \
         --source=/path/to/imagenet256.zip --dest=/path/to/imagenet256_flux2.zip
     ```
     (`train.py` accepts `.zip`/folder datasets as well as the contiguous `r3gan_latent_mmap_v1` mmap directory format.)
  2. Pass `--latent-stats=imagenet_stats.npz` (precomputed and included in this repo; for custom datasets, recompute via `python dataset_tool.py stats --source=/path/to/latents.zip --dest=latent_stats.npz`). Latents are standardized to mean `0`, std `0.5`.

## Training

Exact paper hyperparameters are built into `--preset` (see Table E.1 in the paper):

```bash
# ImageNet 256×256 (FLUX.2 latents) — presets: ImageNet-S | ImageNet-M | ImageNet-L
python train.py --outdir=runs --data=/path/to/imagenet_latents \
    --latent-stats=imagenet_stats.npz --preset=ImageNet-S \
    --gpus=4 --batch=4096 --cond=1 --mirror=0 --kimg=3000000

# CIFAR-10 (pixel space)
python train.py --outdir=runs --data=/path/to/cifar10.zip \
    --preset=CIFAR10 --gpus=8 --batch=512 --cond=1 --mirror=1 --kimg=200000

# FFHQ 256×256 (pixel space, Config C)
python train.py --outdir=runs --data=/path/to/ffhq256.zip \
    --preset=FFHQ --gpus=8 --batch=256 --cond=0 --mirror=1 --kimg=80000
```

- **Microbatching:** Use `--g-batch-gpu` and `--d-batch-gpu` to fit GPU memory via gradient accumulation.
- **Resuming:** Pass `--resume=1` to resume the latest run in `--outdir` in place, or `--resume=/path/to/network.pkl`.
- **Reference compute:** ImageNet-S takes ~5 days on 4× B200; M ~4 days and L ~7 days on 8× B200; CIFAR-10 ~1 day and FFHQ ~2 days on 8× RTX PRO 6000 Blackwell.

## Post-hoc EMA & Evaluation

Training saves Power EMA snapshots (`training/phema.py`, which provides `solve_posthoc_coefficients` for post-hoc reconstruction at any averaging horizon $\sigma_{\text{rel}}$ without retraining).

**Full 21-metric checkpoint evaluation** (`evaluate_checkpoint.py` — Inception FID/KID, sFID, DINOv2 FID/KID/PRDC, CLIP FID/KID/PRDC, ADM Precision/Recall, VGG16 Precision/Recall):

```bash
# Download published reference sets (ADM & dgm-eval) and cache feature extractors
python evaluate_checkpoint.py --download /path/to/refs

# Evaluate an ImageNet-256 checkpoint over 5 fresh seeds (100–104)
python evaluate_checkpoint.py --checkpoint r3gan2-imagenet256-s-3111325-0.085.pkl \
    --data /path/to/imagenet256.zip \
    --pr-real /path/to/refs/VIRTUAL_imagenet256_labeled.npz \
    --dino-real /path/to/refs/imagenet256.zip/imagenet256/train \
    --seed 100 --num-runs 5 --gpus 4
```

**Asynchronous training-run evaluation** (`async_eval.py` — tracks `fid50k_full`, per-stage magnitudes, and sample grids across `runs/.../snapshots/`):

```bash
python async_eval.py --run-dir runs/00000-... --data /path/to/imagenet256.zip \
    --gpus 4 --ema-stds 0.05 0.1 0.15 0.2
```

## Architecture & Optimization Overview

### Codebase Layout

| Path | Description |
| --- | --- |
| `R3GAN/MagnitudePreservingLayers.py` | Row-wise $\ell_2$ forced weight norm, weight centering, MP-LReLU, bounded residual gains |
| `R3GAN/Networks.py` | Symmetric ConvNet generator/discriminator, feed-forward heads, explicit D VJP (`optimized`) |
| `R3GAN/Resamplers.py` | Phase-based pixel shuffle/unshuffle resampling with binomial Nyquist-null filter |
| `R3GAN/Trainer.py` | RpGAN loss and $R_1$/$R_2$ gradient penalties |
| `R3GAN/kernels/` | *(`optimized` only)* CUTLASS/CUDA kernels, explicit VJP ops, `install_kernels`, `prebuild.py` |
| `training/` | Training loop, non-leaking augmentations, Power EMA, dataset & encoder wrappers |

### Training Throughput (`optimized` branch)

Compute-only step time for **ImageNet-S** at effective batch size 1024 on 1× NVIDIA B200 (Table E.2; TF32 disabled):

| Implementation | Step (ms) | Speedup | $R_1$ Speedup | $R_1$ Share | Peak Mem (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Naive FP32 PyTorch | 19,087.9 | 1.0× | 1.0× | 66.4% | 101.2 |
| + Explicit BF16/FP32 mixed precision | 2,850.4 | 6.7× | 9.3× | 48.1% | 112.0 |
| + Explicit discriminator VJP | 1,025.0 | 18.6× | 69.8× | 17.7% | 106.5 |
| + Custom CUDA/CUTLASS kernels | **318.4** | **60.0×** | **209.2×** | **19.0%** | **86.0** |

Speedups over naive PyTorch on the same GPU range from **14×** (RTX A6000, L40S) and **17×** (RTX PRO 6000 Blackwell) to **24×** (A100 80GB), **31×** (H100 80GB), and **60×** (B200). `training_loop.py` installs kernels automatically; for standalone usage:

```python
from R3GAN.kernels import install_kernels
install_kernels(G.cuda(), D.cuda())  # optional: vjp_recompute=True to lower peak memory
```

To run the validation suite on `optimized`:

```bash
pytest R3GAN/kernels                                        # host/CPU checks
bash R3GAN/kernels/tests/run_all.sh                         # GPU kernel test batteries (--quick for short run)
bash R3GAN/kernels/tests/run_sm100_release_gate.sh --gpus 2 # full release gate, parity & DDP tests (--expect-cc any for non-B200)
```

## Licenses & External Assets

- **Code:** `<YOUR_CODE_LICENSE>` (training infrastructure builds on NVIDIA StyleGAN2-ADA / EDM2 / R3GAN; see file headers).
- **Pretrained Weights:** ImageNet models under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/); FFHQ model under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
- **Datasets & Autoencoder (not redistributed):** ImageNet (non-commercial research), FFHQ (CC BY-NC-SA 4.0), CIFAR-10, and the [FLUX.2 [dev] autoencoder](https://huggingface.co/black-forest-labs/FLUX.2-dev) (non-commercial license).

## Citation

```bibtex
@inproceedings{huang2026magnitude,
  title     = {Magnitude-preserving Discriminators Enable Efficient {GAN}s},
  author    = {Huang, Nick Yiwen and Woodleigh, Jackson and Gokaslan, Aaron and Yi, Xinjie and Tompkin, James},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  url       = {https://openreview.net/forum?id=fnr7DvbHE3}
}
```
