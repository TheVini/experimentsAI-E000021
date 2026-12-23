# E000007 — Ternary-weight training from scratch vs full precision (CIFAR-10)

Status: **concluded** · Concluded on: 2026-12-20 · ERS at conclusion: 2.53 · ERS at last commit: 2.53 · Total processing time: 01:24:33 (all runs in `logs/runs.jsonl`, smoke tests included)

## 1. Intention and hypothesis

Ternary weights ({−1, 0, +1} times a scale, 1.58 bits each) trained from scratch with a straight-through estimator are reported to lose little or no accuracy against full precision (TWN, TTQ, BitNet b1.58),
mostly at billion-parameter language-model scale or with the authors' own tuning (see References). This experiment tests, at small scale, whether a CNN with ternary weights in all layers except the first convolution and the final classifier
matches a full-precision CNN under equal tuning and 10 seeds, and what widening the ternary network buys back.

- **H1:** the CIFAR-10 test accuracy of the main treatment (`absmean`, BitNet-b1.58-style quantizer) differs from the full-precision baseline `fp` by at least **1.0 pp** (two-sided).
- **H0 (equivalence version):** |difference| ≥ 1.0 pp rejected only if TOST at α = 0.05 (margin ±1.0 pp) shows equivalence; otherwise "inconclusive".
- **Confirmatory family (Holm, 3 comparisons vs `fp`):** `absmean`, `twn` (TWN quantizer), `absmean_w15` (A1: absmean ternary with every layer 1.5× wider).
- **Pre-registered on 2026-12-20**, by the git commit whose message starts with `E000007 pre-registration`, before any run (no smoke test or tuning exists before that commit).

## 2. Methodology

### 2.1 Data
CIFAR-10, torchvision download (about 163 MB), 50k train / 10k test; standardization; random crop (reflect-pad 4) + horizontal flip on GPU. Tuning on a fixed 45k/5k split (permutation seed 12345); final runs on the full 50k train, evaluated once on the 10k test set after the last epoch.

### 2.2 Model and arms
Same CNN as E000001-E000004: conv 64-64-128-128 (3×3, BN, ReLU, max-pool after blocks 2-4) → global average pool → Linear(128,256)+BN+ReLU → Linear(256,256)+BN+ReLU → Linear(256,10).
| Arm | Weights of conv 2-4 and of the two head layers (5 layers) | First conv and final classifier | Width |
|---|---|---|---|
| `fp` (baseline) | full precision | full precision | 1× |
| `twn` | ternary, TWN: threshold 0.7·mean\|w\| per tensor, scale = mean of the kept \|w\| | full precision | 1× |
| `absmean` (main treatment) | ternary, absmean: scale γ = mean\|w\| per tensor, weights = γ·clip(round(w/γ), −1, 1) | full precision | 1× |
| `absmean_w15` (A1) | as `absmean` | full precision | 1.5× in every layer |

Latent full-precision weights are kept and updated by the optimizer; the forward pass uses the quantized weights, the backward pass a straight-through estimator (gradient passes to the latent weights unchanged). Activations are not quantized (bf16 autocast).
Batch normalization after every layer is kept in full precision. The memory the ternary weights would need at inference is reported (1.58 bits per ternary weight); no packed-ternary kernel is written, so **speed is not claimed**, only accuracy and storage.

### 2.3 Training and tuning
AdamW + one-cycle (15% warm-up), batch 256, bf16, channels-last. Tuning: 12 random-search trials per arm (lr log-U[3e-4, 1e-2], weight decay log-U[1e-5, 1e-1], head init multiplier log-U[0.1, 3]), trial *i* identical across arms, 15 epochs, one tuning seed (1000), selection by validation accuracy. Final: 30 epochs, seeds 0-9, best configuration per arm. Weight decay acts on the latent weights.

### 2.4 Metrics
**Primary (one):** test accuracy (%) after the last epoch. **Secondary:** seconds per run (training with quantization in eager PyTorch, no inference speed), divergences, number of ternary vs full-precision weights, estimated weight memory.

### 2.5 Procedure
Tune 4 arms (48 trials) → 10 final seeds per arm → `scripts/analyze.py`. Diverged runs are scored at chance (10%) and counted; no run is discarded; every run is in `logs/runs.jsonl`.

### 2.6 Statistics
Per arm: mean ± std, 95% t-interval. Each other arm vs `fp`: Welch two-sample t-test (two-sided), difference with 95% CI, Cohen's d (pooled SD), Holm over the 3 comparisons, TOST margin ±1.0 pp. Interpretation fixed in advance: Holm-significant and |Δ| ≥ 1.0 pp → difference; TOST significant → equivalent; neither → inconclusive.

### 2.7 Reproduce
```bash
cd experiments/E000007-ternary-weights
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.8 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0, torchvision 0.29.2 (see `uv.lock`). Not bit-deterministic.

