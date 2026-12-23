# E000001 — Tropical (max-plus) layer vs dense layer on CIFAR-10

Status: **concluded** (ERS approved by the author) · Concluded on: 2026-12-19 · ERS at conclusion: 2.13 · ERS at last commit: 2.13 · Total processing time: 1.3 h (all runs in `logs/runs.jsonl`, including smoke tests)

## 1. Intention and hypothesis

Tropical (max-plus) layers replace multiply-accumulate with add-and-max, so they need no
multiplications and are piecewise-linear by construction. They are rarely used in practice,
and reports on their trainability and accuracy are scattered. This experiment asks whether,
in an otherwise identical small CNN, replacing the dense hidden layers of the classifier head
by max-plus layers changes CIFAR-10 test accuracy at equal operation count and equal tuning budget.

- **H1:** the mean test accuracy of the tropical-head network differs from that of the dense-head
  network by at least **1.0 percentage point** (minimum effect of interest, two-sided).
- **H0 (equivalence version):** |Δ| ≥ 1.0 pp is rejected only if TOST at α = 0.05 shows
  the true difference lies inside ±1.0 pp; otherwise the result is "inconclusive".
- **Pre-registered on 2026-12-19**, before any tuning or final run, by the git commit whose message
  starts with `E000001 pre-registration` on branch `exp/E000001-tropical-vs-dense`.
  (Only a 1-epoch speed smoke test, `--stage smoke`, may precede the first tuning run; it is logged
  in `logs/runs.jsonl` and counted in processing time, and its accuracy is not used.)

## 2. Methodology

### 2.1 Data
CIFAR-10 (Krizhevsky 2009), 50 000 train / 10 000 test, downloaded by torchvision, MIT-like research
use. Per-channel normalization. Training augmentation: reflect-pad-4 random crop + horizontal flip.
Tuning uses a fixed 45 000 / 5 000 train/validation split (permutation seed 12345); the test set is
touched only by the final runs. Checksums are those verified by torchvision.

### 2.2 Models
Shared convolutional trunk, identical for all arms: conv3×3(64)-BN-ReLU, conv3×3(64)-BN-ReLU-pool,
conv3×3(128)-BN-ReLU-pool, conv3×3(128)-BN-ReLU-pool, global average pool → 128 features.
Then a 2-layer head of width 256 and a linear classifier (256 → 10).

| Arm | Head layers |
|---|---|
| `dense` (baseline) | Linear → BN → ReLU, twice |
| `tropical` (treatment) | max-plus → BN, twice (no ReLU: max-plus is already non-linear) |
| `tropical_nonorm` (ablation A1) | max-plus, twice, no BN |
| `hybrid` (ablation A2) | max-plus → BN, then Linear → BN → ReLU |

Max-plus layer: `y_j = max_i (x_i + W_ji) + b_j`. **Compute matching:** both layer types have the same
shapes and the same counted operations per example, 2·d_in·d_out (dense: multiplies + adds;
max-plus: adds + comparisons), so the two swappable layers cost 2·128·256 + 2·256·256 = 196 608 ops
per example in every arm, trunk and classifier unchanged. Same epochs, same batch size. Because a naive
max-plus kernel is slower in wall-clock than a cuBLAS matmul, **mean training seconds per run are reported
for every arm** as a secondary result; no wall-clock-matched comparison is part of the confirmatory analysis.
Parameter counts are identical (weights + biases of the same shapes).

### 2.3 Parameters
AdamW, OneCycle schedule (15% warm-up, cosine decay), batch 256, bf16 autocast, channels-last.
Tuned (same search space for all arms): peak learning rate log-U[3e-4, 1e-2], weight decay log-U[1e-5, 1e-1],
head-weight init multiplier log-U[0.1, 3] (weight std = multiplier / √fan_in).
**Equal tuning budget:** 12 random-search trials per arm; trial *i* uses the same sampled values in every
arm (sampler seed 20261219); 15 epochs on the 45k/5k split with one seed (1000); selection by validation
accuracy. Epochs for final runs: 30. Full table in `configs/search_space.yaml`.

### 2.4 Metrics
**Primary (one):** CIFAR-10 test accuracy (%) after the last epoch of the final run (no early stopping,
no checkpoint selection). **Secondary:** training seconds per run, divergence count, tuning-trial spread.

### 2.5 Procedure
1. Tune each of the four arms (48 trials). 2. Run the best configuration of each arm with **10 seeds**
(0–9) on the full training set, evaluating on the test set once at the end. 3. Analyze with
`scripts/analyze.py`. A run that diverges (non-finite loss) is scored at chance (10%) and counted;
no run is discarded. All runs, including failures, are in `logs/runs.jsonl`.

### 2.6 Statistics
Per arm: mean ± std over seeds and 95% t-interval. Comparison of each treatment arm with `dense`:
Welch two-sample t-test on accuracy (two-sided), difference with 95% CI, Cohen's d with pooled SD.
**Confirmatory family = 3 comparisons** (`tropical`, `tropical_nonorm`, `hybrid` vs `dense`); p-values
are **Holm-corrected** over this family at α = 0.05. **TOST** with margin ±1.0 pp is reported for each
comparison (equivalence if both one-sided p < 0.05). Interpretation rules fixed in advance:
Holm-significant and |Δ| ≥ 1 pp → difference; TOST significant → equivalent; neither → inconclusive.
No other tests are confirmatory; anything else is labelled exploratory.

### 2.7 Reproduce
```bash
cd experiments/E000001-tropical-vs-dense
uv sync --frozen && bash scripts/reproduce.sh
```
Expected outputs: `results/summary.md`, `results/summary.json`, `results/accuracy.png`. Observed runtime: about 1.3 h on the machine below (48 tuning trials of 15 epochs, 40 final runs of 30 epochs). The one-command path has been run stage by stage, not yet from a fresh clone.

### 2.8 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS;
NVIDIA driver 621.01 (CUDA 13.5 supported by the driver; PyTorch ships its own CUDA runtime); RTX 3060 12 GB;
uv 0.14.0; Python 3.12; package versions and hashes in `uv.lock`. Not bit-deterministic (cuDNN
non-deterministic kernels), seeds fix initialization, data order and augmentation.

