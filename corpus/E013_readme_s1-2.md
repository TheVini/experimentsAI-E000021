# E000013 — Ternary Walsh-Hadamard head vs full-precision WHT and ternary dense heads (CIFAR-10)

Status: **concluded** · Concluded on: 2026-12-20 · ERS at conclusion: 2.30 · ERS at last commit: 2.30 · Total processing time: 01:45:31 (all runs in `logs/runs.jsonl`, smoke tests included)

Combines E000002 (Walsh-Hadamard layers) and E000007 (ternary weights). `derived_from`: E000002.

## 1. Intention and hypothesis

A Walsh-Hadamard transform (WHT) layer `D2·H·D1` has a fixed ±1 matrix H and only two learnable diagonals; with ternary diagonals (values in {−1, 0, +1} times one scale) the whole layer needs no multiplications (only additions, sign flips and masking) and about 1.58 bits per diagonal entry. E000002 found the full-precision WHT head loses 0.9 pp against a dense head with 39× fewer head parameters (inconclusive against the ±1 pp margin). This experiment asks whether ternarizing the WHT diagonals costs further accuracy, and how the ternary WHT head compares with a ternary dense head, the natural low-precision alternative (E000007).

- **H1 (confirmatory family of 3, Holm):** the mean CIFAR-10 test accuracy of (i) `wht_tern` vs `wht`, (ii) `wht2_tern` vs `wht2`, (iii) `wht2_tern` vs `dense_tern` differs by at least **1.0 pp** (two-sided).
- **H0 (equivalence version):** a difference beyond the margin is rejected only if TOST at α = 0.05 (margin ±1.0 pp) shows the true difference lies inside it; otherwise "inconclusive".
- **Exploratory (uncorrected):** `wht_tern` vs `dense`, `wht2_tern` vs `dense`, `wht_tern` vs `dense_tern`, `wht2` vs `dense`.
- **Pre-registered on 2026-12-20**, by the git commit whose message starts with `E000013 pre-registration`, before any tuning or final run (a 1-epoch smoke test per arm preceded it; logged, counted, accuracy unused).

## 2. Methodology

### 2.1 Data
CIFAR-10 (50 000 train / 10 000 test, per-channel normalization, reflect-pad-4 random crop + flip, on GPU), downloaded on first use (about 163 MB). Tuning uses a fixed 45k/5k split (permutation seed 12345); the test set only in final runs.

### 2.2 Models
Shared trunk of E000001-E000012 (conv 64-64-128-128, BatchNorm, ReLU, max-pool after blocks 2-4, global average pooling; full precision), a 2-layer head of width 256 (`Layer → BatchNorm → ReLU`, twice), a full-precision linear classifier.

| Arm | Head layer | Head parameters (layer 1 / 2) |
|---|---|---|
| `dense` | Linear, full precision (reference) | 32 768 + 256 / 65 536 + 256 |
| `dense_tern` | Linear with absmean-ternary weights (E000007 quantizer, STE) | same count, ternary |
| `wht` | `D2·H·D1·pad(x)`, H fixed orthonormal WHT, diagonals full precision (E000002) | 2n = 512 + bias each |
| `wht_tern` | same, diagonals absmean-ternary (STE) | 512, ternary |
| `wht2` | `D3·H·D2·H·D1·pad(x)` (ACDC-style) | 3n = 768 |
| `wht2_tern` | same, ternary diagonals | 768, ternary |

The absmean quantizer rounds each diagonal vector to {−1, 0, +1} times its mean absolute value (one scale per diagonal); a straight-through estimator passes gradients to the latent full-precision diagonals. The scale does not matter for accuracy because BatchNorm follows each layer. Biases are full precision. **Storage:** reported analytically (ternary entries at log₂3 ≈ 1.58 bits; full precision at 32 bits).

### 2.3 Training and tuning
AdamW, OneCycle (15% warm-up), batch 256, bf16, channels-last. **Equal budget:** 12 random-search trials per arm, trial *i* identical across arms (sampler seed 20261219): lr log-U[3e-4, 1e-2], weight decay log-U[1e-5, 1e-1], head-init multiplier log-U[0.1, 3]; 15 epochs on the 45k/5k split, seed 1000, selection by validation accuracy. Final: 30 epochs, full train set, seeds 0-9, last-epoch test accuracy, best configuration per arm.

### 2.4 Metrics
**Primary (one):** CIFAR-10 test accuracy (%) after the last epoch. **Secondary:** seconds per run (the transform is a dense matmul on the GPU; no speed claim), divergences, tuning spread, analytic head storage.

### 2.5 Statistics
Per arm: mean ± std, 95% t-interval. Confirmatory comparisons (treatment minus baseline) as in H1: Welch two-sided, 95% CI, Cohen's d (pooled SD), Holm over 3, TOST margin ±1.0 pp. Diverged runs are scored at chance (10%) and counted; no run is discarded; every run is in `logs/runs.jsonl`. Rule fixed in advance: Holm-significant and |Δ| ≥ 1.0 pp → difference; TOST significant → equivalent; neither → inconclusive.

### 2.6 Reproduce
```bash
cd experiments/E000013-ternary-wht-head
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.7 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0 (see `uv.lock`). Not bit-deterministic.

