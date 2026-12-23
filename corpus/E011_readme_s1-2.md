# E000011 — Muon vs AdamW for wavelet-KAN and ternary-weight networks (CIFAR-10)

Status: **concluded** · Concluded on: 2026-12-20 · ERS at conclusion: 2.60 · ERS at last commit: 2.60 · Total processing time: 02:18:10 (all runs in `logs/runs.jsonl`, smoke tests included)

Follow-up of E000003 (Wav-KAN head), E000005 (Muon) and E000007 (ternary weights). `derived_from`: E000005.

## 1. Intention and hypothesis

E000005 found that Muon beats a tuned AdamW in a small transformer. E000003 and E000007 used AdamW only. Both architectures have properties that could change the answer: ternary networks train latent full-precision weights through a straight-through estimator, and the Wav-KAN head has per-edge amplitude, translation and scale parameters. This experiment asks whether the optimizer effect (Muon minus AdamW) on CIFAR-10 accuracy is non-zero in each of three network families and whether it differs between them.

- **H1 (confirmatory family of 3, Holm):** for each family (dense-head CNN `mlp`, Wav-KAN-head CNN `kan`, ternary CNN `tern`), the mean CIFAR-10 test accuracy with Muon differs from that with AdamW by at least **1.0 pp** (two-sided).
- **H0 (equivalence version):** a difference beyond the margin is rejected only if TOST at α = 0.05 (margin ±1.0 pp) shows the true difference lies inside it; otherwise "inconclusive".
- **Exploratory (not confirmatory):** whether the Muon effect in `kan` and `tern` differs from that in `mlp` (difference of differences).
- **Pre-registered on 2026-12-20**, by the git commit whose message starts with `E000011 pre-registration`, before any tuning or final run (a 1-epoch smoke test per arm may precede it; logged, counted, accuracy unused).

## 2. Methodology

### 2.1 Data
CIFAR-10 (50 000 train / 10 000 test, per-channel normalization, reflect-pad-4 random crop + horizontal flip, on GPU), downloaded on first use (about 163 MB). Tuning uses a fixed 45k/5k split (permutation seed 12345); the test set only in final runs.

### 2.2 Models (same trunk for all)
Conv 64-64-128-128 (BatchNorm, ReLU, 2×2 max-pool after blocks 2-4), global average pooling, a 2-layer head, a linear classifier; channels-last, bf16 autocast.
- `mlp`: dense head of width 256 with BatchNorm and ReLU (E000003 baseline).
- `kan`: Wav-KAN head of width 128 (Mexican-hat wavelet per edge, learnable amplitude, translation and log-scale; E000003; parameter count matched to the dense head).
- `tern`: conv2-4 and both head layers ternary (BitNet b1.58 absmean quantizer, straight-through estimator; E000007); first conv and classifier full precision.

### 2.3 Optimizers (the treatment)
- **AdamW:** one AdamW on all parameters (decoupled weight decay on all, as E000003/E000007).
- **Muon:** Muon (Newton-Schulz, 5 steps, Nesterov momentum 0.95, quintic coefficients of Jordan et al.; update scaled by max(1, rows/cols)^½; decoupled weight decay) on conv2-4 kernels (reshaped to out × in·k·k), dense head weights, and the Wav-KAN amplitude matrices; for `tern` it updates the latent full-precision weights. AdamW (β = 0.9, 0.999, no weight decay, separate learning rate `aux_lr`) on everything else: first conv, classifier, BatchNorm, biases, KAN translation and scale parameters.
Both use the same OneCycle-shaped schedule (15% warm-up from lr/25, cosine to lr/25e4) implemented explicitly for every arm, so the E000003/E000007 `OneCycleLR` momentum cycling is not used (AdamW β₁ = 0.9 fixed): E000011 numbers are not directly comparable with E000003/E000007 absolute values.

### 2.4 Tuning (equal budget)
12 random-search trials per arm, 15 epochs on the 45k/5k split, one seed (1000), selection by validation accuracy. Shared sampler seed 20261219 and trial *i* uses the same draws across arms of the same optimizer. AdamW: lr log-U[3e-4, 1e-2], weight decay log-U[1e-5, 1e-1], head init multiplier log-U[0.1, 3]. Muon: lr log-U[2e-3, 2e-1], weight decay log-U[1e-5, 1e-1], head init multiplier log-U[0.1, 3] and additionally `aux_lr` log-U[3e-4, 1e-2]. **Known asymmetry:** Muon has one more hyperparameter than AdamW (the same arrangement as E000005); the learning-rate ranges are centred on each optimizer's usual scale.
Final runs: 30 epochs, full train set, 10 seeds (0-9), last-epoch test accuracy, best configuration per arm.

### 2.5 Metrics
**Primary (one):** CIFAR-10 test accuracy (%) after the last epoch. **Secondary:** seconds per run (Muon is implemented in eager PyTorch; time is reported, not interpreted), divergences, tuning spread.

### 2.6 Statistics
Per arm: mean ± std, 95% t-interval. Confirmatory comparisons (treatment minus baseline): `mlp_muon − mlp_adamw`, `kan_muon − kan_adamw`, `tern_muon − tern_adamw`: Welch two-sided, 95% CI, Cohen's d (pooled SD), Holm over the 3, TOST margin ±1.0 pp. Diverged runs are scored at chance (10%) and counted; no run is discarded; all runs are in `logs/runs.jsonl`. Interpretation fixed in advance: Holm-significant and |Δ| ≥ 1.0 pp → difference; TOST significant → equivalent; neither → inconclusive. The difference-of-differences is exploratory and uncorrected.

### 2.7 Reproduce
```bash
cd experiments/E000011-muon-kan-ternary
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.8 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0 (see `uv.lock`). Not bit-deterministic.

