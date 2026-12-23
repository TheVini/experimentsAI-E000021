# E000009 — Quaternion vs real layers, parameter-matched, on CIFAR-10

Status: **concluded** · Concluded on: 2026-12-20 · ERS at conclusion: 2.05 · ERS at last commit: 2.05 · Total processing time: 01:28:05 (all runs in `logs/runs.jsonl`, smoke tests included)

## 1. Intention and hypothesis

Quaternion layers (Hamilton-product weight sharing) use one quarter of the parameters of a real layer of the same width and are reported to match or beat real networks, but many comparisons match width, not parameters, which favours the quaternion model, and the benefit may come from the weight-sharing structure rather than from quaternion algebra (see References).
This experiment compares quaternion layers with real layers at **matched parameter count**, under equal tuning and 10 seeds, in the same small CNN used in E000001-E000007.

- **Primary question (H1):** the mean CIFAR-10 test accuracy of `quat` (quaternion layers, same widths as the real baseline, about 1/4 of the parameters in the swapped layers) differs from that of `real_half` (real layers at half width, the **parameter-matched** real network) by at least **1.0 pp** (two-sided).
- **H0 (equivalence version):** |difference| ≥ 1.0 pp rejected only if TOST at α = 0.05 (margin ±1.0 pp) shows equivalence; otherwise "inconclusive".
- **Confirmatory family (Holm, 3 comparisons, treatment minus reference):** (1) `quat` vs `real_half` (primary, matched parameters); (2) `quat_w2` vs `real` (quaternion at double width, parameter count close to the real baseline); (3) `quat` vs `real` (same width, 1/4 of the parameters).
- **Pre-registered on 2026-12-20**, by the git commit whose message starts with `E000009 pre-registration`, before any run (a one-epoch smoke test per arm may follow it; logged, counted, results unused).

## 2. Methodology

### 2.1 Data
CIFAR-10, torchvision download (about 163 MB), 50k train / 10k test; standardization; random crop (reflect-pad 4) + horizontal flip on GPU. Tuning on a fixed 45k/5k split (permutation seed 12345); final runs on the full 50k train, evaluated once on the 10k test set after the last epoch.

### 2.2 Model and arms
CNN of E000001-E000007: conv 64-64-128-128 (3×3, BN, ReLU, max-pool after blocks 2-4) → global average pool → Linear(128,256)+BN+ReLU → Linear(256,256)+BN+ReLU → Linear(256,10). **Swapped layers:** convs 2-4 and the two head layers. The first conv (3 input channels) and the final classifier are real in every arm; BatchNorm is the ordinary real BatchNorm in every arm; no quaternion-specific normalization or initialization beyond variance-matched Gaussian weights.

| Arm | Swapped layers | Widths (convs; head) | Role |
|---|---|---|---|
| `real` | real | 64-64-128-128; 256 | baseline |
| `quat` | quaternion (Hamilton block weight; channels ordered [real, i, j, k]) | 64-64-128-128; 256 | same width, ≈ ¼ of the parameters in swapped layers |
| `real_half` | real | 32-32-64-64; 128 | **parameter-matched control** for `quat` |
| `quat_w2` | quaternion | 128-128-256-256; 512 | parameter count close to `real` |

Exact parameter counts are reported in the results. Quaternion layers are implemented as ordinary convolutions/linear maps with a Hamilton block weight built from the four component tensors on every forward pass; this is **slower in eager PyTorch** than a hand-written kernel would be, so no speed claim is made.

**Parameter counts** (whole network / the swapped layers only): `real` 362 954 / 356 864; `quat` 95 690 / 89 600; `real_half` 92 394 / 89 344; `quat_w2` 369 546 / 357 376. `quat` and `real_half` differ by 3.6% in total parameters; `quat_w2` and `real` by 1.8%.
**Implementation note (before any run):** the model is not converted to channels-last memory format in any arm (5-D quaternion weight tensors cannot be); inputs stay channels-last. This was found by the smoke test and applies equally to all arms.

### 2.3 Training and tuning
AdamW + one-cycle (15% warm-up), batch 256, bf16, channels-last. Tuning: 12 random-search trials per arm (lr log-U[3e-4, 1e-2], weight decay log-U[1e-5, 1e-1], head init multiplier log-U[0.1, 3]), trial *i* identical across arms, 15 epochs, one tuning seed (1000), selection by validation accuracy. Final: 30 epochs, seeds 0-9, best configuration per arm.

### 2.4 Metrics
**Primary (one):** test accuracy (%) after the last epoch. **Secondary:** parameter counts, seconds per run, divergences.

### 2.5 Procedure
Tune 4 arms (48 trials) → 10 final seeds per arm → `scripts/analyze.py`. Diverged runs are scored at chance (10%) and counted; no run is discarded; every run is in `logs/runs.jsonl`.

### 2.6 Statistics
Per arm: mean ± std, 95% t-interval. Each comparison of the family: Welch two-sample t-test (two-sided), difference with 95% CI, Cohen's d (pooled SD), Holm over the 3 comparisons, TOST margin ±1.0 pp. Interpretation fixed in advance: Holm-significant and |Δ| ≥ 1.0 pp → difference; TOST significant → equivalent; neither → inconclusive.

### 2.7 Reproduce
```bash
cd experiments/E000009-quaternion-layers
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.8 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0, torchvision 0.29.2 (see `uv.lock`). Not bit-deterministic.

