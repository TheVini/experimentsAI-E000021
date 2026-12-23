# E000014 — Max-plus layer as a parallel residual branch next to a dense layer (CIFAR-10)

Status: **concluded** · Concluded on: 2026-12-20 · ERS at conclusion: 1.93 · ERS at last commit: 1.93 · Total processing time: 01:20:32 (all runs in `logs/runs.jsonl`, smoke tests included)

Follow-up of E000001, where replacing the dense head by max-plus layers cost 3.89 pp and a hybrid (max-plus then dense) cost 1.94 pp. `derived_from`: E000001.

## 1. Intention and hypothesis

E000001 replaced dense layers by max-plus (tropical) layers. Literature on hybrid linear-morphological networks suggests that morphological layers help when added to, not substituted for, linear ones [1-3]. This experiment adds the max-plus layer as a **parallel branch** next to each dense head layer (`y = relu(BN(Wx)) + BN(maxplus(x))`) and asks whether it improves on the dense head, controlling for the extra parameters and operations by a second dense branch.

- **H1 (confirmatory family of 2, Holm):** the mean CIFAR-10 test accuracy of the dense + max-plus head differs by at least **1.0 pp** from (i) the plain dense head, (ii) the parameter- and op-matched dense + dense head (two-sided).
- **H0 (equivalence version):** a difference beyond the margin is rejected only if TOST at α = 0.05 (margin ±1.0 pp) shows the true difference lies inside it; otherwise "inconclusive".
- **Exploratory (uncorrected):** gated max-plus branch (A1) vs dense and vs dense + dense; dense + dense vs dense.
- **Pre-registered on 2026-12-20**, by the git commit whose message starts with `E000014 pre-registration`, before any tuning or final run (a 1-epoch smoke test per arm preceded it; logged, counted, accuracy unused).

## 2. Methodology

### 2.1 Data
CIFAR-10 (50 000 train / 10 000 test, per-channel normalization, reflect-pad-4 random crop + flip, on GPU), downloaded on first use (about 163 MB). Tuning uses a fixed 45k/5k split (permutation seed 12345); the test set only in final runs.

### 2.2 Models
Shared trunk of E000001-E000013 (conv 64-64-128-128, BatchNorm, ReLU, max-pool after blocks 2-4, global average pooling), a 2-layer head of width 256, a full-precision linear classifier.

| Arm | Each head layer computes |
|---|---|
| `dense` (baseline) | `relu(BN(W x))` |
| `dense+dense` (control) | `relu(BN(W₁ x)) + relu(BN(W₂ x))` |
| `dense+tropical` (treatment) | `relu(BN(W x)) + BN(max_i(x_i + T_ji) + b_j)` |
| `dense+tropical_gate` (A1) | `relu(BN(W x)) + g · BN(maxplus(x))`, `g` a learnable scalar initialised at 0 |

`dense+dense` and `dense+tropical` have identical parameter counts and identical counted operations (2·in·out per branch: multiply + accumulate, or add + compare); the max-plus branch is not differentiated by the mean-field trick, the max routes the gradient to the arg-max edge (as E000001). Operation counts are analytic.

### 2.3 Training and tuning
AdamW, OneCycle (15% warm-up), batch 256, bf16, channels-last. **Equal budget:** 12 random-search trials per arm, trial *i* identical across arms (sampler seed 20261219): lr log-U[3e-4, 1e-2], weight decay log-U[1e-5, 1e-1], head-init multiplier log-U[0.1, 3]; 15 epochs on the 45k/5k split, seed 1000, selection by validation accuracy. Final: 30 epochs, full train set, seeds 0-9, last-epoch test accuracy, best configuration per arm.

### 2.4 Metrics
**Primary (one):** CIFAR-10 test accuracy (%) after the last epoch. **Secondary:** seconds per run (the max-plus branch is unfused eager PyTorch; time is reported, not interpreted), divergences, tuning spread.

### 2.5 Statistics
Per arm: mean ± std, 95% t-interval. Confirmatory comparisons (treatment minus baseline): Welch two-sided, 95% CI, Cohen's d (pooled SD), Holm over 2, TOST margin ±1.0 pp. Diverged runs are scored at chance (10%) and counted; no run is discarded; every run is in `logs/runs.jsonl`. Rule fixed in advance: Holm-significant and |Δ| ≥ 1.0 pp → difference; TOST significant → equivalent; neither → inconclusive.

### 2.6 Reproduce
```bash
cd experiments/E000014-maxplus-parallel-branch
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.7 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0 (see `uv.lock`). Not bit-deterministic.

