# E000020 — Hadamard and orthogonal convolution initializations vs He initialization on a CIFAR-10 CNN

Status: **concluded** · Concluded on: 2026-12-21 · ERS at conclusion: 2.30 · ERS at last commit: 2.30 · Total processing time: 01:36:22 (all runs in `logs/runs.jsonl`, smoke tests included)

New direction in the queue (no earlier experiment of this project is its parent); it reuses E000007's CIFAR-10 CNN, training recipe and tuning protocol with full-precision weights. `derived_from`: none.

## 1. Intention and hypothesis

Orthogonal initialization preserves signal norms through depth and is reported to help deep networks, mostly without normalization [1, 2]; Hadamard matrices are orthogonal, ±1-valued and cheap to store and apply, and we found no study of Hadamard-initialized convolutions. In a small CNN with BatchNorm the effect of the kernel initialization is expected to be small, and without BatchNorm it should matter more. We test both settings.

- **H1 (one confirmatory family of 4, Holm over all 4):** CIFAR-10 test accuracy of orthogonal-initialized (`orthogonal`) and Hadamard-initialized (`hadamard`) CNNs differs from He-initialized CNNs (`kaiming`) by at least **1.0 pp**, in the BatchNorm network (2 comparisons) and in the BatchNorm-free network (`*_nobn`, 2 comparisons); two-sided.
- **H0 (equivalence version):** a difference of 1.0 pp or more is rejected only if TOST at α = 0.05 (margin ±1.0 pp) shows the true difference lies inside it; otherwise "inconclusive".
- **Exploratory (not corrected):** `hadamard` vs `orthogonal`; seconds per run; tuned learning rates; share of diverged tuning trials per arm.
- **Pre-registered on 2026-12-21**, by the git commit whose message starts with `E000020 pre-registration`, before any tuning or final run (a one-epoch smoke test per arm preceded it; logged and counted; accuracy unused).

## 2. Methodology

### 2.1 Data
CIFAR-10 (Krizhevsky 2009), 50k train / 10k test, torchvision files copied from E000007's local `data/` folder (no new download). Per-channel standardization, random crop (reflect-pad 4) + horizontal flip on GPU. Tuning on a fixed 45k/5k split (permutation seed 12345); final runs on the full 50k train, evaluated once on the 10k test set after the last epoch.

### 2.2 Model and arms
E000007's full-precision CNN: conv 64-64-128-128 (3×3, ReLU, 2×2 max-pool after blocks 2-4), global average pooling, two head linears of width 256 (ReLU), classifier; about 0.55M parameters. BatchNorm after every conv and head linear (arms without suffix) or none (`*_nobn`, convs have biases). Head linears and classifier use E000007's initialization (normal, std = tuned multiplier / √fan_in) in **every** arm; only the four conv kernels differ:

| Arm | Conv kernel initialization (kernel viewed as an out × (in·9) matrix) |
|---|---|
| `kaiming` / `kaiming_nobn` | He normal, fan-in, ReLU gain: std √(2 / fan_in) |
| `orthogonal` / `orthogonal_nobn` | `torch.nn.init.orthogonal_` with gain √2 (rows or columns orthonormal × √2) |
| `hadamard` / `hadamard_nobn` | randomized Hadamard: rows of a Sylvester Hadamard matrix of order m = next power of two ≥ fan_in, columns randomly permuted and truncated to fan_in, rows multiplied by random signs, rows reused with fresh permutations if out > m; scaled by √(2 / fan_in). Rows have norm² 2 as in the other two schemes; truncation (fan_in = 27, 576, 576, 1 152 are not powers of two) makes rows only approximately orthogonal when fan_in < m |

The permutation and signs come from a generator seeded by the run seed, so each seed has its own initialization.

### 2.3 Training and tuning
AdamW + OneCycle (15% warm-up), batch 256, bf16, channels-last; 15 epochs for tuning, 30 for final runs. **12 random-search trials per arm**, shared sampler seed 20261219 (trial *i* identical across arms): lr log-U[3e-4, 0.01], weight decay log-U[1e-5, 0.1], head init multiplier log-U[0.1, 3]; one tuning seed (1000), selection by validation accuracy. Final runs: seeds 0-9 with the best configuration per arm. Diverged runs are scored at chance (10%) and counted.

### 2.4 Metrics
**Primary (one):** CIFAR-10 test accuracy (%) after the last epoch. **Secondary:** seconds per run, divergences, tuning spread.

### 2.5 Statistics
Per arm: mean ± std, 95% t-interval. Confirmatory (treatment minus its `kaiming` baseline of the same BatchNorm setting): Welch two-sided, 95% CI, Cohen's d (pooled SD), Holm over 4, TOST margin ±1.0 pp. Rule fixed in advance: Holm-significant and |Δ| ≥ 1.0 pp → difference; TOST significant → equivalent; neither → inconclusive. Every run is in `logs/runs.jsonl`; no run is discarded.

### 2.6 Reproduce
```bash
cd experiments/E000020-hadamard-orthogonal-init
uv sync --frozen && bash scripts/reproduce.sh
```
Downloads CIFAR-10 (about 163 MB) on first use if `data/` is absent.

### 2.7 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0 (see `uv.lock`). Not bit-deterministic.

