# E000002 — Walsh-Hadamard transform layers vs dense layers on CIFAR-10

Status: **concluded** · Concluded on: 2026-12-19 · ERS at conclusion: 2.23 · ERS at last commit: 2.23 · Total processing time: 1.2 h (all runs in `logs/runs.jsonl`, smoke tests included)

## 1. Intention and hypothesis

A Walsh-Hadamard transform (WHT) is a fixed orthogonal ±1 matrix that can be applied with n·log2(n) additions and no
multiplications. Layers of the form `D2·H·D1` (or `D3·H·D2·H·D1`, ACDC-style), with fixed H and learnable diagonals D,
have O(n) parameters instead of O(n²). Prior work uses WHT layers to replace 1×1 convolutions or attention output projections
(see References), and structured-matrix work (butterfly, Monarch) compares structured and dense layers at matched compute.
This experiment asks a narrow question under a strict protocol: **in an otherwise identical small CNN, how much CIFAR-10
accuracy is lost when the two 256-wide head layers are replaced by WHT layers with ~100× fewer head parameters, and is a
WHT layer better than a plain low-rank layer with the same parameter count?**

- **H1:** the mean test accuracy of the WHT-head network differs from that of the dense-head network by at least
  **1.0 percentage point** (minimum effect of interest, two-sided).
- **H0 (equivalence version):** |Δ| ≥ 1.0 pp is rejected only if TOST at α = 0.05 shows the true difference lies inside ±1.0 pp;
  otherwise the result is "inconclusive".
- **H2 (secondary, confirmatory in the same Holm family):** the same statement for `wht2` and for `lowrank` against `dense`.
- **Exploratory:** `wht2` vs `lowrank` (same parameter count) — reported with Welch p and d, not corrected.
- **Pre-registered on 2026-12-19**, by the git commit whose message starts with `E000002 pre-registration` on branch
  `exp/E000002-wht-layers`, before any tuning or final run. A 1-epoch speed smoke test may precede it; it is logged and counted
  in processing time, and its accuracy is not used.

## 2. Methodology

### 2.1 Data
CIFAR-10 (50 000 train / 10 000 test, torchvision download, checksum verified by torchvision). Per-channel normalization,
reflect-pad-4 random crop + horizontal flip. Tuning uses a fixed 45 000/5 000 split (permutation seed 12345); the test set is
used only by the final runs.

### 2.2 Models
Shared convolutional trunk (conv3×3 64-64-128-128 with BN/ReLU, pooling, global average pool → 128 features), then two head
layers of width 256 (each followed by BatchNorm and ReLU) and a linear classifier 256 → 10. Arms:

| Arm | Head layer (applied twice: 128 → 256, 256 → 256) | Weights per head layer |
|---|---|---|
| `dense` (baseline) | Linear | 32 768 and 65 536 |
| `wht` | `D2 · H · D1 · pad(x)`, H fixed orthonormal WHT | 2n = 512 (D1 acts on 128 padded inputs) |
| `wht2` | `D3 · H · D2 · H · D1 · pad(x)` (ACDC-style) | 3n = 768 |
| `lowrank` | Linear(d_in, 2) → Linear(2, d_out), rank 2 | 768 (layer 1), 1 024 (layer 2) ≈ wht2 |

**Matching.** This experiment matches **parameters** (`lowrank` to `wht2`), not operations: a dense head layer costs 2·d_in·d_out
operations, a WHT layer n·log2(n) additions + k·n multiplications (analytic count for a fast WHT; here H is applied as a fixed
256×256 matmul on GPU, so measured wall-clock does not reflect the fast algorithm and is reported only as secondary).
Trunk, classifier, schedule and epochs are identical across arms.

### 2.3 Parameters
AdamW, OneCycle schedule (15% warm-up), batch 256, bf16 autocast, channels-last. Tuned with the same space for all arms:
peak learning rate log-U[3e-4, 1e-2], weight decay log-U[1e-5, 1e-1], head-init multiplier log-U[0.1, 3]
(dense/low-rank weight std = multiplier/√fan_in; WHT diagonal std = multiplier). **Equal tuning budget:** 12 random-search
trials per arm, trial *i* uses the same sampled values in every arm (sampler seed 20261219), 15 epochs on the 45k/5k split,
one seed (1000), selection by validation accuracy. Final runs: 30 epochs. See `configs/search_space.yaml`.

### 2.4 Metrics
**Primary (one):** CIFAR-10 test accuracy (%) after the last epoch of the final run. **Secondary:** head parameter counts,
seconds per run, divergence count, tuning spread.

### 2.5 Procedure
Tune 4 arms (48 trials) → run each arm's best configuration with 10 seeds (0-9) on the full training set, test once at the end →
`scripts/analyze.py`. Diverged runs are scored at chance (10%) and counted; no run is discarded; all runs, including failures,
are in `logs/runs.jsonl`.

### 2.6 Statistics
Per arm: mean ± std over seeds and 95% t-interval. Each treatment arm vs `dense`: Welch two-sample t-test (two-sided), difference
with 95% CI, Cohen's d (pooled SD). **Confirmatory family = 3 comparisons** (`wht`, `wht2`, `lowrank` vs `dense`), Holm-corrected
at α = 0.05; TOST with margin ±1.0 pp for each. Fixed interpretation: Holm-significant and |Δ| ≥ 1 pp → difference; TOST significant →
equivalent; neither → inconclusive. Everything else is exploratory.

### 2.7 Reproduce
```bash
cd experiments/E000002-wht-layers
uv sync --frozen && bash scripts/reproduce.sh
```
Expected outputs: `results/summary.md`, `results/summary.json`, `results/accuracy.png`.

### 2.8 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver
621.01 (CUDA 13.5 supported); RTX 3060 12 GB; uv 0.14.0; Python 3.12; versions in `uv.lock` (torch 2.16.0). Not bit-deterministic.

