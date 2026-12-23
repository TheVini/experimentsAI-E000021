# E000006 — Poincaré-ball vs Euclidean classifier head on CIFAR-100 (fine labels, superclass structure)

Status: **concluded** · Concluded on: 2026-12-20 · ERS at conclusion: 2.28 · ERS at last commit: 2.28 · Total processing time: 01:15:55 (all runs in `logs/runs.jsonl`, smoke tests included)

## 1. Intention and hypothesis

Hyperbolic (Poincaré-ball) classifiers are proposed for data with a hierarchical label structure, as CIFAR-100 has (100 classes in 20 superclasses). Reports of gains over Euclidean heads are
mixed: some papers find gains, some find that clipped hyperbolic heads only match Euclidean ones, and fair re-comparisons in few-shot learning find no advantage (see References).
This experiment compares, under equal tuning and 10 seeds, a Poincaré-ball multinomial logistic regression head with a Euclidean linear head on the same CNN trunk.

- **H1:** mean CIFAR-100 fine-class test accuracy of the hyperbolic head (`hyp`) differs from the Euclidean head (`euclid`) by at least **1.0 pp** (two-sided).
- **H0 (equivalence version):** |difference| ≥ 1.0 pp rejected only if TOST at α = 0.05 (margin ±1.0 pp) shows equivalence; otherwise "inconclusive".
- **Confirmatory family (Holm, 3 comparisons vs `euclid`):** `hyp`, `hyp_noclip` (A1: no feature clipping), `euclid_wide` (A2: a wider Euclidean head with parameters closer to `hyp`).
- **Secondary, exploratory (not corrected):** superclass accuracy of the predicted fine class, and the share of mistakes that stay within the correct superclass (does the geometry make mistakes "more hierarchical"?).
- **Pre-registered on 2026-12-19**, by the git commit whose message starts with `E000006 pre-registration`, before any tuning or final run (a one-epoch smoke test per arm preceded it; logged, counted, results unused).

## 2. Methodology

### 2.1 Data
CIFAR-100 (Krizhevsky 2009), torchvision download (about 161 MB), 50k train / 10k test. Training target: the 100 fine labels. Coarse labels (20 superclasses, read from the dataset's own pickle) are used only for the secondary evaluation. Per-channel standardization, random crop (reflect-pad 4) + horizontal flip on GPU. Tuning on a fixed 45k/5k split (permutation seed 12345); final runs on the full 50k train, evaluated once on the 10k test set after the last epoch.

### 2.2 Model (shared for all arms, only the head's geometry differs)
Conv trunk 64-64-128-128 (3×3, BN, ReLU, max-pool after blocks 2-4), global average pool → 128 features → **embedding** Linear(128, d) + BatchNorm1d → classifier.

| Arm | Embedding d | Classifier | Head parameters |
|---|---|---|---|
| `euclid` (baseline) | 64 | Linear(64, 100) | 14 884 |
| `hyp` (treatment) | 64 | optional clip → expmap₀ (c = 1) → Poincaré MLR (Ganea et al. 2018): per class a point p_k = expmap₀(z_k) and a normal a_k, logits as in their eq. 25 | 21 184 |
| `hyp_noclip` (A1) | 64 | as `hyp` without clipping | 21 184 |
| `euclid_wide` (A2) | 96 | Linear(96, 100) | 22 276 |

Clipping (Khrulkov et al. 2020): embedding vectors are rescaled to norm ≤ 2.3 before the exponential map. Curvature fixed at c = 1. Points are projected to norm ≤ (1 − 0.004) for float32 stability. Hyperbolic parts are computed in float32 outside bf16 autocast. Hyperbolic parameters (z_k, a_k) are trained with ordinary AdamW in their Euclidean parametrization (no Riemannian optimizer); this is a design choice and a limitation. The hyperbolic head has more parameters than `euclid` by construction (two vectors per class), which is why `euclid_wide` is included.

### 2.3 Training and tuning
AdamW + one-cycle schedule (15% warm-up), batch 256, bf16 autocast (hyperbolic head in float32), channels-last. Tuning: 12 random-search trials per arm over lr (log-U[3e-4, 1e-2]), weight decay (log-U[1e-5, 1e-1]) and classifier init multiplier (log-U[0.1, 3]); trial *i* has the same sampled values in every arm; 15 epochs, one tuning seed (1000), selection by validation accuracy. Final: 30 epochs, seeds 0-9, best configuration per arm.

### 2.4 Metrics
**Primary (one):** fine-class test accuracy (%) after the last epoch (no early stopping). **Secondary:** superclass accuracy of the predicted class, share of mistakes inside the correct superclass, seconds per run, divergences, tuning spread.

### 2.5 Procedure
Tune 4 arms (48 trials) → 10 final seeds per arm → `scripts/analyze.py`. Diverged runs (non-finite loss) are scored at chance (1% fine accuracy) and counted. No run is discarded; every run is in `logs/runs.jsonl`.

### 2.6 Statistics
Per arm: mean ± std, 95% t-interval. Each other arm vs `euclid`: Welch two-sample t-test (two-sided), difference with 95% CI, Cohen's d (pooled SD), Holm correction over the 3 comparisons, TOST margin ±1.0 pp. Interpretation fixed in advance: Holm-significant and |Δ| ≥ 1.0 pp → difference; TOST significant → equivalent; neither → inconclusive.

### 2.7 Reproduce
```bash
cd experiments/E000006-hyperbolic-head
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.8 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0, torchvision 0.29.2 (see `uv.lock`). Not bit-deterministic.

