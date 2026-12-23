# E000017 — Poincaré-ball head with tuned curvature, clipping radius and Riemannian optimizer vs Euclidean head (CIFAR-100)

Status: **concluded** · Concluded on: 2026-12-21 · ERS at conclusion: 2.35 · ERS at last commit: 2.35 · Total processing time: 00:59:44 (all runs in `logs/runs.jsonl`, smoke tests included)

Follow-up of E000006, where a Poincaré-ball head with fixed curvature c = 1, fixed clipping radius 2.3 and AdamW was 3.59 pp worse than a Euclidean head (F-016) and the E000006 write-up listed tuning curvature, radius and the class-point optimizer as the next step. `derived_from`: E000006.

## 1. Intention and hypothesis

E000006 tuned only learning rate, weight decay and head initialization. Reports of hyperbolic gains rely on curvature-aware training: learnable or tuned curvature and Riemannian optimizers matter, and curvature c = 1 has been reported as suboptimal [1, 2]. This experiment gives the hyperbolic head the same effort as the baseline: both arms tune five hyperparameters, and one hyperbolic arm updates the class points with a Riemannian optimizer.

- **H1 (confirmatory family of 2, Holm):** the mean CIFAR-100 fine-class test accuracy of (i) the hyperbolic head with tuned curvature and clipping radius (`hyp`) and (ii) the same head with Riemannian Adam on the class points (`hyp_riem`) differs from the Euclidean head with tuned clipping radius and logit temperature (`euclid`) by at least **1.0 pp** (two-sided).
- **H0 (equivalence version):** a difference of 1.0 pp or more is rejected only if TOST at α = 0.05 (margin ±1.0 pp) shows the true difference lies inside it; otherwise "inconclusive".
- **Exploratory (not corrected):** `hyp_riem` vs `hyp` (value of the Riemannian optimizer); comparison with E000006's fixed-setting results (descriptive, different experiment); superclass accuracy and share of mistakes inside the correct superclass; selected curvature and radius.
- **Pre-registered on 2026-12-21**, by the git commit whose message starts with `E000017 pre-registration`, before any tuning or final run (a one-epoch smoke test per arm preceded it; logged and counted; accuracy unused).

## 2. Methodology

### 2.1 Data
CIFAR-100 (Krizhevsky 2009), 50k train / 10k test, torchvision files copied from E000006's local `data/` folder (no new download). Training target: the 100 fine labels; the 20 coarse labels are used only for the secondary evaluation. Per-channel standardization, random crop (reflect-pad 4) and horizontal flip on GPU. Tuning on a fixed 45k/5k split (permutation seed 12345); final runs on the full 50k train, evaluated once on the 10k test set after the last epoch.

### 2.2 Model (shared trunk; only the head differs)
Trunk: conv 64-64-128-128 with BatchNorm and ReLU, max-pool after blocks 2-4, global average pool (about 0.29M parameters), then `Linear(128, 64)` + BatchNorm1d, then **norm clipping** of the 64-d embedding to radius R (every arm), then the classifier:

| Arm | Classifier |
|---|---|
| `euclid` (baseline) | `Linear(64, 100)` with logits multiplied by a temperature τ (tuned) |
| `hyp` | exponential map at the origin with curvature c (tuned), Poincaré multinomial logistic regression [Ganea et al. 2018]; class points `p_k = expmap0(z_k)` with z_k a tangent parameter, AdamW on all parameters |
| `hyp_riem` | as `hyp`, but the 100 class points are parameters inside the ball, updated by Riemannian Adam: gradient rescaled by the inverse metric ((1 − c‖p‖²)²/4), Adam moments on that gradient (no transport of moments), step by the exponential map at p, then projection into the ball; same learning-rate schedule as the other parameters; no weight decay on p |

### 2.3 Training and tuning
AdamW + OneCycle (15% warm-up), batch 256, bf16 for the trunk (head in fp32), channels-last; 15 epochs for tuning, 30 for final runs. **12 random-search trials per arm with five hyperparameters each** (equal budget, shared sampler seed 20261219; trial *i* uses the same five quantile draws in every arm): learning rate log-U[3e-4, 1e-2], weight decay log-U[1e-5, 0.1], head init multiplier log-U[0.1, 3], clipping radius R log-U[0.5, 4], and a fifth draw mapped to curvature c log-U[0.1, 2] in the hyperbolic arms and to temperature τ log-U[0.3, 3] in `euclid`. One tuning seed (1000), selection by validation accuracy. Final runs: seeds 0-9 with the best configuration of each arm. Diverged runs are scored at chance.

### 2.4 Metrics
**Primary (one):** fine-class test accuracy (%) after the last epoch. **Secondary:** superclass accuracy of the predicted class, share of mistakes inside the correct superclass, seconds per run.

### 2.5 Statistics
Per arm: mean ± std, 95% t-interval. Confirmatory (treatment minus `euclid`): Welch two-sided, 95% CI, Cohen's d (pooled SD), Holm over 2, TOST margin ±1.0 pp. Rule fixed in advance: Holm-significant and |Δ| ≥ 1.0 pp → difference; TOST significant → equivalent; neither → inconclusive. Every run is in `logs/runs.jsonl`; no run is discarded.

### 2.6 Reproduce
```bash
cd experiments/E000017-hyperbolic-head-tuned
uv sync --frozen && bash scripts/reproduce.sh
```
Downloads CIFAR-100 (about 161 MB) on first use if `data/` is absent.

### 2.7 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0 (see `uv.lock`). Not bit-deterministic.

