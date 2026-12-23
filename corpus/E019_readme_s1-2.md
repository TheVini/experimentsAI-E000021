# E000019 — Logarithmic-domain multiplicative layers vs dense layers on tabular and scientific regression

Status: **concluded** · Concluded on: 2026-12-21 · ERS at conclusion: 2.20 · ERS at last commit: 2.20 · Total processing time: 00:19:38 (all runs in `logs/runs.jsonl`, smoke tests included)

New direction in the queue (no earlier experiment of this project is its parent); it reuses the six regression tasks, the protocol and the parameter-matching rule of E000012. `derived_from`: none.

## 1. Intention and hypothesis

A product unit computes Π pᵢ^{wᵢ} = exp(Σ wᵢ log pᵢ): a dense map in the log domain followed by an exponential. It can represent multiplications and powers (Coulomb's law, relativistic momentum) with one unit, but is hard to train and needs positive inputs [1, 2]. We ask whether replacing the first hidden layer of a small MLP by log-domain multiplicative units helps on regression tasks, at equal parameter count and equal tuning budget.

- **H1 (two confirmatory families of 6 tasks each, Holm within a family):** per task, the geometric-mean ratio of test nRMSE between (primary) `logmul` and `mlp`, and (secondary) `logmix` and `mlp`, differs from 1 by at least **10%** (two-sided).
- **H0 (equivalence version):** a ratio outside [0.909, 1.10] is rejected only if TOST at α = 0.05 (margin ±ln 1.10 on the log ratio) shows equivalence; otherwise "inconclusive".
- **Exploratory (not corrected):** seconds per run; tuning medians; selected hyperparameters.
- **Pre-registered on 2026-12-21**, by the git commit whose message starts with `E000019 pre-registration`, before any tuning or final run (a 200-step smoke run per task and arm preceded it; logged and counted; scores unused).

## 2. Methodology

### 2.1 Tasks (identical to E000012)
Two real datasets: California Housing (20 640 rows, 8 features; scikit-learn download of about 1.9 MB, reused from E000012's local copy) and Diabetes (442 rows, 10 features; bundled with scikit-learn); and four closed-form physics formulas with 5 000 / 1 000 / 5 000 train / validation / test points: `gauss` (Gaussian density, 2 inputs), `relmom` (relativistic momentum m·v/√(1−v²), 2 inputs), `coulomb` (q₁q₂/r², 3 inputs) and `planck` (ω³/(e^{ω/T}−1), 2 inputs). Physics inputs are scaled to [−1, 1]; tabular features are standardized with train statistics; targets are standardized with train statistics. **Stated bias:** three of the four formula tasks are products or quotients of powers, the natural case for product units; this selection was inherited from E000012, not chosen for this experiment, and its effect is reported with the tabular tasks separated.

### 2.2 Arms (first hidden layer is the only difference)
| Arm | Network | Parameters (d = input size) |
|---|---|---|
| `mlp` | Dense(d,64)+SiLU → Dense(64,64)+SiLU → Linear(64,1) | ≈ 4.4-4.9k |
| `logmul` | LogMul(d,64) → Dense(64,64)+SiLU → Linear(64,1) | `mlp` + 2d (≤ +20) |
| `logmix` | [Dense(d,32)+SiLU ‖ LogMul(d,32)] → Dense(64,64)+SiLU → Linear(64,1) | `mlp` + 2d |

`LogMul(d_in, d_out)`: p_i = softplus(a_i x_i + c_i) + 10⁻³ (learned, strictly positive reparametrization of each input; a_i = 1, c_i = 0 at initialization), h_j = exp(clamp(Σ_i w_ji log p_i + b_j, −6, 6)), then a non-affine BatchNorm1d on the 64 (or 32) outputs. Initialization std of w: init-multiplier/√d_in.

### 2.3 Training and tuning
Full-batch AdamW, 1 500 steps, cosine schedule, fp32. **12 random-search trials per (task, arm)**, shared sampler seed 20261219 (trial *i* identical across arms): lr log-U[1e-3, 0.03], weight decay log-U[1e-6, 0.01], init multiplier log-U[0.1, 3]; one tuning seed (1000), selection by validation nRMSE. Final runs: seeds 0-9 with the best configuration per (task, arm), data split fixed (split seed 777). Diverged runs are scored at nRMSE 10 and counted.

### 2.4 Metrics
**Primary (one per task):** test nRMSE = RMSE / std of the train-standardized target after the last step. **Secondary:** seconds per run, parameter counts, diverged runs.

### 2.5 Statistics
Analysis on log nRMSE per task: Welch two-sided, 95% CI of the geometric ratio, Cohen's d (pooled SD of the logs), Holm within each family of 6 task comparisons, TOST margin ±ln 1.10. Rule fixed in advance: Holm-significant and |ln ratio| ≥ ln 1.10 → difference; TOST significant → equivalent; neither → inconclusive. Every run is in `logs/runs.jsonl`; no run is discarded.

### 2.6 Reproduce
```bash
cd experiments/E000019-log-domain-layers
uv sync --frozen && bash scripts/reproduce.sh
```
California Housing (about 1.9 MB) is downloaded on first use if `data/` is absent.

### 2.7 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0 (see `uv.lock`). Not bit-deterministic.

