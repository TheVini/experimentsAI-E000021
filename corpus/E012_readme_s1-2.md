# E000012 — Wavelet-KAN vs MLP on tabular and scientific regression benchmarks

Status: **concluded** · Concluded on: 2026-12-20 · ERS at conclusion: 2.43 · ERS at last commit: 2.43 · Total processing time: 02:20:40 (all runs in `logs/runs.jsonl`, smoke tests included)

Follow-up of E000003 (where the wavelet-KAN reduced function-fitting error 2.6-14× on three synthetic functions and lost 2.5 pp as a CIFAR-10 head). `derived_from`: E000003.

## 1. Intention and hypothesis

E000003's function-fitting win came from three hand-made synthetic functions. This experiment tests whether the advantage of a Wav-KAN over a parameter-matched MLP holds on (a) two real tabular regression datasets and (b) four closed-form physics formulas of the kind used in symbolic-regression benchmarks (Feynman-style), under the same strict protocol.

- **H1 (confirmatory family of 6 tasks, Holm):** for each task, the geometric-mean test nRMSE of the small Wav-KAN differs from that of the parameter-matched small MLP by at least **10%** (two-sided, on log nRMSE).
- **H0 (equivalence version):** a difference beyond ±10% is rejected only if TOST at α = 0.05 (margin ±ln 1.10) shows the true ratio lies inside it; otherwise "inconclusive".
- **Ablation family A1 (6 more comparisons, separate Holm):** the same comparison at about 4× the parameters (`wav_l` vs `mlp_l`).
- **Pre-registered on 2026-12-20**, by the git commit whose message starts with `E000012 pre-registration`, before any tuning or final run (a 200-step smoke test per task and arm preceded it; logged, counted, results unused except to check parameter matching and speed).

## 2. Methodology

### 2.1 Data
- `california`: California Housing (20 640 rows, 8 features, median house value), via `sklearn.datasets.fetch_california_housing` (downloaded on first use, about 1.9 MB); split 14 448 / 3 096 / 3 096 (train / validation / test, fixed permutation seed 777).
- `diabetes`: scikit-learn bundled diabetes (442 rows, 10 features, disease progression); split 309 / 66 / 67.
- `gauss`, `relmom`, `coulomb`, `planck`: noise-free closed-form formulas on uniformly sampled inputs (5 000 / 1 000 / 5 000): Gaussian density exp(−θ²/2σ²)/(σ√2π) (θ∈[−2,2], σ∈[0.5,2]); relativistic momentum m·v/√(1−v²) (m∈[1,5], v∈[0.1,0.9]); Coulomb q₁q₂/r² (each in [1,5]); Planck-type ω³/(e^(ω/T)−1) (ω∈[0.5,5], T∈[0.5,3]). Inputs are rescaled to [−1, 1]; real-data features are standardized with training statistics; every target is standardized with training statistics.

### 2.2 Models
Two hidden layers and a linear output, no BatchNorm in the MLP. `mlp`: SiLU, width 64 (`_s`) or 128 (`_l`). `wav`: two Wav-KAN layers (Mexican-hat wavelet per edge with learnable amplitude, translation and log-scale; BatchNorm without affine on each layer input as in E000003), with the hidden width chosen per task so that the parameter count is closest to the MLP's (matched within about 2%; exact counts reported per task).

### 2.3 Training and tuning
Full-batch AdamW, cosine schedule to zero, 1 500 steps, fp32. **Equal budget:** 12 random-search trials per (task, arm): lr log-U[1e-3, 3e-2], weight decay log-U[1e-6, 1e-2], init multiplier log-U[0.1, 3]; trial *i* uses identical values across arms (sampler seed 20261219); training seed 1000; selection by validation nRMSE. Final runs: seeds 0-9, best configuration per (task, arm), test nRMSE after the last step (no early stopping).

### 2.4 Metrics
**Primary (one):** test nRMSE (RMSE of the standardized target), analysed as log nRMSE. **Secondary:** seconds per run (the Wav-KAN is implemented in eager PyTorch; time is reported, not interpreted), divergences, tuning spread.

### 2.5 Procedure
Tune all (task, arm) → 10 final seeds per (task, arm) → `scripts/analyze.py`. Diverged runs are scored at nRMSE 10 and counted; no run is discarded; every run is in `logs/runs.jsonl`.

### 2.6 Statistics
Per family: Welch two-sample t-test on log nRMSE (`wav` vs `mlp`), 95% CI on the geometric ratio, Cohen's d (pooled SD on log scale), Holm over the 6 tasks, TOST margin ±ln 1.10. Rule fixed in advance: Holm-significant and |ln ratio| ≥ ln 1.10 → difference; TOST significant → equivalent; neither → inconclusive. No pooling across tasks (tasks are the unit of generalization; a meta-analysis is not pre-registered).

### 2.7 Reproduce
```bash
cd experiments/E000012-wavkan-regression
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.8 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0, scikit-learn (see `uv.lock`). Not bit-deterministic.

