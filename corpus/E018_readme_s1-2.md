# E000018 — Deep reservoir computing vs a trained GRU on sequence prediction tasks

Status: **concluded** · Concluded on: 2026-12-21 · ERS at conclusion: 2.25 · ERS at last commit: 2.25 · Total processing time: 00:07:49 (all runs in `logs/runs.jsonl`, smoke tests included)

New direction in the queue (no earlier experiment of this project is its parent): deep echo state networks (random recurrent layers, only a ridge readout trained) against a recurrent network trained by gradient descent. `derived_from`: none.

## 1. Intention and hypothesis

Reservoir computing trains only a linear readout, which is cheap; stacking reservoirs ("deep" ESN) is reported to enrich time-scales and to compete with gated RNNs on some benchmarks [1, 2], although comparisons are sensitive to tuning and state augmentation [3]. We ask whether, under an equal tuning budget and a comparable number of recurrent units, a 3-layer deep reservoir (i) beats a trained GRU and (ii) beats a single reservoir of the same total size, on four synthetic sequence tasks.

- **H1 (confirmatory family of 8: 2 pairs × 4 tasks, Holm over all 8):** for each task, the geometric-mean ratio of test nRMSE between the deep ESN (`desn`) and (a) the trained GRU (`gru`) and (b) the single-layer ESN (`esn`) differs from 1 by at least **10%** (two-sided).
- **H0 (equivalence version):** a ratio outside [0.909, 1.10] is rejected only if TOST at α = 0.05 (margin ±ln 1.10 on the log ratio) shows equivalence; otherwise "inconclusive".
- **Exploratory (not corrected):** seconds per run; trained-parameter counts; pooled direction over tasks.
- **Pre-registered on 2026-12-21**, by the git commit whose message starts with `E000018 pre-registration`, before any tuning or final run (a smoke test of one trial per task and arm preceded it; logged and counted; scores unused).

## 2. Methodology

### 2.1 Tasks (synthetic, generated deterministically from fixed seeds, no download)
All tasks use one continuous sequence of 10 000 steps: train [0, 5 000), validation [5 000, 7 000), test [7 000, 10 000), inputs standardized by train statistics, state carried across the splits, first 200 training steps discarded as washout for the reservoirs.
1. `narma10`: 10th-order NARMA system identification; input u ~ U[0, 0.5], target y(t).
2. `mackey_glass`: Mackey-Glass (τ = 17, Euler dt 0.1, sampled every 1 time unit); input x(t), target x(t + 40).
3. `lorenz`: Lorenz-63 (RK4, dt 0.01, sampled every 0.05); input (x, y, z), target x(t + 16 steps = 0.8 time units).
4. `memory30`: input u ~ U[−1, 1], target u(t − 30) (memory capacity).
The data are fixed per task; seeds vary only the model initialization. Test statistics therefore describe variation over initialization for these particular sequences, not over data draws (see threats).

### 2.2 Arms
| Arm | Model | Trained parameters |
|---|---|---|
| `esn` | one leaky reservoir of 300 tanh units (density 0.1, spectral radius ρ), ridge readout on [state, 1] | 301 |
| `desn` | three stacked leaky reservoirs of 100 units (300 total); layer 1 reads the input, layer l reads layer l−1 (scale `inter_scale`); ridge readout on all states + 1 | 301 |
| `gru` | GRU, hidden 64, linear head; AdamW, cosine schedule, 1 500 steps, batch 32, windows of 100 steps (first 20 not in the loss), gradient clipping | about 12 900 (13 300 for Lorenz) |

The `gru` is not matched in trained parameters (it has about 43× more) but in order of magnitude of recurrent state (64 vs 300 units); this is the usual design of such comparisons and a stated asymmetry.

### 2.3 Tuning (equal budget)
12 random-search trials per (task, arm), shared sampler seed 20261219, trial *i* uses the same five quantile draws in every arm, one initialization seed (1000), selection by validation nRMSE. `esn`: ρ U[0.3, 1.4], input scale log-U[0.05, 2], leak rate log-U[0.1, 1], ridge λ log-U[1e-9, 0.1]. `desn`: the same four plus inter-layer scale log-U[0.1, 2]. `gru`: lr log-U[1e-3, 0.03], weight decay log-U[1e-6, 0.1], clip norm log-U[0.1, 10]. The arms thus have 4, 5 and 3 hyperparameters (a stated asymmetry). Final runs: initialization seeds 0-9 with the best configuration per (task, arm).

### 2.4 Metrics
**Primary (one per task):** test nRMSE = RMSE / std of the test target, after the last training step. **Secondary:** seconds per run, trained parameters, diverged runs (scored 1.0, the nRMSE of predicting the mean).

### 2.5 Statistics
Analysis on log nRMSE per task and pair: Welch two-sided, 95% CI of the geometric ratio, Cohen's d (pooled SD of the logs), Holm over the 8 confirmatory comparisons, TOST margin ±ln 1.10. Rule fixed in advance: Holm-significant and |ln ratio| ≥ ln 1.10 → difference (the lower nRMSE wins); TOST significant → equivalent; neither → inconclusive. Every run is in `logs/runs.jsonl`; no run is discarded.

### 2.6 Reproduce
```bash
cd experiments/E000018-deep-reservoir-vs-rnn
uv sync --frozen && bash scripts/reproduce.sh
```
No download.

### 2.7 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB (GRU only; reservoirs run on CPU in float64); uv 0.14.0; Python 3.12; torch 2.16.0 (see `uv.lock`). Not bit-deterministic for the GRU.

