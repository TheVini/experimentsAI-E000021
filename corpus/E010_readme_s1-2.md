# E000010 — Modern Hopfield retrieval layer vs softmax attention in a small transformer (Tiny Shakespeare)

Status: **concluded** · Concluded on: 2026-12-20 · ERS at conclusion: 2.03 · ERS at last commit: 2.03 · Total processing time: 00:31:30 (all runs in `logs/runs.jsonl`, smoke tests included)

## 1. Intention and hypothesis

Ramsauer et al. (2020) show that the update rule of a modern continuous Hopfield network is one step of transformer softmax attention, and propose a Hopfield layer that can iterate the retrieval update and learn the inverse temperature β. A single step is exactly attention, so any practical difference must come from the learnable β or from iterating the update.
This experiment tests, in a 0.84M-parameter character-level GPT under equal tuning and 10 seeds, whether (a) a learnable β and (b) extra retrieval iterations change the test loss relative to standard attention.

- **H1:** the mean test loss (nats per character) of `hop1`, `hop2` and `hop3` each differs from `attn` by at least **0.02 nats** (two-sided).
- **H0 (equivalence version):** |difference| ≥ 0.02 nats rejected only if TOST at α = 0.05 (margin ±0.02 nats) shows equivalence; otherwise "inconclusive".
- **Confirmatory family (Holm, 3 comparisons vs `attn`):** `hop1`, `hop2`, `hop3`.
- **Pre-registered on 2026-12-20**, by the git commit whose message starts with `E000010 pre-registration`, before any run (a 100-step smoke test per arm may follow it; logged, counted, loss unused).

## 2. Methodology

### 2.1 Data
Tiny Shakespeare (Karpathy, char-rnn), 1 115 394 characters, vocabulary 65, downloaded on first use by `src/data.py` from `raw.githubusercontent.com/karpathy/char-rnn` (about 1.1 MB). Contiguous split 90/5/5% train/validation/test. Validation only for tuning, the test split only in final runs. Loss = cross-entropy in nats/character over non-overlapping 128-character windows covering the split.

### 2.2 Model and arms
Same GPT as E000005/E000008: 4 layers, d = 128, 4 heads (head dimension 32), context 128, pre-LayerNorm, GELU MLP (4×), dropout 0.1, learned positional embeddings, untied output head, no biases in linear layers, normal(0, 0.02) init, about 0.84M parameters. Only the attention operation differs:

| Arm | Attention operation (causal, per head) |
|---|---|
| `attn` (baseline) | softmax(q Kᵀ / √32) V, fused PyTorch scaled-dot-product attention |
| `hop1` | softmax(β q Kᵀ) V with a learnable β per head and layer (parameterised as exp(log β), init 1/√32): attention with a learnable scale |
| `hop2` | one extra retrieval iteration: q ← softmax(β q Kᵀ) K (state stays in key space), then output softmax(β q Kᵀ) V |
| `hop3` | two extra retrieval iterations |

The Hopfield arms use an explicit (unfused) implementation, so they are slower than `attn` for implementation reasons; seconds per run are reported but not interpreted as an algorithmic cost. β is excluded from weight decay. Parameter counts are equal except for 16 extra scalars (4 heads × 4 layers) in the Hopfield arms.

### 2.3 Training and tuning
AdamW for every arm (decoupled weight decay on the 16 block matrices only), batch 64 × 128 characters, bf16 autocast, linear warm-up over 5% of steps then cosine decay to 10% of peak. Same steps for every arm. **Equal budget:** 12 random-search trials per arm over learning rate (log-U[1e-4, 1e-2]), weight decay (log-U[1e-3, 0.3]) and β₂ (U[0.9, 0.999]), trial *i* identical across arms; tuning 750 steps, one seed (1000), selection by validation loss; final runs 1 500 steps, seeds 0-9, best configuration per arm.

### 2.4 Metrics
**Primary (one):** test loss (nats/character) after the last step (no early stopping). **Secondary:** seconds per run, divergences, tuning spread. (The learned β values are not recorded: the pre-registration draft mentioned them, but the training code does not export them; dropped before any run.)

### 2.5 Procedure
Tune 4 arms (48 trials) → 10 final seeds per arm → `scripts/analyze.py`. Diverged runs (non-finite loss) are scored at 10 nats and counted; no run is discarded; every run is in `logs/runs.jsonl`.

### 2.6 Statistics
Per arm: mean ± std over seeds, 95% t-interval. Each other arm vs `attn`: Welch two-sample t-test (two-sided), difference with 95% CI, Cohen's d (pooled SD), Holm over the 3 comparisons, TOST margin ±0.02 nats. Interpretation fixed in advance: Holm-significant and |Δ| ≥ 0.02 → difference; TOST significant → equivalent; neither → inconclusive.

### 2.7 Reproduce
```bash
cd experiments/E000010-hopfield-attention
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.8 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0 (see `uv.lock`). Not bit-deterministic.

