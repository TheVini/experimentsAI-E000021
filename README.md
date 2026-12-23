# E000021 — Deterministic compaction of memory files: token cost vs protected-element retention

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000021 |
| Techniques | rule-based text compaction, prompt compression, tokenizer-based cost measurement |
| References | [1], [2], [3] |
| Pros / cons | + Rule-based compaction up to L3 is safe: 0 protected-element losses in 22 documents; Cheap, deterministic, CPU only / − Only about 4% token saving on already terse documents; No behavioural test with a model; Proxy tokenizers, one corpus |
| Potential benefits | A safe baseline and ceiling for compacting memory files before any model-based compression |
| Processing time | 00:00:01 |
| Conclusion | Rule-based compaction cuts a median 3.9% of tokens from 22 project documents with no loss of the protected elements we defined (code, numbers, negations), measured without running a model; random word dropping at the same budget breaks most documents |
| Concluded on | 2026-12-21 |
| Fields that may benefit | LLM tooling, prompt engineering |
| Relevance at conclusion | 2.15 |
| Relevance at last commit | 2.08 |
| DOI (Zenodo) | [10.5281/zenodo.25573001](https://doi.org/10.5281/zenodo.25573001) (all versions); v1.0.0: [10.5281/zenodo.25573002](https://doi.org/10.5281/zenodo.25573002) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000021](https://huggingface.co/datasets/Vigomba/experimentsAI-E000021) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-21 · ERS at conclusion: 2.15 · ERS at last commit: 2.08 · Total processing time: 00:00:01 (all runs in `logs/runs.jsonl`, smoke test included)

New research line (reducing prompt and memory token cost in coding-agent tools such as Claude Code); no earlier experiment is its parent. `derived_from`: none. It runs on the CPU only; the original plan also called for a local language model to measure instruction following, which is **not** part of this experiment (see 2.8).

## 1. Intention and hypothesis

Memory files and instruction files (CLAUDE.md-style) are re-sent on every turn, so every token in them is paid again and again. Prompt-compression methods such as LLMLingua remove tokens with a small language model and lose little on benchmark tasks [1], but they can drop exact directives, numbers or commands. The question here is how far plain, deterministic, rule-based compaction (whitespace, emphasis markers, articles, a phrase dictionary, filler words) can shrink real project documents **without touching a single protected element** (code, numbers, negation and modality words), compared with an unconstrained pruning baseline.

- **H1 (retention):** for the four rule-based levels L1-L4, every protected element of every document is retained (0 failures in 22 documents per level). Support is judged by the number of failures and the one-sided Clopper-Pearson upper bound of the failure rate.
- **H2 (confirmatory family of 3, Holm):** the median per-document reduction in tokens (tokenizer `o200k_base`) is above 2% for L2, above 3% for L3 and above 3% for L4 (one-sided Wilcoxon signed-rank against the threshold). The thresholds are deliberately modest: a 2-document smoke test of the code (described in 2.6) showed reductions of about 4% for L3, because the documents are already terse.
- **H3 (baseline, descriptive):** randomly dropping words at the same word budget as L3 fails to keep every protected element in most runs (fraction of the 220 runs that keep everything reported with an exact interval).
- **H0:** none of the above; "not supported" is reported as such. A result of "modest savings, no loss" is the expected outcome, and it is a result, not a failure.
- **Exploratory (not corrected):** differences between the two tokenizers, characters and words, per-document spread.
- **Pre-registered on 2026-12-21**, by the git commit whose message starts with `E000021 pre-registration`, before the final run (a smoke run on 2 documents had been done to test the code).

## 2. Methodology

### 2.1 Corpus
22 Markdown documents from this repository, stored under `corpus/`: the sections "1. Intention" and "2. Methodology" of the READMEs of E000001-E000020, `docs/relevance-rubric.md` and the "Goals" section of the main README. They are specification-like documents (rules, numbers, commands, paths), the closest material available inside the project folder to memory files. No real CLAUDE.md of the user is used.

### 2.2 Arms
| Arm | Operation |
|---|---|
| `orig` | the original text |
| `L1` | remove HTML comments, trailing spaces, blank-line runs; shrink table padding and separators |
| `L2` | L1 + remove `**bold**`, `*italic*`, `__bold__` markers |
| `L3` | L2 + drop the articles a / an / the and apply a fixed dictionary of 21 verbose phrases ("in order to" → "to", ...) |
| `L4` | L3 + drop filler words (very, really, just, simply, also, ...) |
| `random_drop` | drop each word with probability equal to the word-level reduction of L3 for that document; seeds 0-9 |

Fenced code blocks, inline code spans and URLs are never edited by L1-L4. `random_drop` edits anything.

### 2.3 Metrics
**Primary:** per-document token reduction = 1 − tokens(arm)/tokens(orig), with `tiktoken` `o200k_base` (and `cl100k_base` as a second tokenizer). Claude's tokenizer is not public, so these are proxies; the real reduction on Claude may differ. **Protected elements** from the original text: every code string (exact substring must remain), every number (multiset), and every negation/modality word (not, never, no, only, must, always, cannot, without, none, at most, at least, above, below, before, after, n't; multiset). A document is "fully retained" if all three kept 100%.

### 2.4 Statistics
Medians with a bootstrap 95% CI of the median (documents resampled, 10 000 draws, seed 1). H2: one-sided Wilcoxon signed-rank against the threshold, Holm over 3. H1: failures counted with a one-sided Clopper-Pearson 95% upper bound. H3: exact binomial. No tuning is involved (no free parameters); the "10 seeds" apply only to `random_drop`.

### 2.5 Reproduce
```bash
cd experiments/E000021-memory-file-compaction
uv sync --frozen && bash scripts/reproduce.sh
```
`tiktoken` downloads its two small vocabulary files (about 1-4 MB each) on first use.

### 2.6 Smoke test and amendments
One smoke run on the first 2 documents checked that the code runs and that retention is computed; it was used to set the modest thresholds of H2. Nothing else was tuned on it.

### 2.7 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; AMD Ryzen 9 5950X; CPU only.

### 2.8 What this experiment does not measure
Whether a language model still **follows** the instructions after compaction. That needs a local model and a task set and is planned as part of the other token-cost experiments (E000022-E000025) or a later follow-up; no claim about behaviour is made here.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`), following the pre-registered plan without deviations. 22 documents, two tokenizers, CPU only.

### 3.1 Main result

Median per-document token reduction (bootstrap 95% CI of the median):

| Level | `o200k_base` | `cl100k_base` | characters | words |
|---|---|---|---|---|
| L1 whitespace, comments, table padding | 0.3% (0.1, 0.3) | 0.1% (0.0, 0.2) | 0.5% | 3.4% |
| L2 + emphasis markers | 1.5% (1.3, 1.8) | 1.4% (1.2, 1.7) | 1.4% | 3.4% |
| L3 + articles and phrase dictionary | **3.9% (3.5, 4.2)** | 3.7% (3.3, 4.0) | 3.7% | 7.6% |
| L4 + filler words | **3.9% (3.5, 4.2)** | 3.7% (3.3, 4.0) | 3.7% | 7.6% |

- **H1 (retention): supported.** 0 failures in 22 documents for each of L1-L4 (one-sided 95% upper bound of the failure rate 12.7%): every code string, number and negation/modality word was kept.
- **H2 (reduction above threshold, Holm over 3): partly supported.** L3 (3.9% vs 3%) and L4 (3.9% vs 3%) pass, Holm p < 0.0001. L2 does **not**: 1.5% vs the 2% threshold (not supported).
- **H3 (random word dropping at L3's word budget): supported.** Only 5 of 220 runs kept every protected element (95% upper bound of the success rate 4.7%); median retention was 94.7% of code strings, 92.2% of numbers and 92.9% of negation/modality words, with the 5th percentile at 72%, 84% and 73%. Its token reduction (median 4.4%) is no larger than L3's 3.9%, so the losses buy almost no extra saving.

### 3.2 Exploratory (not corrected)
- L4 equals L3 exactly: the filler list found a single occurrence in the whole corpus, so it adds nothing here. The spread over documents is small: L3 reduces 2.8% (E000008, E000020 READMEs) to 5.8% (the main README goals).
- The two tokenizers agree to within 0.2 percentage points.

### 3.3 Negative and unexpected findings
- Deterministic compaction yields only about 4% on these documents. They were already written tersely, so the achievable ceiling of rule-based compaction is low; larger savings need rewriting by a model, which risks the protected elements.
- Emphasis-marker removal (L2) is worth less than 2 percentage points.

### 3.4 Threats to validity
1. The corpus is the project's own specification-like Markdown, not real memory files of a coding agent; a CLAUDE.md with more prose or boilerplate could compact more.
2. The tokenizers are proxies; Claude's tokenizer is not public, so real savings may differ.
3. "Protected elements" are what we chose to protect (code, numbers, negation/modality words). Meaning can still change when articles are dropped, for example in ambiguous sentences; the experiment cannot see this because it does not run a model (2.8).
4. The thresholds of H2 were set with a 2-document smoke test in view and are modest by design.
5. No tuning, no seeds except in the baseline: the statistics describe these 22 documents only.

### 3.5 Findings registered
- **F-052 (positive, small):** rule-based compaction up to L3 reduces the tokens of 22 project documents by a median 3.9% (95% CI 3.5-4.2, `o200k_base`) with 0 losses of code strings, numbers or negation/modality words (0/22 failures, upper bound 12.7%); L2 alone gives 1.5%; L4 adds nothing because filler words are rare.
- **F-053 (negative):** unconstrained random word dropping at the same word budget broke at least one protected element in 215 of 220 runs while saving no more tokens (4.4% vs 3.9%).

## 4. Paper draft

**Abstract.** Memory and instruction files are re-sent on every turn of a coding agent. We measure how far deterministic, rule-based compaction can shrink 22 specification-like Markdown documents without altering any protected element. A cumulative pipeline of whitespace normalisation, emphasis removal, article dropping with a phrase dictionary and filler removal cuts a median 3.9% of tokens (95% CI 3.5-4.2%) and loses no code string, number or negation word in any document, while random word dropping at the same budget breaks at least one protected element in 215 of 220 runs without saving more. Savings are small because the documents are already terse; larger savings need model-based rewriting, whose safety is a separate question.

**Introduction.** Prompt compression [1] trades tokens against fidelity; for instruction files, exact directives matter.

**Methods / Results.** See sections 2-3.

**Discussion.** The result is a baseline and a ceiling: rule-based compaction is safe but yields about 4% here. Model-based pruning has more room but needs a fidelity check on behaviour, which this experiment does not provide.

**Conclusion.** Rule-based compaction is safe and cheap but worth only a few percent on already terse files. Next: behaviour under compaction with a local model, and real CLAUDE.md files.

## 5. Relevance score

Both dates: 2026-12-21. ERS = **2.15** (N 1.0, E 2.0, R 4.0, TRL 3 → T 1.25, A 2.5, C 3.0).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 1.0 | Whitespace/article removal and phrase dictionaries are well-known text tricks; LLMLingua [1] covers model-based compression. Only the protected-element framing and measurement on project documents is new. One web query, abstract-level. |
| E evidence | 2.0 | 22 documents from one corpus; the design is deterministic, so there are no seeds. Confirmed: compaction up to L3 kept every protected element (0 of 22 failures, one-sided 95% upper bound 12.7%) with a median o200k token cut of 3.9% (CI 3.5-4.2), above the 3% threshold; random word dropping at the same budget broke a protected element in 215 of 220 runs. Tight intervals but few documents, proxy tokenizers and no behavioural test of instruction following give 2. |
| R reproducibility | 4.0 | CPU only, pinned `uv.lock`, corpus included in the folder, runs in seconds. |
| T readiness | TRL 3 (T = 1.25) | Experimental proof of concept. |
| A applicability | 2.5 | Directly usable on instruction files, but the gain is about 4%. |
| C timeliness | 3.0 | Token cost of agent context is a current concern. |

Search query: "prompt compression LLMLingua system prompt instructions file CLAUDE.md token reduction fidelity".

## 6. References

Ordered from most to least relevant. Seen as search results (titles, abstracts or snippets), not read in full.

1. Jiang et al., *LLMLingua: Compressing Prompts for Accelerated Inference*, arXiv:2310.05736 — prompt compression with a small language model; up to 20x compression with small loss on benchmarks. Follow-up: *LLMLingua-2*, arXiv:2403.12968 (token classification, faithful compression).
2. A 2026 latency study of LLMLingua (arXiv:2604.02985) — up to 18% end-to-end speed-up when prompt length, compression ratio and hardware are matched.
