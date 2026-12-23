# Experiment Relevance Score (ERS)

There is no single relevance scale recognized across science; each community
uses its own partial scales. The ERS combines six of those into one weighted
0-5 score with two decimals.

## Existing scales this rubric borrows from

- [NeurIPS reviewer guidelines](https://neurips.cc/Conferences/2026/ReviewerGuidelines): quality, clarity, significance and originality.
- [UK REF 2021 level definitions](https://www.sussex.ac.uk/research/documents/ref-2021-assessment-criteria-and-level-definitions-(1).pdf): originality, significance and rigour on a 1*-4* scale.
- [Technology Readiness Levels, Horizon 2020 Annex G](https://ec.europa.eu/research/participants/data/ref/h2020/wp/2014_2015/annexes/h2020-wp1415-annex-g-trl_en.pdf): TRL 1-9.
- [ACM Artifact Review and Badging](https://www.acm.org/publications/policies/artifact-review-badging/): available, evaluated, reproduced, replicated.
- Cohen's effect-size conventions (d = 0.2 small, 0.5 medium, 0.8 large) with multiple-comparison correction (Holm) and equivalence testing (TOST) for null results.

## Criteria, weights and anchors

| Criterion | Weight | Borrowed from | 0 | 1 | 3 | 5 | Re-scored at last commit |
|---|---|---|---|---|---|---|---|
| N - Novelty vs. state of the art | 0.25 | NeurIPS originality, REF originality | Exact replication of a published result | Known method on a new dataset | Combination not found in a documented literature search | New method, or first evidence of a phenomenon | Yes |
| E - Strength of evidence | 0.25 | Cohen's d, Holm-corrected p, TOST | Fewer than 3 seeds or no test | abs(d) < 0.2 or p >= 0.05 | abs(d) >= 0.5 and p < 0.05 (or equivalence shown) | abs(d) >= 1.2, p < 0.001, >= 10 seeds, holds across 2+ datasets | Only if new runs |
| R - Reproducibility | 0.15 | ACM badges, NeurIPS checklist | Code not runnable | Code available | One-command reproduction from a clean clone with pinned env | Independently reproduced by a third party | Yes |
| T - Technology readiness | 0.10 | TRL 1-9 | TRL 1 | - | - | TRL 9 | Yes |
| A - Practical applicability | 0.15 | REF significance | No measurable practical gain | Gain only in a narrow toy setting | >= 10% gain in accuracy, compute, memory or latency on a standard benchmark | Large gain on several tasks or scales, usable today | Yes |
| C - Timeliness | 0.10 | NeurIPS significance | Inactive topic (no papers in 24 months) | Niche topic | Active topic (>= 20 papers in last 12 months) | Central topic at major venues | Yes |

Scores 2 and 4 sit between the written anchors. Scores may be fractional
(for example 3.5) when justified in writing.

- **E** uses the lower of its effect-size score and its significance score, so
  a large effect from too few seeds cannot score high.
- A rigorously confirmed negative result (equivalence shown with TOST at
  alpha = 0.05) scores E = 3, so careful negative results are not penalized.
- **T** maps directly from TRL: `T = 5 * (TRL - 1) / 8`.

## Formula

```
T   = 5 * (TRL - 1) / 8
ERS = round(0.25*N + 0.25*E + 0.15*R + 0.10*T + 0.15*A + 0.10*C, 2)
      with N, E, R, T, A, C in [0, 5]
```

Rounding is half up (`tools/` uses `Decimal` with `ROUND_HALF_UP`), so
3.025 becomes 3.03.

## Two dates

`ERS_conclusion` is frozen on the conclusion date. `ERS_last_commit` re-scores
N, R, T, A and C on each commit, because novelty falls when someone else
publishes the same idea and reproducibility rises when someone reproduces it.
Each score is stored in `experiment.yaml` with the date, a one-line
justification per criterion, and the literature search queries behind N and C.

## Worked example

N = 4, E = 3, R = 3, TRL = 3 (T = 1.25), A = 2, C = 4:

```
1.00 + 0.75 + 0.45 + 0.125 + 0.30 + 0.40 = 3.025  ->  ERS = 3.03
```

The ERS does not decide what is published: every concluded experiment is
published in full.

## Publication

There is no privacy rule based on the ERS. Every concluded experiment is
published in full (code, configs, results and a summary of the run log); only
experiments that are not concluded stay out of the public mirror. The ERS remains
a relevance score: it ranks experiments in the main README and helps decide which
ones are candidates for an aggregated paper or preprint.

## Known limits

N, A and C involve judgement. To limit bias, each criterion is scored with a
written justification, the author reviews it before the commit, and the
justification is published with the score.

## Score block in `experiment.yaml`

```yaml
ers:
  conclusion:
    date: 2027-01-15
    N: 4
    E: 3
    R: 3
    trl: 3
    A: 2
    C: 4
    justification:
      N: "..."
      E: "..."
      R: "..."
      T: "..."
      A: "..."
      C: "..."
    search_queries: ["..."]
  last_commit:
    date: 2027-03-01
    N: 4
    E: 3
    R: 3
    trl: 3
    A: 2
    C: 4
    justification: {}
```

`T` is derived from `trl`; the ERS is computed by `tools/_common.py` and never
typed by hand.
