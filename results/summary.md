# E000021 results (22 documents)

## Token reduction (median over documents, bootstrap 95% CI of the median)

| Level | o200k median (CI) | cl100k median (CI) | chars median | words median |
|---|---|---|---|---|
| L1 | 0.3% (0.1, 0.3) | 0.1% (0.0, 0.2) | 0.5% | 3.4% |
| L2 | 1.5% (1.3, 1.8) | 1.4% (1.2, 1.7) | 1.4% | 3.4% |
| L3 | 3.9% (3.5, 4.2) | 3.7% (3.3, 4.0) | 3.7% | 7.6% |
| L4 | 3.9% (3.5, 4.2) | 3.7% (3.3, 4.0) | 3.7% | 7.6% |

## H2: median o200k reduction above the pre-registered threshold (one-sided Wilcoxon, Holm over 3)

| Level | threshold | median | p (raw) | p (Holm) | verdict |
|---|---|---|---|---|---|
| L2 | 2% | 1.5% | 1.0000 | 1.0000 | not supported |
| L3 | 3% | 3.9% | 0.0000 | 0.0000 | supported |
| L4 | 3% | 3.9% | 0.0000 | 0.0000 | supported |

## H1: protected elements (code strings, numbers, negation/modality words) kept in every document

| Arm | runs | fully retained | failures | one-sided 95% upper bound of failure rate |
|---|---|---|---|---|
| orig | 22 | 22 | 0 | 12.7% |
| L1 | 22 | 22 | 0 | 12.7% |
| L2 | 22 | 22 | 0 | 12.7% |
| L3 | 22 | 22 | 0 | 12.7% |
| L4 | 22 | 22 | 0 | 12.7% |

## H3: random word dropping at the same word budget as L3 (10 seeds x documents)

Runs with every protected element kept: 5/220 (failures 215; upper bound of the success rate 4.7%).
- code: median retention 94.7%, 5th percentile 72.2%
- numbers: median retention 92.2%, 5th percentile 84.2%
- negations: median retention 92.9%, 5th percentile 73.3%
- o200k token reduction of random drop: median 4.4%

## Per-document L3 reduction (o200k), sorted

main 5.8%, E000017 4.5%, E000009 4.4%, E000014 4.4%, docs 4.4%, E000002 4.4%, E000006 4.2%, E000001 4.2%, E000004 4.0%, E000013 3.9%, E000007 3.9%, E000016 3.9%, E000018 3.9%, E000003 3.6%, E000005 3.6%, E000019 3.5%, E000015 3.4%, E000012 3.3%, E000010 3.2%, E000011 3.2%, E000020 2.8%, E000008 2.8%
