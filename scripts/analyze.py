"""E000021 analysis: token reduction per level, protected-element retention, random-drop baseline."""
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
rows = json.loads((ROOT / "results" / "raw.json").read_text(encoding="utf-8"))
ENC = ("o200k_base", "cl100k_base")
LEVELS = ["L1", "L2", "L3", "L4"]
THRESH = {"L2": 0.02, "L3": 0.03, "L4": 0.03}   # pre-registered H2 (primary tokenizer o200k_base)
rng = np.random.default_rng(1)


def red(arm, enc, seed=None):
    d = {r["doc"]: 1 - r[f"tok_{enc}"] / r[f"base_{enc}"] for r in rows if r["arm"] == arm and r["seed"] == seed}
    return np.array([d[k] for k in sorted(d)])


def boot_median(x):
    b = [np.median(rng.choice(x, len(x))) for _ in range(10000)]
    return np.percentile(b, [2.5, 97.5])


def cp_upper(k, n, alpha=0.05):  # one-sided Clopper-Pearson upper bound for k failures of n
    return 1.0 if k >= n else float(stats.beta.ppf(1 - alpha, k + 1, n - k))


out = {"n_docs": len({r["doc"] for r in rows})}
lines = [f"# E000021 results ({out['n_docs']} documents)", ""]
lines += ["## Token reduction (median over documents, bootstrap 95% CI of the median)", "",
          "| Level | o200k median (CI) | cl100k median (CI) | chars median | words median |", "|---|---|---|---|---|"]
for a in LEVELS:
    cells = []
    for e in ENC:
        x = red(a, e)
        lo, hi = boot_median(x)
        cells.append(f"{100*np.median(x):.1f}% ({100*lo:.1f}, {100*hi:.1f})")
    ch = np.median([1 - r["chars"] / r["base_chars"] for r in rows if r["arm"] == a])
    wd = np.median([1 - r["words"] / r["base_words"] for r in rows if r["arm"] == a])
    lines.append(f"| {a} | {cells[0]} | {cells[1]} | {100*ch:.1f}% | {100*wd:.1f}% |")
    out[a] = {"o200k_median": float(np.median(red(a, 'o200k_base'))), "cl100k_median": float(np.median(red(a, 'cl100k_base')))}

lines += ["", "## H2: median o200k reduction above the pre-registered threshold (one-sided Wilcoxon, Holm over 3)", "",
          "| Level | threshold | median | p (raw) | p (Holm) | verdict |", "|---|---|---|---|---|---|"]
ps = {}
for a, th in THRESH.items():
    x = red(a, "o200k_base") - th
    try:
        p = stats.wilcoxon(x, alternative="greater").pvalue
    except ValueError:
        p = 1.0
    ps[a] = p
order = sorted(ps, key=ps.get)
holm, prev = {}, 0.0
for i, a in enumerate(order):
    prev = max(prev, min(1.0, (len(order) - i) * ps[a]))
    holm[a] = prev
for a, th in THRESH.items():
    med = np.median(red(a, "o200k_base"))
    lines.append(f"| {a} | {100*th:.0f}% | {100*med:.1f}% | {ps[a]:.4f} | {holm[a]:.4f} | {'supported' if holm[a] < 0.05 else 'not supported'} |")
    out[f"H2_{a}"] = {"p_holm": holm[a], "median": float(med)}

lines += ["", "## H1: protected elements (code strings, numbers, negation/modality words) kept in every document", "",
          "| Arm | runs | fully retained | failures | one-sided 95% upper bound of failure rate |", "|---|---|---|---|---|"]
for a in ["orig"] + LEVELS:
    rr = [r for r in rows if r["arm"] == a]
    k = sum(1 for r in rr if r["retention"]["all"] < 1.0)
    lines.append(f"| {a} | {len(rr)} | {len(rr)-k} | {k} | {100*cp_upper(k, len(rr)):.1f}% |")
    out[f"H1_{a}"] = {"n": len(rr), "failures": k}

lines += ["", "## H3: random word dropping at the same word budget as L3 (10 seeds x documents)", ""]
rd = [r for r in rows if r["arm"] == "random_drop"]
k = sum(1 for r in rd if r["retention"]["all"] < 1.0)
lines.append(f"Runs with every protected element kept: {len(rd)-k}/{len(rd)} (failures {k}; upper bound of the success rate {100*(1-stats.beta.ppf(0.05, k, len(rd)-k+1) if k else 0):.1f}%).")
for cat in ("code", "numbers", "negations"):
    v = np.array([r["retention"][cat] for r in rd])
    lines.append(f"- {cat}: median retention {100*np.median(v):.1f}%, 5th percentile {100*np.percentile(v,5):.1f}%")
    out[f"H3_{cat}_median"] = float(np.median(v))
out["H3_full_runs"] = len(rd) - k
out["H3_runs"] = len(rd)
x = red("random_drop", "o200k_base", seed=None) if False else np.array([1 - r["tok_o200k_base"] / r["base_o200k_base"] for r in rd])
lines.append(f"- o200k token reduction of random drop: median {100*np.median(x):.1f}%")

lines += ["", "## Per-document L3 reduction (o200k), sorted", ""]
d3 = {r["doc"]: 1 - r["tok_o200k_base"] / r["base_o200k_base"] for r in rows if r["arm"] == "L3"}
lines.append(", ".join(f"{k.split('_')[0]} {100*v:.1f}%" for k, v in sorted(d3.items(), key=lambda kv: -kv[1])))
(ROOT / "results" / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
(ROOT / "results" / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("\n".join(lines))
