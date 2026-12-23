"""E000021: token cost and protected-element retention of deterministic compaction levels."""
import argparse, json, time
from pathlib import Path

import tiktoken

from . import runlog
from .compact import LEVELS, l3, random_drop, retention

ROOT = Path(__file__).resolve().parents[1]
ENCODINGS = ("cl100k_base", "o200k_base")
SEEDS = range(10)


def run(stage):
    enc = {e: tiktoken.get_encoding(e) for e in ENCODINGS}
    files = sorted((ROOT / "corpus").glob("*.md"))
    if stage == "smoke":
        files = files[:2]
    rows = []
    t0 = time.time()
    info = runlog.start_info()
    for f in files:
        text = f.read_text(encoding="utf-8")
        words0 = len(text.split())
        base = {e: len(enc[e].encode(text)) for e in ENCODINGS}
        l3_words = len(l3(text).split())
        p_drop = max(0.0, 1 - l3_words / max(1, words0))
        arms = [(a, None) for a in LEVELS] + [("random_drop", s) for s in SEEDS]
        for arm, seed in arms:
            out = LEVELS[arm](text) if seed is None else random_drop(text, p_drop, seed)
            rows.append({
                "doc": f.name, "arm": arm, "seed": seed,
                "chars": len(out), "words": len(out.split()),
                **{f"tok_{e}": len(enc[e].encode(out)) for e in ENCODINGS},
                **{f"base_{e}": base[e] for e in ENCODINGS},
                "base_chars": len(text), "base_words": words0,
                "retention": retention(text, out),
            })
    out = ROOT / "results" / ("smoke.json" if stage == "smoke" else "raw.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    runlog.write({**info, "stage": stage, "docs": len(files), "rows": len(rows),
                  "duration_s": round(time.time() - t0, 2), "encodings": list(ENCODINGS)})
    print(stage, len(files), "docs", len(rows), "rows", round(time.time() - t0, 2), "s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["smoke", "final"], required=True)
    run(ap.parse_args().stage)
