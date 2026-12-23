"""Deterministic compaction of Markdown 'memory files' and the protected-element check.

Levels are cumulative: L1 normalise whitespace, comments and table padding; L2 also strip
emphasis markers; L3 also drop articles and apply a fixed phrase dictionary; L4 also drop
filler words. Code (fenced blocks, inline code) and URLs are never edited.
"""
import random
import re

FENCE = re.compile(r"(```.*?```)", re.S)
INLINE = re.compile(r"(`[^`\n]+`)")
URL = re.compile(r"(https?://[^\s)>\]]+)")

PHRASES = [
    ("in order to", "to"), ("such as", "e.g."), ("for example", "e.g."), ("that is", "i.e."),
    ("as well as", "and"), ("a number of", "several"), ("in addition to", "besides"),
    ("is able to", "can"), ("are able to", "can"), ("due to the fact that", "because"),
    ("in the case of", "for"), ("with respect to", "for"), ("at the same time", "while"),
    ("a large number of", "many"), ("the majority of", "most"), ("prior to", "before"),
    ("subsequent to", "after"), ("in the event that", "if"), ("on the basis of", "from"),
    ("it is important to note that", ""), ("it should be noted that", ""),
]
ARTICLES = re.compile(r"\b(?:the|an|a)\b\s+", re.I)
FILLER = re.compile(r"\b(?:very|really|just|simply|basically|actually|quite|rather|also|"
                    r"currently|essentially|generally|usually|typically|please)\b\s*", re.I)


def _split(text):
    """Yield (is_protected, chunk): fenced code, inline code and URLs are protected."""
    out = []
    for part in FENCE.split(text):
        if part.startswith("```"):
            out.append((True, part))
            continue
        for sub in INLINE.split(part):
            if sub.startswith("`") and sub.endswith("`") and len(sub) > 1:
                out.append((True, sub))
                continue
            for u in URL.split(sub):
                out.append((bool(URL.fullmatch(u)), u))
    return out


def _apply(text, fn):
    return "".join(c if prot else fn(c) for prot, c in _split(text))


def l1(text):
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)

    def table(c):
        c = re.sub(r"[ \t]*\|[ \t]*", "|", c)
        c = re.sub(r"\|:?-{3,}:?(?=\|)", "|---", c)
        return c
    return _apply(text, table).strip() + "\n"


def l2(text):
    def emph(c):
        c = re.sub(r"\*\*(\S(?:.*?\S)?)\*\*", r"\1", c)
        c = re.sub(r"(?<![\*\w])\*(\S(?:[^*\n]*?\S)?)\*(?![\*\w])", r"\1", c)
        c = re.sub(r"__(\S(?:.*?\S)?)__", r"\1", c)
        return c
    return _apply(l1(text), emph)


def l3(text):
    def tele(c):
        for a, b in PHRASES:
            c = re.sub(r"\b" + re.escape(a) + r"\b", b, c, flags=re.I)
        c = ARTICLES.sub("", c)
        return re.sub(r"[ ]{2,}", " ", c)
    return _apply(l2(text), tele)


def l4(text):
    return _apply(l3(text), lambda c: re.sub(r"[ ]{2,}", " ", FILLER.sub("", c)))


LEVELS = {"orig": lambda t: t, "L1": l1, "L2": l2, "L3": l3, "L4": l4}


def random_drop(text, p, seed):
    """Unconstrained pruning baseline: drop each whitespace-separated word with probability p."""
    rng = random.Random(seed)
    toks = re.split(r"(\s+)", text)
    return "".join(t if (t.isspace() or rng.random() >= p) else "" for t in toks)


# ---- protected elements -------------------------------------------------------------
NUM = re.compile(r"\d+(?:[.,]\d+)*")
NEG = re.compile(r"\b(?:not|never|no|only|must|always|cannot|without|none|at most|at least|"
                 r"above|below|before|after)\b|n't\b", re.I)


def protected(text):
    code = [c for prot, c in _split(text) if prot]
    return {
        "code": code,
        "numbers": NUM.findall(text),
        "negations": [m.group(0).lower() for m in NEG.finditer(text)],
    }


def retention(before, after):
    """Per-category retention in [0,1]: code strings exact, numbers/negations as multisets."""
    from collections import Counter
    pb, pa = protected(before), protected(after)
    r = {}
    code_after = after
    r["code"] = (sum(1 for c in pb["code"] if c in code_after) / len(pb["code"])) if pb["code"] else 1.0
    for k in ("numbers", "negations"):
        cb, ca = Counter(pb[k]), Counter(pa[k])
        tot = sum(cb.values())
        kept = sum(min(v, ca[x]) for x, v in cb.items())
        r[k] = kept / tot if tot else 1.0
    r["all"] = float(all(v == 1.0 for v in r.values()))
    return r
