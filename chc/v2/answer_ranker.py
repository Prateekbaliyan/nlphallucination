"""Rank short answer candidates using visible passages and two generated traces."""
import json
import math
import re
from functools import lru_cache
from pathlib import Path

from ..metrics import normalize_answer
from .answer_selection import words

_NAME = r"[A-Z][\w’'-]*"
_SPAN = re.compile(rf"\b{_NAME}(?:\s+(?:(?:of|the|and|de)\s+)?{_NAME})*|\b\d[\d,]*\b")
_POLAR = re.compile(r"^\s*(?:is|are|was|were|do|does|did|can|could|has|have|had|will|would)\b", re.I)


def candidates(question, evidence, initial, current):
    passages = [s.get("text", "") for s in evidence.values()]
    titles = [s.get("title", "") for s in evidence.values()]
    claims = [c["text"] for trace in (current, initial) for c in trace.get("claims", [])]
    raw = current["final_answer"]
    first = initial["final_answer"]
    spans = [raw, first, *titles]
    for sentence in [*claims, *passages]:
        spans.extend(m.group().strip() for m in _SPAN.finditer(sentence))
    clues = words(question)
    numeric = bool(re.search(r"\b(year|when|how many|population|how old)\b", question, re.I))
    polar = bool(_POLAR.match(question))
    pool = {}
    for span in spans:
        key = normalize_answer(span)
        if not key or key in pool:
            continue
        tokens = words(span)
        pattern = re.compile(r"(?<!\w)" + re.escape(span.strip()) + r"(?!\w)", re.I)
        pc = [p for p in passages if pattern.search(p)]
        cc = [c for c in claims if pattern.search(c)]
        binary = key in {"yes", "no"}
        features = [
            key == normalize_answer(raw), key == normalize_answer(first),
            any(key == normalize_answer(t) for t in titles),
            bool(pc), min(3, len(cc)), min(2, len(pc)),
            bool(tokens) and tokens <= clues, len(tokens & clues) / max(1, len(tokens)),
            binary and polar, binary and not polar, bool(re.search(r"\d", span)) and numeric,
            min(10, len(span.split())), max((len(words(c) & clues) for c in cc), default=0),
        ]
        pool[key] = (span, features)
    return list(pool.values())


@lru_cache(maxsize=1)
def parameters():
    return json.loads(Path(__file__).with_name("answer_ranker.json").read_text())


def ranked_answer(question, evidence, initial, current):
    if not current:
        return None
    if not initial:
        return current["final_answer"]
    rows = candidates(question, evidence, initial, current)
    if not rows:
        return current["final_answer"]
    weights = parameters()["weights"]
    return max(rows, key=lambda row: math.fsum(x*w for x, w in zip(row[1], weights)))[0]
