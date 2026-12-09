"""Evidence-only fallback for open questions answered with a bare yes or no."""
import re

_WORD = re.compile(r"\w+")
_STOP = set("the a an is are was were of on in to and or for by with which what who how many much".split())


def words(text):
    return set(_WORD.findall(text.casefold())) - _STOP


def select_answer(question, evidence, answer):
    if not answer or answer.strip().lower().rstrip(".!") not in {"yes", "no"}:
        return answer
    if not re.match(r"\s*(who|what|which|where|when|how many)\b", question, re.I):
        return answer
    numeric = re.search(r"\b(what year|which year|how many|population|what was the year)\b", question, re.I)
    clues = words(question)
    candidates = []
    for source in evidence.values():
        passage = source.get("text") or ""
        title = re.sub(r"\s*\([^()]*\)$", "", source.get("title") or "").strip()
        for sentence in re.split(r"(?<=[.!?])\s+", passage):
            if numeric:
                spans = re.findall(r"\b\d[\d,]*\b", sentence)
            else:
                spans = [title] if title else []
            for span in spans:
                tokens = words(span)
                if not tokens or tokens <= clues:
                    continue
                overlap = len(clues & words(sentence))
                if overlap:
                    candidates.append((overlap, span))
    return max(candidates, key=lambda pair: pair[0])[1] if candidates else answer
