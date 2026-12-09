"""Fit on training questions, select regularization on validation, then replay test once."""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from chc.metrics import exact_match
from chc.v2.answer_ranker import candidates

DATA = Path("outputs/chc_v2/pilot/episodes_primary.jsonl")
MODEL = Path("chc/v2/answer_ranker.json")


def prepare(row):
    assert row["continuation_visibility"] == "full"
    initial = row["initial_generation"]["trace"]
    current = row["baseline"]["generation"]["trace"]
    pool = candidates(row["question"], row["continuation_evidence"], initial, current)
    return pool, row["reference_answer"], current["final_answer"]


def evaluate(model, cohort):
    before = gained = lost = 0
    for row in cohort:
        pool, ref, raw = prepare(row)
        scores = model.decision_function([features for _, features in pool])
        new = pool[scores.argmax()][0]
        old, hit = exact_match(raw, ref), exact_match(new, ref)
        before += old
        gained += hit and not old
        lost += old and not hit
    return before + gained - lost, before, gained, lost


def main():
    rows = [json.loads(line) for line in DATA.read_text().splitlines()]
    assert len(rows) == len({r["question_id"] for r in rows})
    groups = {s: [r for r in rows if r["split"] == s] for s in ("train", "validation", "test")}
    # Compare candidates only within the same question.
    differences = []
    for row in groups["train"]:
        pool, ref, _ = prepare(row)
        positives = [np.asarray(f) for span, f in pool if exact_match(span, ref)]
        negatives = [np.asarray(f) for span, f in pool if not exact_match(span, ref)]
        differences.extend(pos - neg for pos in positives for neg in negatives)
    pairs = np.asarray(differences)
    x = np.vstack([pairs, -pairs])
    y = np.repeat([1, 0], len(pairs))
    fits = [
        LogisticRegression(C=c, fit_intercept=False, max_iter=1000).fit(x, y)
        for c in (.01, .1, 1)
    ]
    model = max(fits, key=lambda fit: evaluate(fit, groups["validation"])[0])
    MODEL.write_text(json.dumps({"C": model.C, "weights": model.coef_[0].tolist()}, indent=2) + "\n")
    for split, cohort in groups.items():
        hits, before, gained, lost = evaluate(model, cohort)
        print(f"{split}: {before} -> {hits}/{len(cohort)} (+{gained}, -{lost})")


if __name__ == "__main__":
    main()
