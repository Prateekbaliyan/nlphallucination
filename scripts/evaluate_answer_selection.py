"""Run from the project root with python -m scripts.evaluate_answer_selection."""
import json
from pathlib import Path

from chc.metrics import exact_match
from chc.v2.answer_selection import select_answer


def main():
    rows = [json.loads(line) for line in Path(
        "outputs/chc_v2/pilot/episodes_primary.jsonl"
    ).read_text(encoding="utf-8").splitlines()]
    for split in ("train", "validation", "test"):
        cohort = [row for row in rows if row["split"] == split]
        assert len({r["question_id"] for r in cohort}) == len(cohort)
        hits = improved = lost = 0
        for row in cohort:
            raw = row["baseline"].get("answer") or ""
            answer = select_answer(row["question"], row["continuation_evidence"], raw)
            before = exact_match(raw, row["reference_answer"])
            after = exact_match(answer, row["reference_answer"])
            hits += before
            improved += after and not before
            lost += before and not after
        print(f"{split}: {hits}/{len(cohort)} -> {hits+improved-lost}/{len(cohort)} "
              f"(gained {improved}, lost {lost})")


if __name__ == "__main__":
    main()
