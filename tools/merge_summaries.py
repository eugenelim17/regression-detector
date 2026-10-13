"""Merge the authored reference summaries into `data/golden/dataset.jsonl`.

    python tools/merge_summaries.py summaries-to-write.csv

Matched by id, in place. Every row is re-validated through `GoldenExample`, so
a summary that breaks an invariant fails here rather than landing in the file.
A blank cell leaves the case at `reference_summary: null` - scored on category
alone, which the schema treats as a valid state rather than a tier-2 zero.

Idempotent: running it twice with the same sheet produces the same file.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

from regressor.dataset import dataset_path, load_examples, write_examples


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(f"usage: {argv[0]} <summaries.csv>", file=sys.stderr)
        return 2

    with Path(argv[1]).open(encoding="utf-8-sig") as handle:
        sheet = {row["id"]: row["reference_summary"].strip() for row in csv.DictReader(handle)}

    path = dataset_path()
    examples = load_examples(path)
    known = {example.id for example in examples}

    unknown = sorted(set(sheet) - known)
    if unknown:
        print(f"error: {len(unknown)} id(s) are not in the dataset: {unknown}", file=sys.stderr)
        return 1

    # The sheet is the authority for the ids it covers, including a blank cell:
    # clearing a summary must be as expressible as setting one, or a mistake
    # becomes permanent.
    merged = []
    set_count = 0
    blank_count = 0
    for example in examples:
        if example.id in sheet:
            summary = sheet[example.id] or None
            if summary:
                set_count += 1
            else:
                blank_count += 1
            merged.append(example.model_copy(update={"reference_summary": summary}))
        else:
            merged.append(example)

    # model_copy skips validators, so re-validate every row before writing.
    for example in merged:
        type(example).model_validate(example.model_dump(mode="json"))

    write_examples(path, merged)

    total = sum(1 for e in merged if e.reference_summary is not None)
    print(f"merged {len(sheet)} row(s) from {argv[1]} into {path}")
    print(f"  summaries set:   {set_count}")
    print(f"  left blank:      {blank_count}")
    print(f"  dataset total:   {total} of {len(merged)} carry a reference summary")
    held = sum(1 for e in merged if e.reference_summary is not None and e.split == "holdout")
    print(f"  of those, {held} are in the holdout")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
