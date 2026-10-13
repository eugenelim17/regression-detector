"""Choose which cases carry a tier-2 reference summary, and build the writing sheet.

    python tools/pick_summaries.py data/golden/dataset.jsonl summaries-to-write.csv

Judged grading is the expensive tier, so only a subset of cases get a
reference. Which subset is a sampling decision, not a convenience: picking the
cases that happen to be easy to summarise would make the judged score describe
the easy half of the dataset and nothing else.

So the subset is drawn the same way the holdout was - by hashing the id - and
stratified on the two axes that would otherwise bias it:

  * `split`, so the holdout carries judged coverage too. A holdout with no
    reference summaries cannot answer anything about tier 2, which is half the
    point of having one.
  * email length, because length is where the judged tier is most fragile. A
    one-sentence summary of a 290-word email has to choose which of several
    asks is the real one; a summary of a 25-word email does not. Drawing
    without regard to length would quietly fill the judged set with the short
    cases, which are the majority.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

TARGET = 50
SALT = "regressor-judged-subset-v1"

SHORT_MAX = 50
LONG_MAX = 200


def length_bin(body: str) -> str:
    words = len(body.split())
    if words <= SHORT_MAX:
        return "short"
    return "long" if words <= LONG_MAX else "xlong"


def quota(cells: Counter[tuple[str, str]], target: int) -> dict[tuple[str, str], int]:
    """Proportional allocation across cells, remainder by largest fraction."""
    total = sum(cells.values())
    share = target / total
    exact = {cell: count * share for cell, count in cells.items()}
    allocated = {cell: int(value) for cell, value in exact.items()}
    remaining = target - sum(allocated.values())
    ranked = sorted(cells, key=lambda cell: (-(exact[cell] - allocated[cell]), cell))
    for cell in ranked[:remaining]:
        allocated[cell] += 1
    return allocated


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(f"usage: {argv[0]} <dataset.jsonl> <out.csv>", file=sys.stderr)
        return 2

    rows = [
        json.loads(line)
        for line in Path(argv[1]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    cells: dict[tuple[str, str], list[tuple[str, dict]]] = defaultdict(list)
    for row in rows:
        cell = (row["split"], length_bin(row["email_body"]))
        digest = hashlib.sha256(f"{SALT}:{row['id']}".encode()).hexdigest()
        cells[cell].append((digest, row))

    allocation = quota(Counter({cell: len(items) for cell, items in cells.items()}), TARGET)

    chosen: list[dict] = []
    for cell, items in cells.items():
        items.sort(key=lambda pair: pair[0])
        chosen.extend(row for _, row in items[: allocation[cell]])
    chosen.sort(key=lambda row: row["id"])

    with Path(argv[2]).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "email_subject", "email_body", "words", "reference_summary"])
        for row in chosen:
            writer.writerow(
                [
                    row["id"],
                    row["email_subject"] or "",
                    row["email_body"],
                    len(row["email_body"].split()),
                    "",
                ]
            )

    print(f"selected {len(chosen)} of {len(rows)} cases -> {argv[2]}\n")
    for axis, key in (
        ("split", lambda r: r["split"]),
        ("length", lambda r: length_bin(r["email_body"])),
        ("category", lambda r: r["expected_category"]),
        ("difficulty", lambda r: r["difficulty"]),
    ):
        picked = Counter(key(r) for r in chosen)
        whole = Counter(key(r) for r in rows)
        print(f"  by {axis}:")
        for name in sorted(whole):
            print(
                f"    {name:<10} {picked[name]:>3} of {whole[name]:>3} "
                f"({picked[name] / whole[name] * 100:>3.0f}%)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
