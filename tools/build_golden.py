"""Build `data/golden/dataset.jsonl` from the pass-3 labelling sheet.

Run once, after labelling is finished:

    python tools/build_golden.py "pass3-labeling-sheet.csv"

This script is checked in because the dataset is only reproducible if the step
that produced it is. Every derived field below - ids, slice tags, the holdout
split - is a pure function of the sheet, so re-running it on the same input
gives a byte-identical file. Nothing here invents content: the email text, the
category, the difficulty and the notes all come from the sheet, which a person
filled in.

Rows are constructed through `GoldenExample`, so the schema validates at build
time. An invalid row fails here rather than producing a file that `validate`
has to catch later.
"""

from __future__ import annotations

import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

from regressor.contracts import CATEGORIES, Category
from regressor.dataset import (
    GoldenExample,
    Slice,
    dataset_path,
    format_id,
    write_examples,
)

ANNOTATOR_ID = "eugene"

# Everything in the dataset came from the public support corpus by way of the
# author rewriting each case as an email, so provenance is uniform.
PROVENANCE = "derived_from_public_corpus"

# The size of the locked holdout, as a share of the dataset.
HOLDOUT_SHARE = 0.20

# Changing the salt reshuffles the holdout, which would invalidate every
# baseline already recorded against it. It is a constant on purpose.
HOLDOUT_SALT = "regressor-holdout-v1"

# A long email is one over this many words. The cut sits in the empty band
# between the two clusters the dataset actually has (nothing falls between 46
# and 128 words), so no case is near the boundary and the tag is stable.
LONG_WORDS = 50

# `mixed_language` is a list rather than a rule because the phenomenon is not
# mechanically detectable: c0343's subject is in Chinese characters, which a
# non-ASCII test would catch, but c0398's "Ajuda" is Portuguese written in
# plain ASCII, which no character test can distinguish from English. Encoding
# the two by hand keeps the tag consistent instead of catching one and missing
# the other. Both are facts about the text, not judgements about the label.
MIXED_LANGUAGE_IDS = frozenset({"c0343", "c0398"})


def _canonical(categories: set[Category]) -> tuple[Category, ...]:
    """Order a category set the one way, so stored rows compare as strings."""
    return tuple(name for name in CATEGORIES if name in categories)


def _acceptable(expected: Category, extra_field: str) -> tuple[Category, ...]:
    """Union the sheet's alternatives with the primary label.

    The sheet records only the *alternative* routings, because asking someone
    to retype the answer they just gave invites a mismatch. The schema wants
    the full accepted set, so the primary is added back here.
    """
    names: set[Category] = {expected}
    for raw in extra_field.split(","):
        name = raw.strip()
        if not name:
            continue
        if name not in CATEGORIES:
            raise ValueError(f"unknown acceptable category {name!r}")
        names.add(name)  # type: ignore[arg-type]
    return _canonical(names)


def _slices(row: dict[str, str], acceptable: tuple[Category, ...]) -> tuple[Slice, ...]:
    """Tag the mechanically decidable properties of the email.

    Each of these is a fact about the input text, computed the same way for
    every case. None of them is a judgement, which is what makes them usable
    as slices: a cohort is only meaningful if its membership rule did not
    drift while the dataset was being built.
    """
    found: list[Slice] = []
    word_count = len(row["email_body"].split())
    found.append("long" if word_count > LONG_WORDS else "short")

    # More than one defensible routing exists - the author said so by naming a
    # second acceptable category.
    if len(acceptable) > 1:
        found.append("ambiguous")

    if row["subject_informative"].strip().upper() == "FALSE":
        found.append("uninformative_subject")

    if row["mentions_brand"].strip().upper() == "TRUE":
        found.append("mentions_brand")

    if row["candidate_id"] in MIXED_LANGUAGE_IDS:
        found.append("mixed_language")

    return tuple(found)


def _holdout_quota(counts: Counter[str]) -> dict[str, int]:
    """How many cases each category contributes to the holdout.

    Rounding each category independently loses a case (6+7+5+5 = 23 of 24), so
    the remainder is allocated by largest fractional part, with ties broken
    alphabetically. Stated explicitly because an arbitrary choice made in
    passing is the kind of thing that cannot be reconstructed a year later.
    """
    total = sum(counts.values())
    target = round(total * HOLDOUT_SHARE)

    exact = {name: counts[name] * HOLDOUT_SHARE for name in counts}
    quota = {name: int(value) for name, value in exact.items()}

    remaining = target - sum(quota.values())
    ranked = sorted(counts, key=lambda name: (-(exact[name] - quota[name]), name))
    for name in ranked[:remaining]:
        quota[name] += 1
    return quota


def _holdout_ids(rows: list[tuple[str, Category]], quota: dict[str, int]) -> set[str]:
    """Pick the holdout deterministically from the ids themselves.

    Hashing the id means the choice depends on nothing but the dataset and the
    salt - no random seed to lose, no ordering to preserve, and the same
    selection on any machine. Stratifying by category keeps the holdout's class
    balance from drifting away from the dev set's, which would make the two
    numbers answer different questions.
    """
    by_category: dict[str, list[tuple[str, str]]] = {}
    for example_id, category in rows:
        digest = hashlib.sha256(f"{HOLDOUT_SALT}:{example_id}".encode()).hexdigest()
        by_category.setdefault(category, []).append((digest, example_id))

    chosen: set[str] = set()
    for category, entries in by_category.items():
        entries.sort()
        chosen.update(example_id for _, example_id in entries[: quota[category]])
    return chosen


def build(sheet: Path) -> tuple[GoldenExample, ...]:
    with sheet.open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))

    # Ordered by candidate_id, not by the sheet's shuffled label_order: the
    # shuffle existed to stop the labeller seeing runs of one category, and has
    # no meaning once labelling is done. Sorting by candidate_id makes gold ids
    # trace back to the corpus in order.
    rows.sort(key=lambda row: row["candidate_id"])

    ids_and_categories: list[tuple[str, Category]] = []
    for number, row in enumerate(rows, start=1):
        row["_id"] = format_id(number)
        ids_and_categories.append((row["_id"], row["expected_category"]))  # type: ignore[arg-type]

    quota = _holdout_quota(Counter(category for _, category in ids_and_categories))
    holdout = _holdout_ids(ids_and_categories, quota)

    examples: list[GoldenExample] = []
    for row in rows:
        expected: Category = row["expected_category"]  # type: ignore[assignment]
        acceptable = _acceptable(expected, row["acceptable_categories"])
        examples.append(
            GoldenExample(
                id=row["_id"],
                # A blank cell means the email genuinely had no subject line,
                # which is None rather than "": an absent subject and an empty
                # one are different claims, and one of these cases exists to
                # test exactly that.
                email_subject=row["email_subject"].strip() or None,
                email_body=row["email_body"],
                expected_category=expected,
                acceptable_categories=acceptable,
                reference_summary=None,
                difficulty=row["difficulty"],  # type: ignore[arg-type]
                slices=_slices(row, acceptable),
                provenance=PROVENANCE,
                split="holdout" if row["_id"] in holdout else "dev",
                notes=row["notes"].strip() or None,
                annotator_id=ANNOTATOR_ID,
            )
        )
    return tuple(examples)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(f"usage: {argv[0]} <pass3-labeling-sheet.csv>", file=sys.stderr)
        return 2

    sheet = Path(argv[1])
    examples = build(sheet)
    out = dataset_path()
    write_examples(out, examples)

    print(f"wrote {len(examples)} examples to {out}")
    for name in CATEGORIES:
        total = sum(1 for e in examples if e.expected_category == name)
        held = sum(1 for e in examples if e.expected_category == name and e.split == "holdout")
        print(f"  {name:<10} {total:>3}  (holdout {held}, dev {total - held})")
    print(f"  {'holdout':<10} {sum(1 for e in examples if e.split == 'holdout'):>3}")
    slice_counts: Counter[str] = Counter()
    for example in examples:
        slice_counts.update(example.slices)
    for name, count in sorted(slice_counts.items()):
        print(f"  slice {name:<22} {count:>3}")
    print(f"  with notes {sum(1 for e in examples if e.notes is not None)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
