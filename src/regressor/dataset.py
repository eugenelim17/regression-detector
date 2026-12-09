"""The golden dataset: schema, storage, and validation.

The dataset is the definition of "correct" for this whole system, so it is
treated as source code rather than as data: every field is typed, every file is
sorted for reviewable diffs, and the loader refuses anything it cannot fully
validate. A silently-dropped malformed row would quietly shrink the eval and
move every score without a commit explaining why.

Nothing in this module writes example content. Cases are authored by a person
through the `add` CLI (see `regressor.cli`); per the hard rule in CLAUDE.md, a
model may help triage candidates but never supplies a label being scored.
"""

import json
import os
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from regressor.contracts import Category

# --- registered vocabularies ------------------------------------------------

# Slice tags are pre-registered rather than free text. A slice is only useful if
# it names the same thing across every case: "typos" and "typo" as separate tags
# would split one cohort into two undersized ones and quietly weaken the
# per-slice regression signal.
# `uninformative_subject` and `mentions_brand` were added when the dataset was
# authored: both are properties of the email that a classifier could plausibly
# lean on, and both are decidable mechanically, so they can be tagged
# consistently across every case rather than by eye. `mentions_brand` exists to
# answer whether the model is keying on a company name instead of on the
# request.
Slice = Literal[
    "short",
    "typos",
    "mixed_language",
    "sarcastic",
    "ambiguous",
    "long",
    "uninformative_subject",
    "mentions_brand",
]
SLICES: tuple[Slice, ...] = (
    "short",
    "typos",
    "mixed_language",
    "sarcastic",
    "ambiguous",
    "long",
    "uninformative_subject",
    "mentions_brand",
)

Difficulty = Literal["easy", "medium", "hard"]
DIFFICULTIES: tuple[Difficulty, ...] = ("easy", "medium", "hard")

# `authored` means a human wrote the email for this dataset. Anything adapted
# from an outside corpus is marked so licensing and contamination questions
# stay answerable later.
Provenance = Literal["authored", "derived_from_public_corpus"]
PROVENANCES: tuple[Provenance, ...] = ("authored", "derived_from_public_corpus")

# Which half of the dataset a case belongs to. `dev` is what you iterate
# against while tuning a prompt; `holdout` is locked and deliberately not
# looked at, so it can answer the one question `dev` cannot - whether a gain
# came from a better prompt or from fitting the cases you kept re-reading.
# Splits are assigned deterministically once authoring is finished, never at
# authoring time, so no case lands in the holdout because of how it felt to
# write.
Split = Literal["dev", "holdout"]
SPLIT_DEV: Split = "dev"
SPLIT_HOLDOUT: Split = "holdout"
SPLITS: tuple[Split, ...] = (SPLIT_DEV, SPLIT_HOLDOUT)

ID_PREFIX = "gold_"
ID_WIDTH = 4
ID_PATTERN = r"^gold_\d{4}$"
_ID_RE = re.compile(ID_PATTERN)

DATASET_FILENAME = "dataset.jsonl"
SECONDARY_FILENAME = "annotations_secondary.jsonl"
_DATA_DIR_ENV = "REGRESSOR_DATA_DIR"


class DatasetError(ValueError):
    """A dataset file is unreadable or a row cannot be trusted.

    Raised rather than returned: unlike a model response, a broken golden file
    is a broken build. Scoring against a partially-loaded dataset would report
    a score change that no commit explains.
    """


# --- schema -----------------------------------------------------------------


class GoldenExample(BaseModel):
    """One human-authored case the classifier is scored against.

    Frozen and `extra="forbid"`: a typo'd field name is a load error, not a
    silently ignored key that makes the file disagree with what the report
    claims was evaluated.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=ID_PATTERN, description="Stable id, e.g. gold_0042.")
    email_body: str = Field(min_length=1)
    email_subject: str | None = None

    expected_category: Category = Field(description="The single best label, used for reporting.")
    acceptable_categories: tuple[Category, ...] = Field(
        default=(),
        description=(
            "Every label scored as correct. Defaults to just expected_category. Widen it "
            "only for genuinely ambiguous emails, where a second reasonable reading exists."
        ),
    )

    reference_summary: str | None = Field(
        default=None,
        description=(
            "The tier-2 reference summary. Optional, because judged grading is the "
            "expensive tier and only a subset of cases carry one. A case without a "
            "reference is scored on category alone and is skipped by tier 2 rather "
            "than counted as a zero, which would drag the judged score down in "
            "proportion to how many cases lack a reference."
        ),
    )
    difficulty: Difficulty
    slices: tuple[Slice, ...] = ()
    provenance: Provenance
    split: Split = Field(
        default="dev",
        description="Locked holdout membership. Assigned in bulk after authoring, not by hand.",
    )
    notes: str | None = Field(
        default=None,
        description=(
            "Why this case exists - the behaviour it pins down. Optional, for the "
            "same reason `reference_summary` is: an unremarkable case has nothing "
            "to say, and requiring a note for it produces filler that makes the "
            "field useless on the cases that genuinely need one. An absent note is "
            "a valid state; a present-but-blank one is a typo."
        ),
    )
    annotator_id: str = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _default_acceptable_to_expected(cls, data: Any) -> Any:
        """Fill `acceptable_categories` from `expected_category` when omitted.

        Done before validation so the stored row is explicit: a reader of the
        JSONL sees the full accepted set without knowing this default exists.
        """
        if isinstance(data, dict) and not data.get("acceptable_categories"):
            expected = data.get("expected_category")
            if expected is not None:
                return {**data, "acceptable_categories": [expected]}
        return data

    @model_validator(mode="after")
    def _check_invariants(self) -> Self:
        if self.expected_category not in self.acceptable_categories:
            raise ValueError(
                f"expected_category {self.expected_category!r} must appear in "
                f"acceptable_categories {list(self.acceptable_categories)!r}"
            )
        if len(set(self.acceptable_categories)) != len(self.acceptable_categories):
            raise ValueError(
                f"acceptable_categories contains duplicates: {list(self.acceptable_categories)!r}"
            )
        if len(set(self.slices)) != len(self.slices):
            raise ValueError(f"slices contains duplicates: {list(self.slices)!r}")
        # min_length=1 accepts "   ", which is empty for every purpose here.
        if not self.email_body.strip():
            raise ValueError("email_body is empty or whitespace only")
        # An absent summary is a valid state; a present-but-blank one is a typo.
        if self.reference_summary is not None and not self.reference_summary.strip():
            raise ValueError("reference_summary is empty or whitespace only")
        if self.notes is not None and not self.notes.strip():
            raise ValueError("notes is empty or whitespace only")
        return self

    def to_json_line(self) -> str:
        """Serialise to one JSONL line with stable key order."""
        return json.dumps(self.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)


# --- paths ------------------------------------------------------------------


def default_data_dir() -> Path:
    """Where golden files live when a caller does not say.

    Resolved from the working directory so the same code finds `/app/data/golden`
    in the container and `./data/golden` in a checkout. `REGRESSOR_DATA_DIR`
    overrides both, which is what the tests use to stay off the real dataset.
    """
    override = os.environ.get(_DATA_DIR_ENV)
    return Path(override) if override else Path.cwd() / "data" / "golden"


def dataset_path(data_dir: Path | None = None) -> Path:
    return (data_dir if data_dir is not None else default_data_dir()) / DATASET_FILENAME


def secondary_path(data_dir: Path | None = None) -> Path:
    return (data_dir if data_dir is not None else default_data_dir()) / SECONDARY_FILENAME


# --- ids --------------------------------------------------------------------


def format_id(number: int) -> str:
    return f"{ID_PREFIX}{number:0{ID_WIDTH}d}"


def parse_id(example_id: str) -> int:
    if not _ID_RE.match(example_id):
        raise DatasetError(f"malformed id {example_id!r}: expected {ID_PATTERN}")
    return int(example_id[len(ID_PREFIX) :])


def next_id(examples: Sequence[GoldenExample]) -> str:
    """The next free id.

    Derived from the maximum rather than the count so that deleting a case
    never re-issues an id a baseline or report already refers to.
    """
    if not examples:
        return format_id(1)
    return format_id(max(parse_id(example.id) for example in examples) + 1)


# --- storage ----------------------------------------------------------------


def load_examples(path: Path) -> tuple[GoldenExample, ...]:
    """Load and fully validate a JSONL file. Missing file means empty dataset.

    A missing file is not an error: the dataset legitimately starts empty and
    the CLI must be able to add the first case.
    """
    if not path.exists():
        return ()

    examples: list[GoldenExample] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            record = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
        try:
            examples.append(GoldenExample.model_validate(record))
        except ValidationError as exc:
            raise DatasetError(f"{path}:{line_no}: {exc}") from exc
    return tuple(examples)


def write_examples(path: Path, examples: Iterable[GoldenExample]) -> None:
    """Write the whole file, sorted by id.

    Sorting is the reason this exists: a stable order means a review diff shows
    the case that changed rather than a reshuffle of the entire file.
    """
    ordered = sorted(examples, key=lambda example: parse_id(example.id))
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(f"{example.to_json_line()}\n" for example in ordered)
    path.write_text(body, encoding="utf-8")


def append_example(path: Path, example: GoldenExample) -> None:
    """Add one example, keeping the file sorted by id.

    The common case - a freshly issued id, larger than every existing one - is a
    cheap append. Anything that would break sort order triggers a full rewrite,
    so the sorted invariant holds no matter how the id was chosen.
    """
    existing = load_examples(path)
    if any(other.id == example.id for other in existing):
        raise DatasetError(f"{path}: id {example.id!r} is already present")

    keeps_order = not existing or parse_id(example.id) > parse_id(existing[-1].id)
    if not keeps_order:
        write_examples(path, [*existing, example])
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"{example.to_json_line()}\n")


# --- validation -------------------------------------------------------------


@dataclass(frozen=True)
class ValidationReport:
    """The result of checking one dataset file.

    Errors are accumulated rather than raised one at a time: a person fixing a
    hand-edited file wants the whole list, not a fix-rerun-discover loop.
    """

    path: Path
    total: int
    errors: list[str] = field(default_factory=list)
    per_category: dict[str, int] = field(default_factory=dict)
    per_slice: dict[str, int] = field(default_factory=dict)
    per_difficulty: dict[str, int] = field(default_factory=dict)
    per_annotator: dict[str, int] = field(default_factory=dict)
    per_split: dict[str, int] = field(default_factory=dict)
    unsliced: int = 0
    with_summary: int = 0
    with_notes: int = 0

    @property
    def ok(self) -> bool:
        return not self.errors


def _id_errors(
    raw_id: str,
    line_no: int,
    seen_ids: dict[str, int],
    previous_number: int | None,
    known_ids: Sequence[str] | None,
) -> list[str]:
    """Uniqueness, sort order, and cross-file membership for one row's id.

    `seen_ids` is updated in place so the caller stays a simple loop.
    """
    found: list[str] = []

    if raw_id in seen_ids:
        found.append(
            f"line {line_no}: duplicate id {raw_id!r} (first seen on line {seen_ids[raw_id]})"
        )
    else:
        seen_ids[raw_id] = line_no

    if previous_number is not None and parse_id(raw_id) < previous_number:
        found.append(
            f"line {line_no}: id {raw_id!r} is out of order; the file must be "
            f"sorted by id so diffs stay reviewable"
        )

    if known_ids is not None and raw_id not in set(known_ids):
        found.append(
            f"line {line_no}: id {raw_id!r} is not in the primary dataset, so this "
            f"annotation has nothing to be compared against"
        )

    return found


def _named_invariant_errors(record: Any, line_no: int) -> list[tuple[str, str]]:
    """Re-check the invariants `validate` promises, directly on the raw record.

    Pydantic runs model-level validators only once every field has validated,
    so an unrelated field error on the same row would otherwise hide these.
    Each entry is (marker, message); the marker is used to avoid printing the
    same problem twice when the schema already caught it.
    """
    if not isinstance(record, dict):
        return []

    found: list[tuple[str, str]] = []

    body = record.get("email_body")
    if isinstance(body, str) and not body.strip():
        found.append(
            ("email_body is empty", f"line {line_no}: email_body is empty or whitespace only")
        )

    summary = record.get("reference_summary")
    if isinstance(summary, str) and not summary.strip():
        found.append(
            (
                "reference_summary is empty",
                f"line {line_no}: reference_summary is empty or whitespace only",
            )
        )

    note = record.get("notes")
    if isinstance(note, str) and not note.strip():
        found.append(("notes is empty", f"line {line_no}: notes is empty or whitespace only"))

    expected = record.get("expected_category")
    acceptable = record.get("acceptable_categories")
    if (
        isinstance(expected, str)
        and isinstance(acceptable, list)
        and acceptable
        and expected not in acceptable
    ):
        found.append(
            (
                "must appear in acceptable_categories",
                f"line {line_no}: expected_category {expected!r} must appear in "
                f"acceptable_categories {acceptable!r}",
            )
        )

    return found


def validate_file(path: Path, known_ids: Sequence[str] | None = None) -> ValidationReport:
    """Check one dataset file and count its coverage.

    `known_ids`, when given, requires every row's id to appear in that set. It
    is how the secondary annotation file is held to labelling the same emails
    as the primary dataset - the only way the two are comparable.
    """
    errors: list[str] = []
    examples: list[GoldenExample] = []
    seen_ids: dict[str, int] = {}

    if not path.exists():
        return ValidationReport(path=path, total=0, errors=[f"{path}: file does not exist"])

    previous_number: int | None = None
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw_line.strip():
            continue

        try:
            record = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            errors.append(f"line {line_no}: invalid JSON: {exc}")
            continue

        row_errors: list[str] = []

        # Id checks run on the raw record, before schema validation. A row that
        # fails on some other field would otherwise skip these entirely, so one
        # unregistered slice tag could hide every duplicate id in the file.
        raw_id = record.get("id") if isinstance(record, dict) else None
        if isinstance(raw_id, str) and _ID_RE.match(raw_id):
            row_errors.extend(_id_errors(raw_id, line_no, seen_ids, previous_number, known_ids))
            previous_number = parse_id(raw_id)

        try:
            example = GoldenExample.model_validate(record)
        except ValidationError as exc:
            for detail in exc.errors():
                location = ".".join(str(part) for part in detail["loc"]) or "(root)"
                row_errors.append(f"line {line_no}: {location}: {detail['msg']}")
        else:
            examples.append(example)

        for marker, message in _named_invariant_errors(record, line_no):
            if not any(marker in existing for existing in row_errors):
                row_errors.append(message)

        errors.extend(row_errors)

    category_counts = Counter(example.expected_category for example in examples)
    slice_counts: Counter[str] = Counter()
    for example in examples:
        slice_counts.update(example.slices)

    return ValidationReport(
        path=path,
        total=len(examples),
        errors=errors,
        per_category={
            name: category_counts.get(name, 0)
            for name in ("billing", "technical", "account", "general")
        },
        per_slice={name: slice_counts.get(name, 0) for name in SLICES},
        per_difficulty={
            name: sum(1 for e in examples if e.difficulty == name) for name in DIFFICULTIES
        },
        per_annotator=dict(sorted(Counter(e.annotator_id for e in examples).items())),
        per_split={name: sum(1 for e in examples if e.split == name) for name in SPLITS},
        unsliced=sum(1 for example in examples if not example.slices),
        with_summary=sum(1 for example in examples if example.reference_summary is not None),
        with_notes=sum(1 for example in examples if example.notes is not None),
    )
