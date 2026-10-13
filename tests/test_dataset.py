"""Tests for the golden dataset schema, storage, and validation.

The fixtures below are deliberately meaningless placeholder strings, not
support emails. Real cases are human-authored and live only in `data/golden/`;
inventing plausible ones here would blur the line the project's hard rule
draws, and a fixture that drifted into the dataset would be an unreviewed
label. Nothing in this file writes to `data/golden/`.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from regressor.dataset import (
    DATASET_FILENAME,
    SECONDARY_FILENAME,
    SPLITS,
    DatasetError,
    GoldenExample,
    append_example,
    dataset_path,
    format_id,
    load_examples,
    next_id,
    parse_id,
    secondary_path,
    validate_file,
    write_examples,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_DIR = REPO_ROOT / "data" / "golden"


def record(**overrides: Any) -> dict[str, Any]:
    """A minimal schema-valid row. Placeholder text only."""
    base: dict[str, Any] = {
        "id": "gold_0001",
        "email_subject": "subject placeholder",
        "email_body": "body placeholder",
        "expected_category": "billing",
        "reference_summary": "summary placeholder",
        "difficulty": "easy",
        "slices": [],
        "provenance": "authored",
        "notes": "placeholder fixture",
        "annotator_id": "tester",
    }
    base.update(overrides)
    return base


def example(**overrides: Any) -> GoldenExample:
    return GoldenExample.model_validate(record(**overrides))


# --- the committed dataset -------------------------------------------------


def test_no_email_body_in_the_dataset_is_empty() -> None:
    """An empty body would score the model on nothing and still count as a case."""
    path = GOLDEN_DIR / DATASET_FILENAME
    assert path.exists(), f"{path} is a tracked file and must exist"

    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        body = row.get("email_body")
        assert isinstance(body, str), f"line {line_no}: email_body missing or not a string"
        assert body.strip(), f"line {line_no}: email_body is empty or whitespace only"


def test_no_email_body_in_the_secondary_file_is_empty() -> None:
    path = GOLDEN_DIR / SECONDARY_FILENAME
    assert path.exists(), f"{path} is a tracked file and must exist"

    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        body = row.get("email_body")
        assert isinstance(body, str), f"line {line_no}: email_body missing or not a string"
        assert body.strip(), f"line {line_no}: email_body is empty or whitespace only"


def test_committed_dataset_validates() -> None:
    """Whatever is committed must pass the same checks the CLI applies."""
    report = validate_file(GOLDEN_DIR / DATASET_FILENAME)
    assert report.errors == []


# --- schema ----------------------------------------------------------------


def test_acceptable_categories_defaults_to_the_expected_one() -> None:
    assert example().acceptable_categories == ("billing",)


def test_acceptable_categories_is_kept_when_given() -> None:
    widened = example(expected_category="billing", acceptable_categories=["billing", "general"])
    assert widened.acceptable_categories == ("billing", "general")


def test_expected_category_must_be_acceptable() -> None:
    with pytest.raises(ValidationError, match="must appear in acceptable_categories"):
        example(expected_category="billing", acceptable_categories=["general"])


def test_unregistered_slice_tag_is_rejected() -> None:
    with pytest.raises(ValidationError):
        example(slices=["urgent"])


def test_registered_slice_tags_are_accepted() -> None:
    assert example(slices=["short", "typos"]).slices == ("short", "typos")


def test_duplicate_slice_tags_are_rejected() -> None:
    with pytest.raises(ValidationError, match="slices contains duplicates"):
        example(slices=["short", "short"])


def test_whitespace_only_reference_summary_is_rejected() -> None:
    with pytest.raises(ValidationError, match="reference_summary is empty"):
        example(reference_summary="   ")


def test_reference_summary_may_be_absent() -> None:
    """Only a subset of cases carry a tier-2 reference; the rest are tier 1 only."""
    row = record()
    del row["reference_summary"]
    assert GoldenExample.model_validate(row).reference_summary is None


def test_an_absent_reference_summary_is_distinct_from_a_blank_one() -> None:
    """None means never supplied; "" means supplied and empty, which is a typo."""
    assert example(reference_summary=None).reference_summary is None
    with pytest.raises(ValidationError, match="reference_summary is empty"):
        example(reference_summary="")


def test_split_defaults_to_dev() -> None:
    """Holdout membership is assigned in bulk later, so authoring never sets it."""
    assert example().split == "dev"


def test_split_accepts_every_registered_value() -> None:
    for name in SPLITS:
        assert example(split=name).split == name


def test_unregistered_split_is_rejected() -> None:
    with pytest.raises(ValidationError):
        example(split="test")


def test_whitespace_only_email_body_is_rejected() -> None:
    with pytest.raises(ValidationError, match="email_body is empty"):
        example(email_body="  \n ")


def test_empty_email_body_is_rejected() -> None:
    with pytest.raises(ValidationError):
        example(email_body="")


def test_malformed_id_is_rejected() -> None:
    with pytest.raises(ValidationError):
        example(id="gold_42")


def test_unknown_field_is_rejected() -> None:
    """A typo'd key must fail loudly rather than be silently dropped."""
    with pytest.raises(ValidationError):
        example(expected_catgeory="billing")


def test_notes_may_be_absent() -> None:
    """An unremarkable case has nothing to explain; a forced note is filler."""
    payload = record()
    del payload["notes"]
    assert GoldenExample.model_validate(payload).notes is None


def test_an_absent_note_is_distinct_from_a_blank_one() -> None:
    """None means nothing to say; "" means a note was started and lost."""
    assert example(notes=None).notes is None
    with pytest.raises(ValidationError, match="notes is empty"):
        example(notes="")


def test_whitespace_only_notes_is_rejected() -> None:
    with pytest.raises(ValidationError, match="notes is empty"):
        example(notes="   ")


# --- ids -------------------------------------------------------------------


def test_next_id_starts_at_one() -> None:
    assert next_id([]) == "gold_0001"


def test_next_id_follows_the_maximum_not_the_count() -> None:
    """Deleting a case must never let a retired id be reissued."""
    examples = [example(id="gold_0001"), example(id="gold_0009")]
    assert next_id(examples) == "gold_0010"


def test_parse_id_rejects_a_malformed_id() -> None:
    with pytest.raises(DatasetError):
        parse_id("gold_42")


def test_format_id_pads_to_four_digits() -> None:
    assert format_id(42) == "gold_0042"


# --- storage ---------------------------------------------------------------


def test_missing_file_loads_as_an_empty_dataset(tmp_path: Path) -> None:
    assert load_examples(tmp_path / "absent.jsonl") == ()


def test_append_then_load_round_trips(tmp_path: Path) -> None:
    path = tmp_path / DATASET_FILENAME
    original = example(id="gold_0001", slices=["short"])
    append_example(path, original)

    loaded = load_examples(path)
    assert loaded == (original,)


def test_append_rejects_a_duplicate_id(tmp_path: Path) -> None:
    path = tmp_path / DATASET_FILENAME
    append_example(path, example(id="gold_0001"))
    with pytest.raises(DatasetError, match="already present"):
        append_example(path, example(id="gold_0001"))


def test_append_keeps_the_file_sorted_by_id(tmp_path: Path) -> None:
    """Out-of-order ids trigger a rewrite so diffs stay reviewable."""
    path = tmp_path / DATASET_FILENAME
    append_example(path, example(id="gold_0005"))
    append_example(path, example(id="gold_0002"))

    assert [item.id for item in load_examples(path)] == ["gold_0002", "gold_0005"]


def test_write_examples_sorts(tmp_path: Path) -> None:
    path = tmp_path / DATASET_FILENAME
    write_examples(path, [example(id="gold_0003"), example(id="gold_0001")])
    assert [item.id for item in load_examples(path)] == ["gold_0001", "gold_0003"]


def test_load_reports_the_line_of_a_bad_row(tmp_path: Path) -> None:
    path = tmp_path / DATASET_FILENAME
    path.write_text(f"{example(id='gold_0001').to_json_line()}\nnot json\n", encoding="utf-8")
    with pytest.raises(DatasetError, match=":2:"):
        load_examples(path)


def test_blank_lines_are_ignored(tmp_path: Path) -> None:
    path = tmp_path / DATASET_FILENAME
    path.write_text(f"\n{example(id='gold_0001').to_json_line()}\n\n", encoding="utf-8")
    assert len(load_examples(path)) == 1


# --- validation ------------------------------------------------------------


def test_validate_reports_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / DATASET_FILENAME
    line = example(id="gold_0001").to_json_line()
    path.write_text(f"{line}\n{line}\n", encoding="utf-8")

    report = validate_file(path)
    assert not report.ok
    assert any("duplicate id" in message for message in report.errors)


def test_validate_reports_out_of_order_ids(tmp_path: Path) -> None:
    path = tmp_path / DATASET_FILENAME
    path.write_text(
        f"{example(id='gold_0005').to_json_line()}\n{example(id='gold_0002').to_json_line()}\n",
        encoding="utf-8",
    )

    report = validate_file(path)
    assert any("out of order" in message for message in report.errors)


def test_validate_reports_an_unregistered_slice_with_its_line(tmp_path: Path) -> None:
    path = tmp_path / DATASET_FILENAME
    payload = record(slices=["urgent"])
    path.write_text(f"{json.dumps(payload)}\n", encoding="utf-8")

    report = validate_file(path)
    assert not report.ok
    assert any("line 1" in message and "slices" in message for message in report.errors)


def test_validate_reports_an_empty_reference_summary(tmp_path: Path) -> None:
    path = tmp_path / DATASET_FILENAME
    path.write_text(f"{json.dumps(record(reference_summary='  '))}\n", encoding="utf-8")

    report = validate_file(path)
    assert any("reference_summary is empty" in message for message in report.errors)


def test_validate_reports_an_empty_note(tmp_path: Path) -> None:
    path = tmp_path / DATASET_FILENAME
    path.write_text(f"{json.dumps(record(notes='  '))}\n", encoding="utf-8")

    report = validate_file(path)
    assert any("notes is empty" in message for message in report.errors)


def test_validate_counts_cases_carrying_a_note(tmp_path: Path) -> None:
    """The count exists so a dataset of unexplained cases is visible, not implied."""
    path = tmp_path / DATASET_FILENAME
    annotated = record(id="gold_0001")
    bare = record(id="gold_0002")
    del bare["notes"]
    path.write_text(
        f"{json.dumps(annotated)}\n{json.dumps(bare)}\n",
        encoding="utf-8",
    )

    report = validate_file(path)
    assert report.errors == []
    assert report.total == 2
    assert report.with_notes == 1


def test_validate_counts_per_category_and_slice(tmp_path: Path) -> None:
    path = tmp_path / DATASET_FILENAME
    write_examples(
        path,
        [
            example(id="gold_0001", expected_category="billing", slices=["short"]),
            example(id="gold_0002", expected_category="billing", slices=["short", "typos"]),
            example(id="gold_0003", expected_category="technical", slices=[]),
        ],
    )

    report = validate_file(path)
    assert report.ok
    assert report.total == 3
    assert report.per_category["billing"] == 2
    assert report.per_category["technical"] == 1
    assert report.per_category["account"] == 0
    assert report.per_slice["short"] == 2
    assert report.per_slice["typos"] == 1
    assert report.unsliced == 1


def test_validate_counts_splits_and_summary_coverage(tmp_path: Path) -> None:
    path = tmp_path / DATASET_FILENAME
    rows = [
        record(id="gold_0001", split="dev"),
        record(id="gold_0002", split="dev"),
        record(id="gold_0003", split="holdout"),
    ]
    del rows[1]["reference_summary"]
    path.write_text("".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8")

    report = validate_file(path)

    assert report.ok
    assert report.per_split == {"dev": 2, "holdout": 1}
    assert report.with_summary == 2


def test_validate_flags_a_secondary_id_absent_from_the_primary(tmp_path: Path) -> None:
    """A secondary annotation of an unknown id has nothing to be compared against."""
    path = tmp_path / SECONDARY_FILENAME
    write_examples(path, [example(id="gold_0007")])

    report = validate_file(path, known_ids=["gold_0001"])
    assert not report.ok
    assert any("not in the primary dataset" in message for message in report.errors)


def test_validate_accepts_a_secondary_id_present_in_the_primary(tmp_path: Path) -> None:
    path = tmp_path / SECONDARY_FILENAME
    write_examples(path, [example(id="gold_0007")])

    report = validate_file(path, known_ids=["gold_0007"])
    assert report.ok


def test_validate_reports_a_missing_file(tmp_path: Path) -> None:
    report = validate_file(tmp_path / "absent.jsonl")
    assert not report.ok
    assert any("does not exist" in message for message in report.errors)


# --- path resolution -------------------------------------------------------


def test_data_dir_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REGRESSOR_DATA_DIR", str(tmp_path))
    assert dataset_path() == tmp_path / DATASET_FILENAME
    assert secondary_path() == tmp_path / SECONDARY_FILENAME


def test_explicit_data_dir_beats_the_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REGRESSOR_DATA_DIR", str(tmp_path / "ignored"))
    assert dataset_path(tmp_path) == tmp_path / DATASET_FILENAME


def test_a_malformed_row_does_not_hide_duplicate_ids(tmp_path: Path) -> None:
    """Id checks must not be skipped just because another field failed.

    Regression guard: these checks once ran only after full schema validation,
    so a single unregistered slice tag suppressed every duplicate-id report in
    the file.
    """
    path = tmp_path / DATASET_FILENAME
    good = json.dumps(record(id="gold_0001"))
    broken_same_id = json.dumps(record(id="gold_0001", slices=["urgent"]))
    path.write_text(f"{good}\n{broken_same_id}\n", encoding="utf-8")

    report = validate_file(path)
    assert any("duplicate id" in message for message in report.errors)
    assert any("slices" in message for message in report.errors)


def test_a_malformed_row_does_not_hide_out_of_order_ids(tmp_path: Path) -> None:
    path = tmp_path / DATASET_FILENAME
    first = json.dumps(record(id="gold_0005"))
    broken_earlier = json.dumps(record(id="gold_0002", difficulty="impossible"))
    path.write_text(f"{first}\n{broken_earlier}\n", encoding="utf-8")

    report = validate_file(path)
    assert any("out of order" in message for message in report.errors)


def test_a_field_error_does_not_hide_an_empty_reference_summary(tmp_path: Path) -> None:
    """Pydantic skips model validators after a field error; validate must not."""
    path = tmp_path / DATASET_FILENAME
    payload = record(reference_summary="   ", slices=["urgent"])
    path.write_text(f"{json.dumps(payload)}\n", encoding="utf-8")

    report = validate_file(path)
    assert any("reference_summary is empty" in message for message in report.errors)
    assert any("slices" in message for message in report.errors)


def test_a_field_error_does_not_hide_an_unacceptable_expected_category(tmp_path: Path) -> None:
    path = tmp_path / DATASET_FILENAME
    payload = record(
        expected_category="general",
        acceptable_categories=["billing"],
        difficulty="impossible",
    )
    path.write_text(f"{json.dumps(payload)}\n", encoding="utf-8")

    report = validate_file(path)
    assert any("must appear in acceptable_categories" in message for message in report.errors)


def test_an_invariant_is_not_reported_twice(tmp_path: Path) -> None:
    """When the schema already caught it, the raw re-check must stay quiet."""
    path = tmp_path / DATASET_FILENAME
    path.write_text(f"{json.dumps(record(reference_summary='  '))}\n", encoding="utf-8")

    report = validate_file(path)
    matching = [m for m in report.errors if "reference_summary is empty" in m]
    assert len(matching) == 1
