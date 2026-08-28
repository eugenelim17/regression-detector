"""Tests for the command line entry points.

These drive `main()` directly with an explicit --data-dir, so no test ever
touches the real `data/golden/` files.
"""

import json
from pathlib import Path

import pytest

from regressor.cli import main
from regressor.dataset import DATASET_FILENAME, SECONDARY_FILENAME


def empty_dataset(tmp_path: Path) -> Path:
    (tmp_path / DATASET_FILENAME).write_text("", encoding="utf-8")
    (tmp_path / SECONDARY_FILENAME).write_text("", encoding="utf-8")
    return tmp_path


# --- the session's acceptance criterion ------------------------------------


def test_validate_on_an_empty_dataset_succeeds_and_reports_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`regressor dataset validate` must run on an empty file and report zero.

    The dataset legitimately starts empty - cases are authored by hand over
    time - so an empty file is a valid state, not an error.
    """
    code = main(["--data-dir", str(empty_dataset(tmp_path)), "dataset", "validate"])

    assert code == 0
    assert "0 example(s)" in capsys.readouterr().out


def test_validate_secondary_on_empty_files_succeeds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["--data-dir", str(empty_dataset(tmp_path)), "dataset", "validate", "--secondary"])

    assert code == 0
    assert "0 example(s)" in capsys.readouterr().out


# --- failure paths ---------------------------------------------------------


def test_validate_fails_when_the_dataset_file_is_absent(tmp_path: Path) -> None:
    assert main(["--data-dir", str(tmp_path), "dataset", "validate"]) == 1


def test_validate_fails_on_a_malformed_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    row = {
        "id": "gold_0001",
        "email_body": "placeholder",
        "email_subject": None,
        "expected_category": "billing",
        "acceptable_categories": ["billing"],
        "reference_summary": "placeholder",
        "difficulty": "impossible",
        "slices": [],
        "provenance": "authored",
        "notes": "n",
        "annotator_id": "a",
    }
    (tmp_path / DATASET_FILENAME).write_text(f"{json.dumps(row)}\n", encoding="utf-8")

    code = main(["--data-dir", str(tmp_path), "dataset", "validate"])

    assert code == 1
    assert "difficulty" in capsys.readouterr().out


# --- entry point wiring ----------------------------------------------------


def test_bare_invocation_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    """The container smoke check runs the entry point with no arguments."""
    assert main([]) == 0
    assert "regressor" in capsys.readouterr().out


def test_dataset_group_without_a_subcommand_is_a_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["dataset"]) == 2
    assert "validate" in capsys.readouterr().out
