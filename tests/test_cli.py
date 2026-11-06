"""Tests for the command line entry points.

These drive `main()` directly with an explicit --data-dir, so no test ever
touches the real `data/golden/` files.
"""

import json
from pathlib import Path

import pytest

from regressor.cli import _select_examples, main
from regressor.dataset import DATASET_FILENAME, SECONDARY_FILENAME, GoldenExample
from regressor.store import open_store
from tests.factories import MODEL, UNPRICED_MODEL, golden
from tests.stubs import StubProvider, classification, verdict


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


# --- run --------------------------------------------------------------------
#
# These drive `main()` with an explicit --data-dir, --prompts-dir and --db, so
# no test touches the real dataset, the real prompts, or the developer's run
# log. The one test that actually evaluates swaps the provider client out at the
# runner's seam; nothing here makes a live call.


def prompt_file(tmp_path: Path, prompt_id: str = "t_cli", snapshot: str = MODEL) -> Path:
    directory = tmp_path / "prompts"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{prompt_id}.yaml").write_text(
        f"prompt_id: {prompt_id}\n"
        f"model_snapshot: {snapshot}\n"
        "temperature: 0.0\n"
        'system_prompt: "Classify the email and summarise it."\n',
        encoding="utf-8",
    )
    return directory


def dataset_with(tmp_path: Path, *examples: GoldenExample) -> Path:
    directory = tmp_path / "data"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / DATASET_FILENAME).write_text(
        "".join(f"{example.to_json_line()}\n" for example in examples), encoding="utf-8"
    )
    return directory


def run_argv(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--data-dir",
        str(tmp_path / "data"),
        "run",
        "--prompt",
        "t_cli",
        "--prompts-dir",
        str(tmp_path / "prompts"),
        "--db",
        str(tmp_path / "runs.db"),
        *extra,
    ]


def test_dry_run_prints_the_plan_and_records_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    prompt_file(tmp_path)
    dataset_with(tmp_path, golden("gold_0001"), golden("gold_0002"))

    code = main(run_argv(tmp_path, "--dry-run", "--no-judge"))

    out = capsys.readouterr().out
    assert code == 0
    assert "about to run" in out
    assert "estimated spend" in out
    assert not (tmp_path / "runs.db").exists()


def test_the_default_split_is_dev_so_the_holdout_stays_unread(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The holdout answers one question, and only while it has not been read."""
    prompt_file(tmp_path)
    dataset_with(
        tmp_path,
        golden("gold_0001"),
        golden("gold_0002", split="holdout"),
        golden("gold_0003", split="holdout"),
    )

    code = main(run_argv(tmp_path, "--dry-run", "--no-judge"))

    assert code == 0
    assert "dev (1 case(s)" in capsys.readouterr().out


def test_reading_the_holdout_is_announced_as_spending_a_budget(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    prompt_file(tmp_path)
    dataset_with(tmp_path, golden("gold_0001", split="holdout"))

    code = main(run_argv(tmp_path, "--split", "holdout", "--dry-run", "--no-judge"))

    out = capsys.readouterr().out
    assert code == 0
    assert "does not refill" in out


def test_an_empty_split_is_an_error_not_a_passing_run(tmp_path: Path) -> None:
    prompt_file(tmp_path)
    dataset_with(tmp_path, golden("gold_0001", split="holdout"))

    assert main(run_argv(tmp_path, "--dry-run")) == 1


def test_an_unknown_prompt_id_fails_before_anything_is_selected(tmp_path: Path) -> None:
    prompt_file(tmp_path)
    dataset_with(tmp_path, golden("gold_0001"))

    argv = run_argv(tmp_path, "--dry-run")
    argv[argv.index("t_cli")] = "does_not_exist"

    assert main(argv) == 1


def test_a_floating_model_alias_in_the_prompt_is_refused(tmp_path: Path) -> None:
    prompt_file(tmp_path, snapshot="gpt-4o-mini")
    dataset_with(tmp_path, golden("gold_0001"))

    assert main(run_argv(tmp_path, "--dry-run")) == 1


def test_a_full_run_reports_both_tiers_separately_and_records_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    prompt_file(tmp_path)
    dataset_with(
        tmp_path,
        golden("gold_0001", reference_summary="Export returns a 500."),
        golden("gold_0002", body="A different problem entirely.", expected="billing"),
    )
    provider = StubProvider(feature=[classification()], judge=[verdict(score=4)])
    monkeypatch.setattr("regressor.runner.get_client", lambda: provider.client)

    code = main(run_argv(tmp_path))

    out = capsys.readouterr().out
    assert code == 0
    assert "tier 1 - deterministic" in out
    assert "tier 2 - judged" in out
    assert "recorded, not gated" in out
    assert "Run complete." in out
    assert provider.feature_calls == 2
    assert provider.judge_calls == 1

    with open_store(tmp_path / "runs.db") as store:
        runs = store.list_runs()
        assert len(runs) == 1
        assert runs[0].status == "complete"
        assert store.aggregate_grader(runs[0].run_id, "category_match").n == 2
        assert store.aggregate_grader(runs[0].run_id, "summary_quality").n == 1


def test_a_budget_abort_exits_nonzero_and_says_the_run_is_partial(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    prompt_file(tmp_path)
    dataset_with(
        tmp_path,
        *[
            golden(f"gold_{index:04d}", body=f"Problem {index} with the export button.")
            for index in range(1, 6)
        ],
    )
    provider = StubProvider(feature=[classification()])
    monkeypatch.setattr("regressor.runner.get_client", lambda: provider.client)

    code = main(run_argv(tmp_path, "--no-judge", "--concurrency", "1", "--budget-usd", "0.00005"))

    out = capsys.readouterr().out
    assert code == 1
    assert "Run aborted" in out
    assert "not comparable to a full baseline" in out

    with open_store(tmp_path / "runs.db") as store:
        assert store.list_runs()[0].status == "aborted"


def test_a_budget_on_an_unpriced_model_is_refused_before_calling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompt_file(tmp_path, snapshot=UNPRICED_MODEL)
    dataset_with(tmp_path, golden("gold_0001"))
    provider = StubProvider(feature=[classification()])
    monkeypatch.setattr("regressor.runner.get_client", lambda: provider.client)

    code = main(run_argv(tmp_path, "--no-judge", "--budget-usd", "1.0"))

    assert code == 1
    assert provider.feature_calls == 0


def test_select_examples_filters_by_split_and_limit(tmp_path: Path) -> None:
    data_dir = dataset_with(
        tmp_path,
        golden("gold_0001"),
        golden("gold_0002"),
        golden("gold_0003", split="holdout"),
    )

    assert len(_select_examples(data_dir, "dev", None)) == 2
    assert len(_select_examples(data_dir, "holdout", None)) == 1
    assert len(_select_examples(data_dir, "all", None)) == 3
    assert len(_select_examples(data_dir, "all", 2)) == 2
