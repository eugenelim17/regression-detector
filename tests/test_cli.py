"""Tests for the command line entry points.

These drive `main()` directly with an explicit --data-dir, so no test ever
touches the real `data/golden/` files.
"""

import asyncio
import json
import sqlite3
from pathlib import Path

import pytest

from regressor.alerts import (
    ACTION_DELIVERY_FAILED,
    ACTION_FIRED,
    ENV_WEBHOOK,
    AlertError,
)
from regressor.baseline import load_pointer
from regressor.calibration import load_human_labels
from regressor.classify import get_client
from regressor.cli import (
    EXIT_INFRASTRUCTURE,
    EXIT_INTERRUPTED,
    EXIT_REGRESSION,
    EXIT_USAGE,
    _select_examples,
    build_parser,
    main,
)
from regressor.dataset import (
    DATASET_FILENAME,
    SECONDARY_FILENAME,
    GoldenExample,
    load_examples,
)
from regressor.judge import JudgeConfig
from regressor.report import HTML_REPORT_RELPATH
from regressor.runner import RunnerConfig, run_eval
from regressor.store import KIND_CALIBRATION, ResultRow, RunRecord, open_store, utc_now_iso
from tests.factories import MODEL, UNPRICED_MODEL, golden, prompt_config
from tests.stubs import StubProvider, classification, server_error, verdict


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


def prompt_file(
    tmp_path: Path,
    prompt_id: str = "t_cli",
    snapshot: str = MODEL,
    system: str = "Classify the email and summarise it.",
) -> Path:
    directory = tmp_path / "prompts"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{prompt_id}.yaml").write_text(
        f"prompt_id: {prompt_id}\n"
        f"model_snapshot: {snapshot}\n"
        "temperature: 0.0\n"
        f'system_prompt: "{system}"\n',
        encoding="utf-8",
    )
    return directory


def from_baseline_argv(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--data-dir",
        str(tmp_path / "data"),
        "run",
        "--from-baseline",
        "--prompts-dir",
        str(tmp_path / "prompts"),
        "--db",
        str(tmp_path / "runs.db"),
        "--baseline",
        str(tmp_path / "baseline.json"),
        *extra,
    ]


def promote_argv(tmp_path: Path, run_id: str) -> list[str]:
    return [
        "--data-dir",
        str(tmp_path / "data"),
        "promote",
        run_id,
        "--db",
        str(tmp_path / "runs.db"),
        "--baseline",
        str(tmp_path / "baseline.json"),
        "--by",
        "tester",
        "--yes",
    ]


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


@pytest.mark.parametrize("key", [None, "", "   "], ids=["unset", "blank", "whitespace"])
def test_a_run_without_a_provider_key_stops_cleanly_and_records_nothing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    key: str | None,
) -> None:
    # Blank is the case that matters most: `cp .env.example .env` writes
    # `OPENAI_API_KEY=`, and the SDK accepts an empty string, so a forgotten
    # key used to surface as a raw traceback (unset) or as every case failing
    # with a 401 (blank) - neither of which says "set your key".
    get_client.cache_clear()
    if key is None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    else:
        monkeypatch.setenv("OPENAI_API_KEY", key)
    prompt_file(tmp_path)
    dataset_with(tmp_path, golden("gold_0001"))

    code = main(run_argv(tmp_path))

    out = capsys.readouterr().out
    assert code == EXIT_INFRASTRUCTURE
    assert "OPENAI_API_KEY is not set" in out
    assert "Traceback" not in out
    with open_store(tmp_path / "runs.db") as store:
        assert store.list_runs() == ()


def test_a_dry_run_needs_no_provider_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    get_client.cache_clear()
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    prompt_file(tmp_path)
    dataset_with(tmp_path, golden("gold_0001"))

    assert main(run_argv(tmp_path, "--dry-run")) == 0
    assert "nothing was called" in capsys.readouterr().out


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


def test_a_budget_abort_exits_as_infrastructure_not_as_a_regression(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A partial run is a measurement that did not happen.

    It graded a subset, so its aggregates describe a different evaluation -
    which is not the same thing as quality having dropped. Sharing an exit code
    with a real regression would tell CI to blame the last commit for running
    out of money.
    """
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
    assert code == EXIT_INFRASTRUCTURE
    assert code != EXIT_REGRESSION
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


# --- calibrate and label ----------------------------------------------------
#
# The sharpest test in this group is the blind-labelling one: the label flow
# must never print the judge's score or reason, because a labeller who has seen
# them is no longer an independent rater and the kappa would measure how
# persuasive the judge's output is.


async def judged_run_in(db: Path, data_dir: Path, *, score: int = 4) -> str:
    """Record one judged run in `db`, with no provider calls."""
    examples = load_examples(data_dir / DATASET_FILENAME)
    provider = StubProvider(
        feature=[classification(category="billing", summary="Charged twice for INV-4417.")],
        judge=[verdict(score=score, reason="OMITTED-JUDGE-REASONING-MARKER")],
    )
    with open_store(db) as store:
        summary = await run_eval(
            examples,
            prompt_config(),
            store=store,
            settings=RunnerConfig(judge=JudgeConfig()),
            client=provider.client,
        )
    return summary.run_id


def judged_fixture(tmp_path: Path, *, score: int = 4) -> tuple[Path, Path, str]:
    prompt_file(tmp_path)
    data_dir = dataset_with(
        tmp_path,
        golden(
            "gold_0001",
            expected="billing",
            reference_summary="Customer reports a duplicate charge on INV-4417.",
        ),
    )
    db = tmp_path / "runs.db"
    run_id = asyncio.run(judged_run_in(db, data_dir, score=score))
    return data_dir, db, run_id


def calibrate_argv(tmp_path: Path, subcommand: str, *extra: str) -> list[str]:
    return [
        "--data-dir",
        str(tmp_path / "data"),
        "calibrate",
        subcommand,
        "--report",
        str(tmp_path / "calibration.json"),
        *extra,
    ]


def test_calibrate_annotators_reports_unmeasured_without_failing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An empty secondary file is a known limitation, not a broken state."""
    dataset_with(tmp_path, golden("gold_0001"))
    (tmp_path / "data" / SECONDARY_FILENAME).write_text("", encoding="utf-8")

    code = main(calibrate_argv(tmp_path, "annotators"))

    out = capsys.readouterr().out
    assert code == 0
    assert "Unmeasured" in out
    assert "one annotator" in out
    report = json.loads((tmp_path / "calibration.json").read_text(encoding="utf-8"))
    assert report["sections"]["annotators"]["status"] == "unmeasured"


def test_calibrate_annotators_measures_the_overlap(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset_with(
        tmp_path, golden("gold_0001", expected="billing"), golden("gold_0002", expected="technical")
    )
    (tmp_path / "data" / SECONDARY_FILENAME).write_text(
        golden("gold_0001", expected="billing").to_json_line()
        + "\n"
        + golden("gold_0002", expected="account").to_json_line()
        + "\n",
        encoding="utf-8",
    )

    code = main(calibrate_argv(tmp_path, "annotators"))

    out = capsys.readouterr().out
    assert code == 0
    assert "kappa" in out
    assert "ceiling on tier 1" in out
    report = json.loads((tmp_path / "calibration.json").read_text(encoding="utf-8"))
    assert report["sections"]["annotators"]["overlap"] == 2


def test_calibrate_judge_is_unmeasured_until_labels_exist(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, db, run_id = judged_fixture(tmp_path)

    code = main(
        calibrate_argv(
            tmp_path,
            "judge",
            "--db",
            str(db),
            "--calibration-dir",
            str(tmp_path / "calibration"),
        )
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "no human labels" in out
    assert "regressor label" in out
    assert run_id in out


def test_calibrate_mde_reports_both_tiers_separately(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, db, _ = judged_fixture(tmp_path)

    code = main(calibrate_argv(tmp_path, "mde", "--db", str(db)))

    out = capsys.readouterr().out
    assert code == 0
    assert "tier 1 - category" in out
    assert "tier 2 - summary" in out
    assert "McNemar" in out
    assert "bootstrap" in out
    report = json.loads((tmp_path / "calibration.json").read_text(encoding="utf-8"))
    section = report["sections"]["mde"]
    assert "tier1_category" in section
    assert "tier2_summary" in section


def test_calibrate_mde_says_when_the_noise_floor_is_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, db, _ = judged_fixture(tmp_path)

    main(calibrate_argv(tmp_path, "mde", "--db", str(db)))

    out = capsys.readouterr().out
    # Asserted on the recorded payload rather than the rendered prose, which
    # rich re-wraps to the terminal width.
    assert "calibrate noise-floor" in out
    report = json.loads((tmp_path / "calibration.json").read_text(encoding="utf-8"))
    assert report["sections"]["mde"]["tier2_summary"]["judge_run_sd"] is None


def test_calibrate_mde_refuses_an_unknown_run(tmp_path: Path) -> None:
    _, db, _ = judged_fixture(tmp_path)
    assert main(calibrate_argv(tmp_path, "mde", "--db", str(db), "--run", "run_nope")) == 1


def test_calibrate_noise_floor_dry_run_spends_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    prompt_file(tmp_path)
    dataset_with(tmp_path, golden("gold_0001"))

    code = main(
        calibrate_argv(
            tmp_path,
            "noise-floor",
            "--prompt",
            "t_cli",
            "--prompts-dir",
            str(tmp_path / "prompts"),
            "--db",
            str(tmp_path / "runs.db"),
            "--runs",
            "3",
            "--no-judge",
            "--dry-run",
        )
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "cache bypassed" in out
    assert "noise floor of exactly zero" in out
    assert not (tmp_path / "runs.db").exists()


def test_calibrate_noise_floor_measures_the_spread(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    prompt_file(tmp_path)
    dataset_with(
        tmp_path,
        golden("gold_0001", expected="billing"),
        golden("gold_0002", body="A different problem.", expected="billing"),
    )
    # One case flips category between repeats, so the floor is not zero.
    provider = StubProvider(
        feature=[
            classification(category="billing"),
            classification(category="billing"),
            classification(category="billing"),
            classification(category="general"),
        ]
    )
    monkeypatch.setattr("regressor.runner.get_client", lambda: provider.client)

    code = main(
        calibrate_argv(
            tmp_path,
            "noise-floor",
            "--prompt",
            "t_cli",
            "--prompts-dir",
            str(tmp_path / "prompts"),
            "--db",
            str(tmp_path / "runs.db"),
            "--runs",
            "2",
            "--no-judge",
        )
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "spread of an unchanged config" in out
    assert provider.feature_calls == 4
    report = json.loads((tmp_path / "calibration.json").read_text(encoding="utf-8"))
    section = report["sections"]["noise_floor"]
    assert section["cache_bypassed"] is True
    assert section["repeats"] == 2
    assert section["graders"]["category_match"]["span"] > 0


def test_calibrate_noise_floor_needs_two_repeats(tmp_path: Path) -> None:
    prompt_file(tmp_path)
    dataset_with(tmp_path, golden("gold_0001"))

    assert (
        main(
            calibrate_argv(
                tmp_path,
                "noise-floor",
                "--prompt",
                "t_cli",
                "--prompts-dir",
                str(tmp_path / "prompts"),
                "--db",
                str(tmp_path / "runs.db"),
                "--runs",
                "1",
                "--no-judge",
            )
        )
        == 1
    )


def scripted_answers(monkeypatch: pytest.MonkeyPatch, answers: list[str]) -> None:
    """Drive the interactive prompts in order."""
    queue = list(answers)

    def ask(*_args: object, **_kwargs: object) -> str:
        if not queue:
            raise AssertionError("the label flow asked more questions than expected")
        return queue.pop(0)

    monkeypatch.setattr("regressor.cli.Prompt.ask", staticmethod(ask))


def test_label_never_shows_the_judges_score_or_reasoning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Seeing either would anchor the label and inflate the agreement figure."""
    _, db, _ = judged_fixture(tmp_path, score=5)
    scripted_answers(monkeypatch, ["tester", "3", ""])

    code = main(
        [
            "--data-dir",
            str(tmp_path / "data"),
            "label",
            "--db",
            str(db),
            "--calibration-dir",
            str(tmp_path / "calibration"),
        ]
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "OMITTED-JUDGE-REASONING-MARKER" not in out
    assert "hidden on purpose" in out
    # The email, the reference and the candidate are shown - the same three
    # things the judge saw.
    assert "summary to score" in out
    assert "reference summary" in out

    labels = load_human_labels(tmp_path / "calibration" / "human_labels.jsonl")
    assert len(labels) == 1
    assert labels[0].score == 3
    assert labels[0].labeller_id == "tester"


def test_label_then_calibrate_judge_measures_the_disagreement(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, db, _ = judged_fixture(tmp_path, score=5)
    scripted_answers(monkeypatch, ["tester", "3", ""])
    main(
        [
            "--data-dir",
            str(tmp_path / "data"),
            "label",
            "--db",
            str(db),
            "--calibration-dir",
            str(tmp_path / "calibration"),
        ]
    )
    capsys.readouterr()

    code = main(
        calibrate_argv(
            tmp_path,
            "judge",
            "--db",
            str(db),
            "--calibration-dir",
            str(tmp_path / "calibration"),
        )
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "2.00 points above" in out
    report = json.loads((tmp_path / "calibration.json").read_text(encoding="utf-8"))
    section = report["sections"]["judge"]
    assert section["status"] == "measured"
    assert section["matched"] == 1
    assert section["mean_judge_minus_human"] == 2.0


def test_label_stops_on_request(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, db, _ = judged_fixture(tmp_path)
    scripted_answers(monkeypatch, ["tester", "q"])

    code = main(
        [
            "--data-dir",
            str(tmp_path / "data"),
            "label",
            "--db",
            str(db),
            "--calibration-dir",
            str(tmp_path / "calibration"),
        ]
    )

    assert code == 0
    assert "No labels were written" in capsys.readouterr().out
    assert not (tmp_path / "calibration" / "human_labels.jsonl").exists()


def test_calibrate_mde_prefers_a_judged_baseline_over_a_newer_tier_one_run(
    tmp_path: Path,
) -> None:
    """A --no-judge noise-floor repeat is often the newest run on disk.

    Defaulting to it would report that tier 2 has no sensitivity while a judged
    baseline sat one row behind it.
    """
    data_dir, db, judged_id = judged_fixture(tmp_path)
    provider = StubProvider(feature=[classification(category="billing")])
    with open_store(db) as store:
        later = asyncio.run(
            run_eval(
                load_examples(data_dir / DATASET_FILENAME),
                prompt_config(),
                store=store,
                settings=RunnerConfig(judge=None, use_cache=False),
                client=provider.client,
            )
        )
    assert later.run_id != judged_id

    code = main(calibrate_argv(tmp_path, "mde", "--db", str(db)))

    assert code == 0
    report = json.loads((tmp_path / "calibration.json").read_text(encoding="utf-8"))
    section = report["sections"]["mde"]
    assert section["source_run_id"] == judged_id
    assert section["tier2_summary"]["n"] > 0


async def calibration_repeat_in(db: Path, data_dir: Path, *, summary: str, score: int) -> str:
    """Record one judged `kind=calibration` repeat, newer than anything else."""
    provider = StubProvider(
        feature=[classification(category="billing", summary=summary)],
        judge=[verdict(score=score, reason="repeat")],
    )
    with open_store(db) as store:
        result = await run_eval(
            load_examples(data_dir / DATASET_FILENAME),
            prompt_config(),
            store=store,
            settings=RunnerConfig(judge=JudgeConfig(), use_cache=False, kind=KIND_CALIBRATION),
            client=provider.client,
        )
    # Force it to be unambiguously the newest row. `list_runs` orders by
    # started_at and only falls back to the random run_id suffix to break a
    # tie, and two runs in one test land in the same second - so without this
    # the test would pass or fail on a coin flip rather than on the behaviour.
    with sqlite3.connect(db) as connection:
        connection.execute(
            "UPDATE runs SET started_at = ? WHERE run_id = ?",
            ("2099-01-01T00:00:00+00:00", result.run_id),
        )
    return result.run_id


def test_calibrate_mde_ignores_a_newer_calibration_repeat(tmp_path: Path) -> None:
    """A noise-floor repeat must never become the MDE's baseline.

    Which repeat is newest is a draw from the very noise the floor measured, so
    sourcing the baseline from one makes the MDE move with nothing changed.
    """
    data_dir, db, judged_id = judged_fixture(tmp_path)
    repeat_id = asyncio.run(
        calibration_repeat_in(db, data_dir, summary="A repeat's answer.", score=2)
    )
    assert repeat_id != judged_id

    code = main(calibrate_argv(tmp_path, "mde", "--db", str(db)))

    assert code == 0
    report = json.loads((tmp_path / "calibration.json").read_text(encoding="utf-8"))
    assert report["sections"]["mde"]["source_run_id"] == judged_id


def test_calibrate_judge_keeps_its_labels_when_a_calibration_repeat_lands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Human labels must survive a later noise-floor run.

    Labels are fingerprinted against the exact summary they were written for.
    If `calibrate judge` resolved to a calibration repeat, every label written
    against the eval baseline would be dropped as stale and the coefficient
    recomputed on whatever happened to survive - silently discarding hours of
    irreplaceable human work. On this repository that was 16 of 41 labels.
    """
    data_dir, db, judged_id = judged_fixture(tmp_path, score=5)
    scripted_answers(monkeypatch, ["tester", "3", ""])
    main(
        [
            "--data-dir",
            str(tmp_path / "data"),
            "label",
            "--db",
            str(db),
            "--calibration-dir",
            str(tmp_path / "calibration"),
        ]
    )
    capsys.readouterr()

    # A judged noise-floor repeat, newer and with different summary text.
    asyncio.run(calibration_repeat_in(db, data_dir, summary="Different wording entirely.", score=1))

    code = main(
        calibrate_argv(
            tmp_path,
            "judge",
            "--db",
            str(db),
            "--calibration-dir",
            str(tmp_path / "calibration"),
        )
    )

    assert code == 0
    report = json.loads((tmp_path / "calibration.json").read_text(encoding="utf-8"))
    section = report["sections"]["judge"]
    assert section["run_id"] == judged_id
    assert section["matched"] == 1
    assert section["stale_labels"] == []


# --- baseline pointer -------------------------------------------------------


def scripted_confirm(monkeypatch: pytest.MonkeyPatch, answer: bool) -> None:
    def confirm(*_args: object, **_kwargs: object) -> bool:
        return answer

    monkeypatch.setattr("regressor.cli.Confirm.ask", staticmethod(confirm))


def baseline_argv(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--data-dir",
        str(tmp_path / "data"),
        *extra,
        "--baseline",
        str(tmp_path / "baseline.json"),
    ]


def test_baseline_with_nothing_pinned_exits_zero_and_says_what_to_do(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unpinned baseline is a legitimate starting state, not a failure."""
    _, db, _ = judged_fixture(tmp_path)
    code = main(baseline_argv(tmp_path, "baseline", "--db", str(db)))
    out = capsys.readouterr().out
    assert code == 0
    assert "No baseline is pinned" in out
    assert "regressor promote" in out


def test_promote_pins_the_run_and_writes_the_pointer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, db, run_id = judged_fixture(tmp_path)
    code = main(
        baseline_argv(tmp_path, "promote", run_id, "--db", str(db), "--by", "eugene", "--yes")
    )
    capsys.readouterr()
    assert code == 0
    pointer = load_pointer(tmp_path / "baseline.json")
    assert pointer is not None
    assert pointer.run_id == run_id
    assert pointer.promoted_by == "eugene"


def test_promote_writes_nothing_when_the_confirmation_is_declined(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Declining must leave the old pointer exactly as it was.

    This is the prompt that makes "deliberate" mean anything, so answering no
    has to be a real abort rather than a cosmetic pause.
    """
    _, db, run_id = judged_fixture(tmp_path)
    scripted_answers(monkeypatch, ["", ""])
    scripted_confirm(monkeypatch, False)

    code = main(baseline_argv(tmp_path, "promote", run_id, "--db", str(db), "--by", "eugene"))

    out = capsys.readouterr().out
    assert code == 1
    assert "Nothing was written" in out
    assert load_pointer(tmp_path / "baseline.json") is None


def test_promoting_the_already_pinned_run_changes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, db, run_id = judged_fixture(tmp_path)
    argv = baseline_argv(tmp_path, "promote", run_id, "--db", str(db), "--by", "eugene", "--yes")
    assert main(argv) == 0
    before = (tmp_path / "baseline.json").read_text(encoding="utf-8")
    capsys.readouterr()

    assert main(argv) == 0

    out = capsys.readouterr().out
    assert "already the pinned baseline" in out
    assert (tmp_path / "baseline.json").read_text(encoding="utf-8") == before


def test_promote_refuses_a_calibration_repeat_from_the_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir, db, _ = judged_fixture(tmp_path)
    repeat = asyncio.run(calibration_repeat_in(db, data_dir, summary="A repeat's answer.", score=3))
    code = main(
        baseline_argv(tmp_path, "promote", repeat, "--db", str(db), "--by", "eugene", "--yes")
    )
    out = capsys.readouterr().out
    assert code == 1
    assert "not an eval run" in out
    assert load_pointer(tmp_path / "baseline.json") is None


def test_running_an_eval_does_not_create_a_baseline_pointer(tmp_path: Path) -> None:
    """Nothing but `promote` may pin production."""
    judged_fixture(tmp_path)
    assert not (tmp_path / "baseline.json").exists()


# --- decision policy --------------------------------------------------------


def policy_argv(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--data-dir",
        str(tmp_path / "data"),
        "policy",
        *extra,
        "--report",
        str(tmp_path / "calibration.json"),
        "--policy",
        str(tmp_path / "policy.json"),
    ]


def write_floor(tmp_path: Path) -> None:
    (tmp_path / "calibration.json").write_text(
        json.dumps(
            {
                "sections": {
                    "noise_floor": {
                        "status": "measured",
                        "graders": {
                            "category_match": {"sd": 0.00728, "span": 0.02083},
                            "summary_quality": {"sd": 0.03779, "span": 0.12195},
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )


def test_policy_shows_where_each_threshold_came_from(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A threshold printed without its derivation is indistinguishable from a guess."""
    write_floor(tmp_path)
    code = main(policy_argv(tmp_path))
    out = capsys.readouterr().out
    assert code == 0
    assert "measured noise floor" in out
    assert "sqrt(2)" in out


def test_policy_without_a_measured_floor_says_it_cannot_block(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "calibration.json").write_text("{}", encoding="utf-8")
    code = main(policy_argv(tmp_path))
    out = capsys.readouterr().out
    assert code == 0
    assert "calibrate noise-floor" in out


def test_policy_write_materialises_a_reviewable_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Committing the derived numbers is what makes them reviewable."""
    write_floor(tmp_path)
    code = main(policy_argv(tmp_path, "--write"))
    capsys.readouterr()
    assert code == 0
    payload = json.loads((tmp_path / "policy.json").read_text(encoding="utf-8"))
    assert payload["tier1"]["block_drop"] == pytest.approx(0.02083)
    assert payload["tier1"]["measured_noise_floor"] == pytest.approx(0.02083)
    assert "measured noise floor" in payload["tier1"]["source"]
    # Reading it back must not change the thresholds it records.
    again = main(policy_argv(tmp_path))
    capsys.readouterr()
    assert again == 0


# --- the structured diff ----------------------------------------------------


def two_runs_in(db: Path) -> None:
    """A baseline and a candidate that broke one case, written directly."""

    def record(run_id: str, *, broke: bool, prompt_hash: str) -> None:
        with open_store(db) as store:
            store.start_run(
                RunRecord(
                    run_id=run_id,
                    started_at=utc_now_iso(),
                    finished_at=None,
                    status="running",
                    prompt_id="v1_baseline",
                    prompt_hash=prompt_hash,
                    model_snapshot=MODEL,
                    judge_snapshot="gpt-4o-2024-08-06",
                    dataset_hash="b" * 64,
                    git_sha="deadbeef",
                    samples=1,
                    rubric_hash="r" * 64,
                )
            )
            body = json.dumps(
                {
                    "category": "general" if broke else "billing",
                    "summary": "A vague question." if broke else "Wants a refund.",
                }
            )
            store.record_results(
                [
                    ResultRow(
                        run_id=run_id,
                        example_id="gold_0001",
                        sample_index=0,
                        grader_name=grader,
                        score=score,
                        passed=not broke,
                        reason=None,
                        raw_output=body,
                        prompt_tokens=100,
                        completion_tokens=20,
                        latency_ms=500.0,
                        cached=False,
                        created_at=utc_now_iso(),
                    )
                    for grader, score in (
                        ("category_match", 0.0 if broke else 1.0),
                        ("summary_quality", 2.0 if broke else 5.0),
                    )
                ]
            )
            store.finish_run(run_id, "complete")

    record("base", broke=False, prompt_hash="a" * 64)
    record("cand", broke=True, prompt_hash="c" * 64)


def compare_argv(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--data-dir",
        str(tmp_path / "data"),
        "compare",
        "cand",
        "--baseline-run",
        "base",
        "--db",
        str(tmp_path / "runs.db"),
        "--report",
        str(tmp_path / "calibration.json"),
        "--policy",
        str(tmp_path / "policy.json"),
        *extra,
    ]


def test_compare_renders_the_four_sections_in_reading_order(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The verdict comes first.

    Statistics before it would bury the one line that decides whether to keep
    reading.
    """
    dataset_with(tmp_path, golden("gold_0001", expected="billing"))
    write_floor(tmp_path)
    two_runs_in(tmp_path / "runs.db")

    code = main(compare_argv(tmp_path))
    out = capsys.readouterr().out

    assert code == 0  # one case of one is inside the measured floor
    verdict = out.index("1. verdict")
    tiers = out.index("2. per-tier statistics")
    slices = out.index("3. per-slice")
    cases = out.index("4. changed cases")
    assert verdict < tiers < slices < cases


def test_compare_shows_the_flipped_case_before_and_after(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The ids alone are not actionable; the outputs are."""
    dataset_with(tmp_path, golden("gold_0001", expected="billing"))
    write_floor(tmp_path)
    two_runs_in(tmp_path / "runs.db")

    main(compare_argv(tmp_path))
    out = capsys.readouterr().out

    assert "BROKE" in out
    assert "gold_0001" in out
    assert "Wants a refund." in out
    assert "A vague question." in out
    assert "expected category: billing" in out


def test_compare_json_is_one_document_with_every_section(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset_with(tmp_path, golden("gold_0001", expected="billing"))
    write_floor(tmp_path)
    two_runs_in(tmp_path / "runs.db")

    code = main(compare_argv(tmp_path, "--json"))
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["verdict"] in {"PASS", "WARN", "BLOCK"}
    assert payload["comparison"]["tier1"][0]["newly_broken_ids"] == ["gold_0001"]
    assert payload["comparison"]["flipped"][0]["before"]["category"] == "billing"
    assert payload["comparison"]["flipped"][0]["after"]["category"] == "general"
    assert payload["policy"]["tier1"]["block_drop"] is not None
    assert payload["slices"] is not None


def test_compare_no_flips_omits_the_case_section(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset_with(tmp_path, golden("gold_0001", expected="billing"))
    write_floor(tmp_path)
    two_runs_in(tmp_path / "runs.db")

    main(compare_argv(tmp_path, "--no-flips"))
    out = capsys.readouterr().out
    assert "4. changed cases" not in out
    assert "2. per-tier statistics" in out


# --- CI plumbing ------------------------------------------------------------


def test_a_provider_outage_exits_as_infrastructure_not_as_a_regression(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The distinction CI depends on.

    A call that never completes leaves the case unanswered, and an unanswered
    case fails every deterministic grader - so an outage arrives looking like a
    total quality collapse. Sharing an exit code with a real regression would
    send someone to read a diff that explains nothing, and would record a
    provider's bad afternoon as a quality event in this project's history.
    """
    prompt_file(tmp_path)
    dataset_with(tmp_path, golden("gold_0001"))
    provider = StubProvider(feature=[server_error(), server_error(), server_error()])
    monkeypatch.setattr("regressor.runner.get_client", lambda: provider.client)

    code = main(run_argv(tmp_path, "--no-judge"))

    out = capsys.readouterr().out
    assert code == EXIT_INFRASTRUCTURE
    assert code != EXIT_REGRESSION
    assert "never completed" in out
    assert "the provider, not the prompt" in out


def test_emit_run_id_writes_the_id_for_a_later_comparison(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Written to a file rather than scraped off stdout.

    A workflow parsing a rendered line would break the first time the wording
    changed, and silently - by comparing against nothing.
    """
    prompt_file(tmp_path)
    dataset_with(tmp_path, golden("gold_0001"))
    provider = StubProvider(feature=[classification()])
    monkeypatch.setattr("regressor.runner.get_client", lambda: provider.client)
    target = tmp_path / "ids" / "candidate.id"

    code = main(run_argv(tmp_path, "--no-judge", "--emit-run-id", str(target)))
    capsys.readouterr()

    assert code == 0
    recorded = target.read_text(encoding="utf-8").strip()
    with open_store(tmp_path / "runs.db") as store:
        assert store.fetch_run(recorded) is not None


def test_from_baseline_runs_the_pinned_configuration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """CI cannot use the pinned run id, so it re-runs the pinned config.

    The run log is per-machine and gitignored while the pointer is committed,
    so on a fresh checkout the pinned id names nothing. What survives is the
    configuration, and the pointer records enough identity to verify a re-run
    is really it.
    """
    prompt_file(tmp_path)
    dataset_with(tmp_path, golden("gold_0001"))
    provider = StubProvider(feature=[classification(), classification()])
    monkeypatch.setattr("regressor.runner.get_client", lambda: provider.client)

    assert main(run_argv(tmp_path, "--no-judge")) == 0
    with open_store(tmp_path / "runs.db") as store:
        pinned = store.list_runs()[0].run_id
    assert main(promote_argv(tmp_path, pinned)) == 0
    capsys.readouterr()

    code = main(from_baseline_argv(tmp_path, "--no-judge", "--no-cache"))
    capsys.readouterr()

    assert code == 0
    with open_store(tmp_path / "runs.db") as store:
        runs = store.list_runs()
        # Order is not asserted. `list_runs` sorts by started_at and breaks a
        # same-second tie on the random run-id suffix, so indexing into it
        # would make this test a coin flip rather than a check.
        assert {run.run_id for run in runs} > {pinned}
        assert len(runs) == 2
        # Same configuration, different run: that is what makes the re-run
        # usable as the baseline side of a comparison.
        assert {run.prompt_hash for run in runs} == {runs[0].prompt_hash}


def test_from_baseline_refuses_when_the_pinned_prompt_has_changed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Otherwise CI compares a candidate against a different prompt.

    Editing prompts/ without re-promoting leaves the pointer naming one
    configuration and the tree holding another, and the result would be
    reported as a regression measured against the baseline - which it is not.
    A regression measured against the wrong thing is worse than no measurement.
    """
    prompt_file(tmp_path)
    dataset_with(tmp_path, golden("gold_0001"))
    provider = StubProvider(feature=[classification()])
    monkeypatch.setattr("regressor.runner.get_client", lambda: provider.client)

    assert main(run_argv(tmp_path, "--no-judge")) == 0
    with open_store(tmp_path / "runs.db") as store:
        pinned = store.list_runs()[0].run_id
    assert main(promote_argv(tmp_path, pinned)) == 0
    capsys.readouterr()

    prompt_file(tmp_path, system="Classify the email, but differently now.")
    code = main(from_baseline_argv(tmp_path, "--no-judge"))

    out = capsys.readouterr().out
    assert code == 1
    assert "has changed since it was promoted" in out


def test_from_baseline_needs_something_pinned(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    prompt_file(tmp_path)
    dataset_with(tmp_path, golden("gold_0001"))
    code = main(from_baseline_argv(tmp_path, "--no-judge"))
    assert code == 1
    assert "needs a pinned baseline" in capsys.readouterr().out


def test_compare_writes_markdown_and_html_when_asked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The two renderings CI leaves behind: a PR comment and an artifact."""
    dataset_with(tmp_path, golden("gold_0001", expected="billing"))
    write_floor(tmp_path)
    two_runs_in(tmp_path / "runs.db")

    code = main(
        compare_argv(
            tmp_path,
            "--markdown",
            str(tmp_path / "out" / "comment.md"),
            "--html",
            str(tmp_path / "out" / "report.html"),
        )
    )
    capsys.readouterr()
    assert code == 0

    comment = (tmp_path / "out" / "comment.md").read_text(encoding="utf-8")
    page = (tmp_path / "out" / "report.html").read_text(encoding="utf-8")
    assert comment.startswith("<!-- regressor-comparison -->")
    assert "category_match" in comment
    assert page.startswith("<!doctype html>")
    assert "https://" not in page


def test_add_count_authors_several_cases_in_one_sitting(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Thirty secondary annotations must not mean typing the command thirty times.

    That friction is what makes a second annotator stop at twelve, and an
    agreement figure over twelve cases is not worth the favour asked for it.
    """
    data_dir = dataset_with(
        tmp_path,
        golden("gold_0001", expected="billing"),
        golden("gold_0002", body="A different problem.", expected="technical"),
        golden("gold_0003", body="A third problem.", expected="account"),
    )
    (data_dir / SECONDARY_FILENAME).write_text("", encoding="utf-8")

    # Per case: which id, expected_category, acceptable, summary, difficulty,
    # slices, notes, annotator_id.
    per_case = ["gold_0001", "billing", "billing", "", "medium", "", "", "second"]
    answers = list(per_case)
    answers += ["gold_0002", "technical", "technical", "", "medium", "", "", "second"]
    scripted_answers(monkeypatch, answers)
    monkeypatch.setattr("regressor.cli.Confirm.ask", staticmethod(lambda *_a, **_k: True))

    code = main(["--data-dir", str(data_dir), "dataset", "add", "--secondary", "--count", "2"])

    out = capsys.readouterr().out
    assert code == 0
    assert "case 1 of 2" in out
    assert "case 2 of 2" in out
    assert "Wrote 2 of 2 requested" in out
    assert "calibrate annotators" in out
    assert len(load_examples(data_dir / SECONDARY_FILENAME)) == 2


def test_add_count_keeps_what_was_entered_when_stopped_early(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A declined preview ends the sitting; the confirmed case stays written."""
    data_dir = dataset_with(
        tmp_path,
        golden("gold_0001", expected="billing"),
        golden("gold_0002", body="A different problem.", expected="technical"),
    )
    (data_dir / SECONDARY_FILENAME).write_text("", encoding="utf-8")

    answers = ["gold_0001", "billing", "billing", "", "medium", "", "", "second"]
    answers += ["gold_0002", "technical", "technical", "", "medium", "", "", "second"]
    scripted_answers(monkeypatch, answers)
    confirmations = iter([True, False])
    monkeypatch.setattr(
        "regressor.cli.Confirm.ask", staticmethod(lambda *_a, **_k: next(confirmations))
    )

    code = main(["--data-dir", str(data_dir), "dataset", "add", "--secondary", "--count", "2"])

    assert code == 0
    assert "Wrote 1 of 2 requested" in capsys.readouterr().out
    assert len(load_examples(data_dir / SECONDARY_FILENAME)) == 1


def test_add_count_says_what_an_interrupted_sitting_wrote(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl-C must not answer an hour of labelling with "Nothing was written".

    Each case is appended as it is confirmed, so that claim is false of every
    case already on disk - and false in the one direction that makes somebody
    re-enter work they had already finished. A sitting that is stopped has to say
    how much of it survived, and where it went.
    """
    data_dir = dataset_with(
        tmp_path,
        golden("gold_0001", expected="billing"),
        golden("gold_0002", body="A different problem.", expected="technical"),
    )
    (data_dir / SECONDARY_FILENAME).write_text("", encoding="utf-8")

    # One complete case, then Ctrl-C at the next prompt the sitting reaches.
    queue = ["gold_0001", "billing", "billing", "", "medium", "", "", "second"]

    def ask(*_args: object, **_kwargs: object) -> str:
        if not queue:
            raise KeyboardInterrupt
        return queue.pop(0)

    monkeypatch.setattr("regressor.cli.Prompt.ask", staticmethod(ask))
    monkeypatch.setattr("regressor.cli.Confirm.ask", staticmethod(lambda *_a, **_k: True))

    code = main(["--data-dir", str(data_dir), "dataset", "add", "--secondary", "--count", "5"])

    out = capsys.readouterr().out
    assert code == EXIT_INTERRUPTED
    assert "Nothing was written" not in out
    assert "Wrote 1 of 5 requested" in out
    # Rich wraps long paths mid-token, so compare without whitespace.
    assert SECONDARY_FILENAME in "".join(out.split())
    assert len(load_examples(data_dir / SECONDARY_FILENAME)) == 1


def test_add_count_survives_ctrl_d_without_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl-D is the other way out of a prompt, and it raises EOFError, not Ctrl-C's.

    Uncaught it ended the sitting with a rich traceback, which reads as the tool
    having lost the work rather than having kept every confirmed case.
    """
    data_dir = dataset_with(
        tmp_path,
        golden("gold_0001", expected="billing"),
        golden("gold_0002", body="A different problem.", expected="technical"),
    )
    (data_dir / SECONDARY_FILENAME).write_text("", encoding="utf-8")

    queue = ["gold_0001", "billing", "billing", "", "medium", "", "", "second"]

    def ask(*_args: object, **_kwargs: object) -> str:
        if not queue:
            raise EOFError
        return queue.pop(0)

    monkeypatch.setattr("regressor.cli.Prompt.ask", staticmethod(ask))
    monkeypatch.setattr("regressor.cli.Confirm.ask", staticmethod(lambda *_a, **_k: True))

    code = main(["--data-dir", str(data_dir), "dataset", "add", "--secondary", "--count", "3"])

    out = capsys.readouterr().out
    assert code == EXIT_INTERRUPTED
    assert "Traceback" not in out
    assert "Wrote 1 of 3 requested" in out
    assert len(load_examples(data_dir / SECONDARY_FILENAME)) == 1


def test_calibrate_names_the_report_file_it_actually_wrote(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The summary table used to be titled with the default path unconditionally.

    So `--report somewhere/else` printed the name of a file it had not touched,
    and the file it named is the committed record every threshold in this project
    derives from - the one thing a reader must not be told was just rewritten.
    """
    data_dir = dataset_with(tmp_path, golden("gold_0001", expected="billing"))
    (data_dir / SECONDARY_FILENAME).write_text("", encoding="utf-8")
    elsewhere = tmp_path / "scratch" / "calibration.json"

    code = main(
        ["--data-dir", str(data_dir), "calibrate", "annotators", "--report", str(elsewhere)]
    )

    out = "".join(capsys.readouterr().out.split())
    assert code == 0
    assert str(elsewhere) in out
    assert "reports/calibration.json" not in out
    assert elsewhere.exists()
    assert not (tmp_path / "reports").exists()


def _label_as(
    tmp_path: Path,
    db: Path,
    monkeypatch: pytest.MonkeyPatch,
    who: str,
    score: str,
    note: str = "",
) -> None:
    scripted_answers(monkeypatch, [who, score, note])
    main(
        [
            "--data-dir",
            str(tmp_path / "data"),
            "label",
            "--db",
            str(db),
            "--calibration-dir",
            str(tmp_path / "calibration"),
        ]
    )


def test_label_offers_the_same_summaries_to_a_second_labeller(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pending is per person, and the first labeller's score is never shown.

    Being told "already labelled" is what blocked the human-human baseline; being
    shown the other score is what would make it meaningless.
    """
    _, db, _ = judged_fixture(tmp_path, score=5)
    _label_as(tmp_path, db, monkeypatch, "eugene", "4")
    capsys.readouterr()

    _label_as(tmp_path, db, monkeypatch, "sam", "3")

    out = capsys.readouterr().out
    assert "0 already labelled by sam, 1 to go" in out
    assert "1 label(s) from eugene are in the file and are not shown" in " ".join(out.split())
    assert "Wrote 1 label" in out
    labels = load_human_labels(tmp_path / "calibration" / "human_labels.jsonl")
    assert sorted((item.labeller_id, item.score) for item in labels) == [
        ("eugene", 4),
        ("sam", 3),
    ]


def test_label_never_shows_another_labellers_score_or_note(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same anchoring rule that hides the judge applies to the other human.

    A second opinion formed after reading the first measures how persuasive the
    first was, which would inflate the very human-human coefficient the sitting
    exists to produce. Who has labelled is printed, because a labeller should know
    the file is not empty; what they said is not.
    """
    _, db, _ = judged_fixture(tmp_path, score=5)
    _label_as(tmp_path, db, monkeypatch, "eugene", "2", note="drops the invoice number")
    capsys.readouterr()

    _label_as(tmp_path, db, monkeypatch, "sam", "4")

    out = capsys.readouterr().out
    assert "drops the invoice number" not in out
    # The score itself must not appear as a reported value anywhere on the screen.
    assert "eugene" in out, "who has labelled is deliberately shown"
    assert "eugene: 2" not in out
    assert "score 2" not in out


def test_calibrate_judge_refuses_to_pool_two_labellers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pooling would enter a double-labelled summary twice, and look like a coefficient.

    Whose agreement with the judge is being reported is a question with a right
    answer, so it is asked for rather than guessed at.
    """
    _, db, _ = judged_fixture(tmp_path, score=5)
    _label_as(tmp_path, db, monkeypatch, "eugene", "4")
    _label_as(tmp_path, db, monkeypatch, "sam", "3")
    capsys.readouterr()

    argv = calibrate_argv(
        tmp_path, "judge", "--db", str(db), "--calibration-dir", str(tmp_path / "calibration")
    )
    code = main(argv)

    out = capsys.readouterr().out
    assert code == 1
    assert "2 labellers" in out
    assert "--labeller" in out

    assert main([*argv, "--labeller", "eugene"]) == 0
    report = json.loads((tmp_path / "calibration.json").read_text(encoding="utf-8"))
    section = report["sections"]["judge"]
    assert section["labeller_id"] == "eugene"
    assert section["matched"] == 1


def test_calibrate_summaries_measures_human_human_agreement(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scale the judge coefficient is read against, as its own section."""
    _, db, _ = judged_fixture(tmp_path, score=5)
    _label_as(tmp_path, db, monkeypatch, "eugene", "4")
    _label_as(tmp_path, db, monkeypatch, "sam", "4")
    capsys.readouterr()

    code = main(
        calibrate_argv(tmp_path, "summaries", "--calibration-dir", str(tmp_path / "calibration"))
    )

    out = capsys.readouterr().out
    assert code == 0
    report = json.loads((tmp_path / "calibration.json").read_text(encoding="utf-8"))
    section = report["sections"]["summary_annotators"]
    assert section["labellers"] == ["eugene", "sam"]
    assert section["overlap"] == 1
    assert "eugene vs sam" in out


def test_calibrate_summaries_is_unmeasured_until_a_second_person_labels(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recorded as unmeasured with the command that would fix it, never as a zero."""
    _, db, _ = judged_fixture(tmp_path, score=5)
    _label_as(tmp_path, db, monkeypatch, "eugene", "4")
    capsys.readouterr()

    code = main(
        calibrate_argv(tmp_path, "summaries", "--calibration-dir", str(tmp_path / "calibration"))
    )

    assert code == 0
    assert "only one person has scored summaries" in capsys.readouterr().out
    report = json.loads((tmp_path / "calibration.json").read_text(encoding="utf-8"))
    section = report["sections"]["summary_annotators"]
    assert section["status"] == "unmeasured"
    assert "agreement" not in section


def test_calibrate_judge_reports_an_interval_beside_the_coefficient(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bare kappa at these sample sizes cannot support the usual decision."""
    _, db, _ = judged_fixture(tmp_path, score=5)
    scripted_answers(monkeypatch, ["tester", "4", ""])
    main(
        [
            "--data-dir",
            str(tmp_path / "data"),
            "label",
            "--db",
            str(db),
            "--calibration-dir",
            str(tmp_path / "calibration"),
        ]
    )
    capsys.readouterr()

    code = main(
        calibrate_argv(
            tmp_path,
            "judge",
            "--db",
            str(db),
            "--calibration-dir",
            str(tmp_path / "calibration"),
        )
    )

    assert code == 0
    report = json.loads((tmp_path / "calibration.json").read_text(encoding="utf-8"))
    agreement = report["sections"]["judge"]["agreement"]
    assert "kappa_ci" in agreement
    assert agreement["kappa_ci"]["decision_point"] == 0.60
    # One item cannot settle anything, and the payload must say so rather than
    # presenting a point estimate as a verdict.
    assert agreement["kappa_ci"]["spans_decision_point"] is True


def test_calibrate_annotators_reports_an_interval_too(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    primary = [
        golden("gold_0001", expected="billing"),
        golden("gold_0002", body="Second problem.", expected="technical"),
        golden("gold_0003", body="Third problem.", expected="account"),
        golden("gold_0004", body="Fourth problem.", expected="general"),
    ]
    dataset_with(tmp_path, *primary)
    secondary = [
        golden("gold_0001", expected="billing"),
        golden("gold_0002", body="Second problem.", expected="technical"),
        golden("gold_0003", body="Third problem.", expected="general"),
        golden("gold_0004", body="Fourth problem.", expected="general"),
    ]
    (tmp_path / "data" / SECONDARY_FILENAME).write_text(
        "".join(f"{e.to_json_line()}\n" for e in secondary), encoding="utf-8"
    )

    code = main(calibrate_argv(tmp_path, "annotators"))

    out = capsys.readouterr().out
    assert code == 0
    assert "interval" in out
    report = json.loads((tmp_path / "calibration.json").read_text(encoding="utf-8"))
    assert report["sections"]["annotators"]["agreement"]["kappa_ci"] is not None


# --- alert ------------------------------------------------------------------


def alert_argv(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "alert",
        "--document",
        str(tmp_path / "out" / "diff.json"),
        "--alerts-log",
        str(tmp_path / "alerts.jsonl"),
        *extra,
    ]


def written_document(tmp_path: Path) -> Path:
    """Run a real comparison and keep the document it emitted.

    Deliberately not a hand-built fixture: the alerter's whole claim is that it
    reads the same document the other renderings do, and a fixture would let
    the two drift apart without a test noticing.
    """
    dataset_with(tmp_path, golden("gold_0001", expected="billing"))
    write_floor(tmp_path)
    two_runs_in(tmp_path / "runs.db")
    path = tmp_path / "out" / "diff.json"
    main(compare_argv(tmp_path, "--json-out", str(path)))
    return path


def test_compare_json_out_writes_a_parseable_document(tmp_path: Path) -> None:
    """A file rather than stdout, and that is not for convenience.

    `--json` prints through rich, which wraps to the terminal width and will
    put a newline inside a long string value - output that reads fine and is
    not valid JSON.
    """
    path = written_document(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["verdict"] in {"PASS", "WARN", "BLOCK"}
    assert payload["comparison"]["flipped"][0]["input_excerpt"]


def test_alert_dry_run_prints_the_message_and_records_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A rehearsal must not count as a run.

    A recorded dry run would be an earlier evaluation, and two of them would
    satisfy the two-consecutive-runs rule by themselves.
    """
    written_document(tmp_path)
    capsys.readouterr()

    code = main(alert_argv(tmp_path, "--dry-run"))
    out = capsys.readouterr().out

    assert code == 0
    payload = json.loads(out[out.index("{") : out.rindex("}") + 1])
    assert payload["decision"]["action"]
    assert payload["message"]["blocks"][0]["type"] == "header"
    assert not (tmp_path / "alerts.jsonl").exists()


def test_alert_records_every_evaluation_that_sent_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    written_document(tmp_path)
    capsys.readouterr()

    code = main(alert_argv(tmp_path))
    assert code == 0
    capsys.readouterr()

    lines = (tmp_path / "alerts.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["action"].startswith("held")

    history = main(alert_argv(tmp_path, "--history"))
    assert history == 0
    assert "held" in capsys.readouterr().out


def test_alert_refuses_to_fire_with_no_webhook_configured(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A usage error, not a silent success.

    Nothing was sent and something should have been, so exiting 0 would make a
    missing secret indistinguishable from a quiet day.
    """
    document = written_document(tmp_path)
    capsys.readouterr()
    # The real .env and the real variable are already out of reach: see the
    # autouse fixture in conftest.py, which is what stops a test on the
    # delivery path from posting to a live channel.
    monkeypatch.delenv(ENV_WEBHOOK, raising=False)
    # One case of one broke: BLOCK is the only verdict that fires first time.
    payload = json.loads(document.read_text(encoding="utf-8"))
    payload["verdict"] = "BLOCK"
    document.write_text(json.dumps(payload), encoding="utf-8")

    code = main(alert_argv(tmp_path))
    out = capsys.readouterr().out

    assert code == EXIT_USAGE
    assert ENV_WEBHOOK in out
    assert "--dry-run" in out


def test_a_failed_delivery_is_infrastructure_and_does_not_deduplicate_the_retry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The alert was warranted and did not arrive.

    Recorded as a failed delivery rather than as an alert, so the next run is
    free to say the same thing instead of being suppressed as a duplicate of a
    message nobody received.
    """
    document = written_document(tmp_path)
    capsys.readouterr()
    monkeypatch.setenv(ENV_WEBHOOK, "https://hooks.slack.test/T0/B0/secret")
    payload = json.loads(document.read_text(encoding="utf-8"))
    payload["verdict"] = "BLOCK"
    document.write_text(json.dumps(payload), encoding="utf-8")

    def refuse(*_args: object, **_kwargs: object) -> str:
        raise AlertError("the Slack webhook could not be reached (ConnectError)")

    monkeypatch.setattr("regressor.cli.send_alert", refuse)

    code = main(alert_argv(tmp_path))
    out = capsys.readouterr().out

    assert code == EXIT_INFRASTRUCTURE
    assert "could not be reached" in out
    assert "hooks.slack.test" not in out
    recorded = json.loads((tmp_path / "alerts.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert recorded["action"] == ACTION_DELIVERY_FAILED


def test_alert_posts_and_records_the_fire(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    document = written_document(tmp_path)
    capsys.readouterr()
    monkeypatch.setenv(ENV_WEBHOOK, "https://hooks.slack.test/T0/B0/secret")
    payload = json.loads(document.read_text(encoding="utf-8"))
    payload["verdict"] = "BLOCK"
    document.write_text(json.dumps(payload), encoding="utf-8")

    sent: list[dict[str, object]] = []

    def capture(doc: dict[str, object], _decision: object, **_kwargs: object) -> str:
        sent.append(doc)
        return "ok"

    monkeypatch.setattr("regressor.cli.send_alert", capture)

    assert main(alert_argv(tmp_path)) == 0
    assert "posted to Slack" in capsys.readouterr().out
    assert sent
    recorded = json.loads((tmp_path / "alerts.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert recorded["action"] == ACTION_FIRED
    assert recorded["verdict"] == "BLOCK"


def test_alert_needs_a_document_or_history(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["alert", "--alerts-log", str(tmp_path / "alerts.jsonl")])
    assert code == EXIT_USAGE
    assert "--document is required" in capsys.readouterr().out


def test_compare_html_defaults_to_the_reports_directory(tmp_path: Path) -> None:
    """`--html` with no path writes where a report conventionally lives.

    The flag still takes one, because CI writes into its own scratch
    directory; the default exists so that producing a report by hand is not an
    exercise in remembering a path.
    """
    dataset_with(tmp_path, golden("gold_0001", expected="billing"))
    write_floor(tmp_path)
    two_runs_in(tmp_path / "runs.db")

    parsed = build_parser().parse_args(compare_argv(tmp_path, "--html"))
    assert parsed.html == HTML_REPORT_RELPATH
    explicit = build_parser().parse_args(compare_argv(tmp_path, "--html", "elsewhere/page.html"))
    assert explicit.html == Path("elsewhere/page.html")


def test_compare_writes_the_full_report_when_asked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The HTML rendering is the published report, calibration panel and all."""
    dataset_with(tmp_path, golden("gold_0001", expected="billing"))
    write_floor(tmp_path)
    two_runs_in(tmp_path / "runs.db")

    code = main(compare_argv(tmp_path, "--html", str(tmp_path / "out" / "page.html")))
    capsys.readouterr()
    assert code == 0

    page = (tmp_path / "out" / "page.html").read_text(encoding="utf-8")
    assert page.startswith("<!doctype html>")
    # The instruments come before the results, and nothing is fetched.
    assert page.index("Calibration") < page.index("Per tier")
    assert "https://" not in page
    assert "<script" not in page
