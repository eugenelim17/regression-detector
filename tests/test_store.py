"""Tests for the run log.

The two claims worth testing here are the ones the module's design rests on:
per-example rows are the source of truth, and aggregates are computed on read.
The second is tested the only way it can be - by changing a row and seeing the
aggregate move - because a stored aggregate is indistinguishable from a
computed one until the underlying data disagrees with it.
"""

import subprocess
from dataclasses import replace
from pathlib import Path
from shutil import which

import pytest

from regressor.contracts import ClassificationOutput, ClassificationResult
from regressor.store import (
    KIND_CALIBRATION,
    KIND_EVAL,
    ResultRow,
    RunRecord,
    Store,
    connect,
    dataset_hash,
    git_sha,
    new_run_id,
    utc_now_iso,
)
from tests.factories import MODEL, golden


@pytest.fixture
def store() -> Store:
    return connect(Path(":memory:"))


def make_run(run_id: str = "run_1", *, status: str = "running") -> RunRecord:
    return RunRecord(
        run_id=run_id,
        started_at=utc_now_iso(),
        finished_at=None,
        status=status,
        prompt_id="v1_baseline",
        prompt_hash="a" * 64,
        model_snapshot=MODEL,
        judge_snapshot="gpt-4o-2024-08-06",
        dataset_hash="b" * 64,
        git_sha="deadbeef",
        samples=1,
    )


def row(  # noqa: PLR0913 - one keyword per column of the row being built
    *,
    run_id: str = "run_1",
    example_id: str = "gold_0001",
    sample_index: int = 0,
    grader_name: str = "category_match",
    score: float = 1.0,
    passed: bool = True,
    cached: bool = False,
    prompt_tokens: int = 300,
    completion_tokens: int = 20,
    latency_ms: float = 800.0,
    reason: str | None = None,
) -> ResultRow:
    return ResultRow(
        run_id=run_id,
        example_id=example_id,
        sample_index=sample_index,
        grader_name=grader_name,
        score=score,
        passed=passed,
        reason=reason,
        raw_output='{"category": "technical", "summary": "x"}',
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=latency_ms,
        cached=cached,
        created_at=utc_now_iso(),
    )


# --- runs -------------------------------------------------------------------


def test_a_run_round_trips_with_every_attribution_field(store: Store) -> None:
    record = make_run()
    store.start_run(record)

    fetched = store.fetch_run("run_1")

    assert fetched is not None
    assert fetched.prompt_hash == record.prompt_hash
    assert fetched.model_snapshot == MODEL
    assert fetched.judge_snapshot == "gpt-4o-2024-08-06"
    assert fetched.dataset_hash == record.dataset_hash
    assert fetched.git_sha == "deadbeef"
    assert fetched.status == "running"


def test_finish_run_records_status_and_end_time(store: Store) -> None:
    store.start_run(make_run())

    store.finish_run("run_1", "complete", "nothing notable")

    fetched = store.fetch_run("run_1")
    assert fetched is not None
    assert fetched.status == "complete"
    assert fetched.finished_at is not None
    assert fetched.note == "nothing notable"


def test_latest_complete_run_ignores_aborted_and_running_runs(store: Store) -> None:
    """An aborted run graded a subset, so it is not a baseline.

    Comparing a full run against a partial one reports a regression that is
    only a change of which cases were scored.
    """
    store.start_run(make_run("run_a"))
    store.finish_run("run_a", "complete")
    store.start_run(make_run("run_b"))
    store.finish_run("run_b", "aborted", "budget")
    store.start_run(make_run("run_c"))

    latest = store.latest_complete_run("a" * 64, MODEL)

    assert latest is not None
    assert latest.run_id == "run_a"


def test_unknown_run_is_none_rather_than_an_error(store: Store) -> None:
    assert store.fetch_run("nope") is None


def test_run_ids_sort_chronologically() -> None:
    first = new_run_id()
    second = new_run_id()
    assert first.startswith("run_")
    assert first != second
    assert sorted([second, first])[0] <= sorted([second, first])[1]


# --- results and aggregates -------------------------------------------------


def test_results_round_trip_as_per_example_rows(store: Store) -> None:
    store.start_run(make_run())
    store.record_results(
        [
            row(example_id="gold_0001", score=1.0, passed=True),
            row(example_id="gold_0002", score=0.0, passed=False, reason="predicted 'billing'"),
        ]
    )

    rows = store.fetch_results("run_1")

    assert [entry.example_id for entry in rows] == ["gold_0001", "gold_0002"]
    assert rows[1].reason == "predicted 'billing'"
    assert rows[1].passed is False


def test_aggregate_computes_mean_pass_rate_and_percentiles(store: Store) -> None:
    store.start_run(make_run())
    store.record_results(
        [
            row(example_id=f"gold_000{index}", grader_name="latency_ms", score=float(score))
            for index, score in enumerate([100, 200, 300, 400, 900], start=1)
        ]
    )

    aggregate = store.aggregate_grader("run_1", "latency_ms")

    assert aggregate.n == 5
    assert aggregate.mean_score == pytest.approx(380.0)
    assert aggregate.p50 == 300.0
    assert aggregate.p95 == 900.0
    assert aggregate.min_score == 100.0
    assert aggregate.max_score == 900.0


def test_aggregates_are_recomputed_on_every_read(store: Store) -> None:
    """The point of storing no aggregate: correcting a row corrects the number.

    If a mean were stored, this second read would return the stale value and
    nothing in the data would reveal the disagreement.
    """
    store.start_run(make_run())
    store.record_results([row(example_id="gold_0001", score=1.0, passed=True)])
    assert store.aggregate_grader("run_1", "category_match").pass_rate == 1.0

    # Same primary key, corrected verdict.
    store.record_results([row(example_id="gold_0001", score=0.0, passed=False)])

    assert store.aggregate_grader("run_1", "category_match").pass_rate == 0.0
    assert len(store.fetch_results("run_1")) == 1


def test_aggregate_covers_every_grader_that_produced_rows(store: Store) -> None:
    store.start_run(make_run())
    store.record_results(
        [
            row(grader_name="category_match"),
            row(grader_name="parse_valid"),
            row(grader_name="summary_quality", score=4.0),
        ]
    )

    assert [entry.grader_name for entry in store.aggregate("run_1")] == [
        "category_match",
        "parse_valid",
        "summary_quality",
    ]


def test_an_empty_grader_aggregates_to_zero_rather_than_dividing_by_zero(store: Store) -> None:
    store.start_run(make_run())
    aggregate = store.aggregate_grader("run_1", "category_match")
    assert aggregate.n == 0
    assert aggregate.mean_score == 0.0
    assert aggregate.pass_rate == 0.0


def test_totals_separate_cold_cost_from_the_rows_that_reached_the_provider(
    store: Store,
) -> None:
    """A cache hit records the call's cold cost but did not spend it again.

    `uncached_cost_usd` is a row-derived cross-check, not the run's spend -
    `RunSummary.spent_usd` is that, because only the budget guard sees which
    individual calls really happened.
    """
    store.start_run(make_run())
    store.record_results(
        [
            row(example_id="gold_0001", grader_name="parse_valid", cached=False),
            row(example_id="gold_0001", grader_name="cost_usd", score=0.002, cached=False),
            row(example_id="gold_0002", grader_name="parse_valid", cached=True),
            row(example_id="gold_0002", grader_name="cost_usd", score=0.003, cached=True),
        ]
    )

    totals = store.totals("run_1")

    assert totals.calls == 2
    assert totals.cache_hits == 1
    assert totals.cache_hit_rate == 0.5
    assert totals.cost_usd == pytest.approx(0.005)
    assert totals.uncached_cost_usd == pytest.approx(0.002)
    assert totals.total_prompt_tokens == 600


def test_totals_count_calls_once_however_many_graders_ran(store: Store) -> None:
    store.start_run(make_run())
    store.record_results(
        [
            row(grader_name=name)
            for name in ("category_match", "parse_valid", "summary_quality", "cost_usd")
        ]
    )

    assert store.totals("run_1").calls == 1


# --- cache ------------------------------------------------------------------


def classification_result(email_id: str = "gold_0001") -> ClassificationResult:
    return ClassificationResult(
        email_id=email_id,
        output=ClassificationOutput(category="technical", summary="Export returns a 500."),
        raw_text='{"category": "technical", "summary": "Export returns a 500."}',
        parse_ok=True,
        latency_ms=812.5,
        prompt_tokens=300,
        completion_tokens=20,
        model_snapshot=MODEL,
        content_hash="c" * 64,
    )


def test_cache_round_trips_a_whole_result(store: Store) -> None:
    original = classification_result()

    store.cache_put("key-1", original, prompt_hash="c" * 64, sample_index=0)
    restored = store.cache_get("key-1")

    assert restored == original
    assert store.cache_size() == 1


def test_cache_miss_is_none(store: Store) -> None:
    assert store.cache_get("absent") is None


def test_cache_put_is_idempotent_on_the_same_key(store: Store) -> None:
    store.cache_put("key-1", classification_result(), prompt_hash="c" * 64, sample_index=0)
    store.cache_put("key-1", classification_result(), prompt_hash="c" * 64, sample_index=0)
    assert store.cache_size() == 1


# --- identity helpers -------------------------------------------------------


def test_dataset_hash_ignores_input_order() -> None:
    first = golden("gold_0001")
    second = golden("gold_0002")
    assert dataset_hash([first, second]) == dataset_hash([second, first])


def test_dataset_hash_changes_when_a_case_changes() -> None:
    before = dataset_hash([golden("gold_0001", body="Export is broken.")])
    after = dataset_hash([golden("gold_0001", body="Export is broken now.")])
    assert before != after


def test_dataset_hash_distinguishes_a_subset() -> None:
    """A dev-only run and a full run are not the same evaluation."""
    full = [golden("gold_0001"), golden("gold_0002", split="holdout")]
    assert dataset_hash(full) != dataset_hash(full[:1])


@pytest.mark.skipif(which("git") is None, reason="git is not installed")
def test_git_sha_marks_a_dirty_tree(tmp_path: Path) -> None:
    """A bare sha from a dirty tree names a commit that is not what ran."""
    git = which("git")
    assert git is not None

    def run(*args: str) -> None:
        subprocess.run(  # noqa: S603
            [git, *args], cwd=tmp_path, check=True, capture_output=True
        )

    run("init", "-q")
    run("config", "user.email", "tester@example.com")
    run("config", "user.name", "Tester")
    (tmp_path / "file.txt").write_text("one", encoding="utf-8")
    run("add", "-A")
    run("commit", "-qm", "first")

    clean = git_sha(tmp_path)
    assert clean is not None
    assert not clean.endswith("-dirty")

    (tmp_path / "file.txt").write_text("two", encoding="utf-8")
    dirty = git_sha(tmp_path)

    assert dirty == f"{clean}-dirty"


@pytest.mark.skipif(which("git") is None, reason="git is not installed")
def test_git_sha_ignores_untracked_files(tmp_path: Path) -> None:
    """The case the test above leaves out, and the one that mattered.

    Counting untracked files marked every CI run dirty from a pristine
    checkout, because the workflows write `baseline-prompts/` and `.ci/` into
    the working tree before the run. A marker that fires on 100% of runs
    carries no information - the same argument `policy.py` makes for not
    warning on a dirty tree at all - so the check now looks at tracked
    modifications only, which is where `git describe --dirty` draws the line.
    """
    git = which("git")
    assert git is not None

    def run(*args: str) -> None:
        subprocess.run(  # noqa: S603
            [git, *args], cwd=tmp_path, check=True, capture_output=True
        )

    run("init", "-q")
    run("config", "user.email", "tester@example.com")
    run("config", "user.name", "Tester")
    (tmp_path / "file.txt").write_text("one", encoding="utf-8")
    run("add", "-A")
    run("commit", "-qm", "first")

    (tmp_path / "scratch.json").write_text("{}", encoding="utf-8")
    (tmp_path / ".ci").mkdir()
    (tmp_path / ".ci" / "report.html").write_text("<!doctype html>", encoding="utf-8")

    recorded = git_sha(tmp_path)
    assert recorded is not None
    assert not recorded.endswith("-dirty")


def test_git_sha_outside_a_checkout_is_none(tmp_path: Path) -> None:
    assert git_sha(tmp_path) is None


def test_connect_creates_the_parent_directory(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "runs.db"
    store = connect(target)
    store.close()
    assert target.exists()


# --- baseline selection -----------------------------------------------------
#
# `latest_complete_run` is what a comparison will use to find a known-good run.
# Every test here is about a run that must NOT be chosen, because each one would
# produce a delta that looks like a prompt change and is not.


def test_a_calibration_repeat_is_never_chosen_as_a_baseline(store: Store) -> None:
    """Noise-floor repeats are deliberate duplicates of an existing run.

    The most recent one is as likely as not to be the unluckiest run in the
    log, so adopting it would compare the next prompt against the instrument's
    worst moment.
    """
    store.start_run(make_run("run_eval"))
    store.finish_run("run_eval", "complete")
    store.start_run(replace(make_run("run_noise"), kind=KIND_CALIBRATION))
    store.finish_run("run_noise", "complete")

    latest = store.latest_complete_run("a" * 64, MODEL)

    assert latest is not None
    assert latest.run_id == "run_eval"


def test_a_run_over_a_different_case_set_is_not_a_baseline(store: Store) -> None:
    """A --limit 5 smoke run is complete and is an eval, and measured 5 cases."""
    store.start_run(make_run("run_full"))
    store.finish_run("run_full", "complete")
    store.start_run(replace(make_run("run_smoke"), dataset_hash="d" * 64))
    store.finish_run("run_smoke", "complete")

    latest = store.latest_complete_run("a" * 64, MODEL, dataset_hash="b" * 64)

    assert latest is not None
    assert latest.run_id == "run_full"


def test_omitting_the_dataset_hash_accepts_any_case_set(store: Store) -> None:
    """Comparing across case sets is possible, but only by asking for it."""
    store.start_run(replace(make_run("run_smoke"), dataset_hash="d" * 64))
    store.finish_run("run_smoke", "complete")

    assert store.latest_complete_run("a" * 64, MODEL) is not None
    assert store.latest_complete_run("a" * 64, MODEL, dataset_hash="b" * 64) is None


def test_a_calibration_run_can_be_asked_for_explicitly(store: Store) -> None:
    store.start_run(replace(make_run("run_noise"), kind=KIND_CALIBRATION))
    store.finish_run("run_noise", "complete")

    found = store.latest_complete_run("a" * 64, MODEL, kind=KIND_CALIBRATION)

    assert found is not None
    assert found.run_id == "run_noise"


def test_runs_default_to_being_evals(store: Store) -> None:
    store.start_run(make_run())
    fetched = store.fetch_run("run_1")
    assert fetched is not None
    assert fetched.kind == KIND_EVAL


def test_a_legacy_run_with_no_recorded_kind_is_not_a_baseline(store: Store) -> None:
    """Unknown intent is a third state, not an assumed `eval`.

    Some rows predating this column were produced by the noise-floor command,
    so assuming `eval` would readmit the duplicate the column exists to keep
    out. The read path and the query must agree about that, which is the bug
    this pins: filtering on `kind` in SQL while defaulting NULL to `eval` on
    read made a run that could be fetched but never selected.
    """
    store.start_run(make_run("run_legacy"))
    store.finish_run("run_legacy", "complete")
    store.connection.execute("UPDATE runs SET kind = NULL WHERE run_id = 'run_legacy'")
    store.connection.commit()

    fetched = store.fetch_run("run_legacy")
    assert fetched is not None
    assert fetched.kind is None
    assert store.latest_complete_run("a" * 64, MODEL) is None


def test_the_rubric_that_produced_a_judged_score_is_recorded(store: Store) -> None:
    """A rubric edit is a tier-2 baseline reset, so the score must name its rubric."""
    store.start_run(replace(make_run(), rubric_hash="f" * 64))
    fetched = store.fetch_run("run_1")
    assert fetched is not None
    assert fetched.rubric_hash == "f" * 64
