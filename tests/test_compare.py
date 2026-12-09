"""Tests for the paired comparison of two runs.

The arithmetic lives in `stats.py` and is tested there against hand-computed
values. What is tested here is everything around it: that the pairing is an
intersection on example id and says what it dropped, that the preconditions
for a comparison meaning anything are enforced per tier rather than globally,
and that a changed rubric cannot be reported as a quality change.
"""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from regressor.compare import (
    CHANGE_BROKEN,
    CHANGE_FIXED,
    GRADER_CATEGORY,
    GRADER_SUMMARY,
    SCOPE_TIER2,
    ComparisonError,
    compare_runs,
    comparison_payload,
    flipped_outputs,
    pair_grader,
    thresholds_from_report,
)
from regressor.runner import STATUS_ABORTED, STATUS_COMPLETE
from regressor.store import (
    KIND_CALIBRATION,
    KIND_EVAL,
    ResultRow,
    RunRecord,
    Store,
    connect,
    utc_now_iso,
)
from tests.factories import MODEL, golden

JUDGE = "gpt-4o-2024-08-06"
RUBRIC = "r" * 64
# Deliberately not `MODEL`: a test that "changes" the model to the default
# value changes nothing, and would pass against code that never checks.
OTHER_MODEL = "gpt-4o-2024-08-06"


@pytest.fixture
def store() -> Store:
    return connect(Path(":memory:"))


def row(
    run_id: str,
    example_id: str,
    grader_name: str,
    *,
    score: float,
    passed: bool,
    sample_index: int = 0,
) -> ResultRow:
    return ResultRow(
        run_id=run_id,
        example_id=example_id,
        sample_index=sample_index,
        grader_name=grader_name,
        score=score,
        passed=passed,
        reason=None,
        raw_output="{}",
        prompt_tokens=100,
        completion_tokens=20,
        latency_ms=500.0,
        cached=False,
        created_at=utc_now_iso(),
    )


def seed_run(  # noqa: PLR0913 - one keyword per run-record column under test
    store: Store,
    run_id: str,
    *,
    category: dict[str, bool] | None = None,
    summary: dict[str, float] | None = None,
    prompt_hash: str = "a" * 64,
    model: str = MODEL,
    judge: str | None = JUDGE,
    rubric: str | None = RUBRIC,
    dataset_hash: str = "b" * 64,
    status: str = STATUS_COMPLETE,
    kind: str = KIND_EVAL,
    git_sha: str = "deadbeef",
) -> RunRecord:
    """Record one run with the given per-example verdicts and no provider."""
    record = RunRecord(
        run_id=run_id,
        started_at=utc_now_iso(),
        finished_at=None,
        status="running",
        prompt_id="v1_baseline",
        prompt_hash=prompt_hash,
        model_snapshot=model,
        judge_snapshot=judge,
        dataset_hash=dataset_hash,
        git_sha=git_sha,
        samples=1,
        rubric_hash=rubric,
        kind=kind,
    )
    store.start_run(record)
    rows = [
        row(run_id, example_id, GRADER_CATEGORY, score=1.0 if passed else 0.0, passed=passed)
        for example_id, passed in (category or {}).items()
    ]
    rows += [
        row(run_id, example_id, GRADER_SUMMARY, score=score, passed=score >= 3.0)
        for example_id, score in (summary or {}).items()
    ]
    store.record_results(rows)
    store.finish_run(run_id, status)
    fetched = store.fetch_run(run_id)
    assert fetched is not None
    return fetched


def ids(count: int, *, start: int = 1) -> list[str]:
    return [f"gold_{index:04d}" for index in range(start, start + count)]


# --- pairing ----------------------------------------------------------------


def test_pairing_keeps_only_ids_present_in_both_runs_and_says_what_it_dropped(
    store: Store,
) -> None:
    """Silently intersecting would let coverage loss read as a quality change."""
    seed_run(store, "base", category={"gold_0001": True, "gold_0002": True, "gold_0003": False})
    seed_run(store, "cand", category={"gold_0002": True, "gold_0003": True, "gold_0004": True})

    pairing = pair_grader(
        store.fetch_results("base", GRADER_CATEGORY),
        store.fetch_results("cand", GRADER_CATEGORY),
        grader_name=GRADER_CATEGORY,
    )

    assert pairing.example_ids == ("gold_0002", "gold_0003")
    assert pairing.baseline_only == ("gold_0001",)
    assert pairing.candidate_only == ("gold_0004",)
    assert pairing.n_pairs == 2


def test_pairing_refuses_repeated_samples_of_one_case(store: Store) -> None:
    """Samples are repeated measurements of one case, not independent pairs.

    Treating five samples as five pairs would multiply n by five and shrink
    every p-value, manufacturing significance out of re-asking about the same
    email. Collapsing them is a modelling decision with more than one right
    answer, so it is refused rather than made silently.
    """
    seed_run(store, "base", category={"gold_0001": True})
    seed_run(store, "cand", category={"gold_0001": True})
    store.record_results(
        [row("cand", "gold_0001", GRADER_CATEGORY, score=0.0, passed=False, sample_index=1)]
    )

    with pytest.raises(ComparisonError, match="not independent pairs"):
        pair_grader(
            store.fetch_results("base", GRADER_CATEGORY),
            store.fetch_results("cand", GRADER_CATEGORY),
            grader_name=GRADER_CATEGORY,
        )


# --- category tier ----------------------------------------------------------


def test_category_comparison_counts_the_table_and_names_every_flip(store: Store) -> None:
    """b and c are reported as counts *and* as ids.

    The p-value says a change happened; the ids say which emails stopped
    working, which is the only form the result can be acted on in.
    """
    baseline = dict.fromkeys(ids(10), True)
    candidate = dict(baseline)
    candidate["gold_0003"] = False
    candidate["gold_0007"] = False
    baseline["gold_0009"] = False

    seed_run(store, "base", category=baseline, prompt_hash="a" * 64)
    seed_run(store, "cand", category=candidate, prompt_hash="c" * 64)

    comparison = compare_runs(store, baseline_id="base", candidate_id="cand")
    category = next(item for item in comparison.category if item.grader_name == GRADER_CATEGORY)

    assert category.result.newly_broken == 2
    assert category.result.newly_fixed == 1
    assert category.newly_broken == ("gold_0003", "gold_0007")
    assert category.newly_fixed == ("gold_0009",)
    assert category.result.both_pass == 7
    assert category.result.both_fail == 0
    assert category.result.n_pairs == 10
    assert category.result.delta_cases == -1


def test_category_comparison_measures_the_discordant_rate_from_this_pair(
    store: Store,
) -> None:
    """The stored MDE assumes a rate; a real pair makes it measurable.

    CLAUDE.md requires this: 2p(1-p) describes two unrelated systems, and two
    revisions of one prompt fail on mostly the same cases, so the assumption
    cannot be inherited by a comparison that is able to measure the truth.
    """
    baseline = dict.fromkeys(ids(20), True)
    candidate = dict(baseline)
    candidate["gold_0005"] = False

    seed_run(store, "base", category=baseline, prompt_hash="a" * 64)
    seed_run(store, "cand", category=candidate, prompt_hash="c" * 64)

    comparison = compare_runs(store, baseline_id="base", candidate_id="cand")
    category = next(item for item in comparison.category if item.grader_name == GRADER_CATEGORY)

    assert category.result.discordant_rate == pytest.approx(1 / 20)
    assert category.remeasured_mde is not None
    assert "measured from this pair" in category.remeasured_mde.discordant_rate_source
    # Not the 2p(1-p) stand-in, which for p = 1.0 would be zero.
    assert category.remeasured_mde.discordant_rate == pytest.approx(1 / 20)


# --- summary tier -----------------------------------------------------------


def test_largest_drops_lists_only_drops(store: Store) -> None:
    """A list named for damage must not fill with gains once drops run out.

    Sorting every move ascending and truncating looks right and is not: with
    one drop and four gains, the tail of the list reads as further damage.
    """
    seed_run(
        store,
        "base",
        category=dict.fromkeys(ids(5), True),
        summary={"gold_0001": 5.0, "gold_0002": 3.0, "gold_0003": 3.0, "gold_0004": 4.0},
        prompt_hash="a" * 64,
    )
    seed_run(
        store,
        "cand",
        category=dict.fromkeys(ids(5), True),
        summary={"gold_0001": 4.0, "gold_0002": 5.0, "gold_0003": 4.0, "gold_0004": 5.0},
        prompt_hash="c" * 64,
    )

    comparison = compare_runs(store, baseline_id="base", candidate_id="cand")
    assert comparison.summary is not None
    assert comparison.summary.largest_drops == (("gold_0001", -1.0),)
    assert comparison.summary.cases_worse == 1
    assert comparison.summary.cases_better == 3
    assert all(delta < 0 for _, delta in comparison.summary.largest_drops)


def test_summary_tier_is_absent_when_no_case_is_judged_in_both_runs(store: Store) -> None:
    """A missing reference summary is a dataset property, not a regression."""
    seed_run(store, "base", category=dict.fromkeys(ids(3), True), prompt_hash="a" * 64)
    seed_run(store, "cand", category=dict.fromkeys(ids(3), True), prompt_hash="c" * 64)

    comparison = compare_runs(store, baseline_id="base", candidate_id="cand")
    assert comparison.summary is not None
    assert comparison.summary.result is None
    assert comparison.summary.absent_reason is not None
    assert "property of the dataset" in comparison.summary.absent_reason


# --- comparability ----------------------------------------------------------


def test_a_changed_rubric_blocks_tier_two_and_leaves_tier_one_standing(
    store: Store,
) -> None:
    """Scoping matters as much as severity.

    A rubric edit means the two sides were scored against different
    definitions of quality, so the tier-2 interval would be confident about an
    artefact. Tier 1 involves no judge and is unaffected - failing the whole
    comparison would discard a usable deterministic result.
    """
    seed_run(
        store,
        "base",
        category=dict.fromkeys(ids(5), True),
        summary={"gold_0001": 4.0, "gold_0002": 5.0},
        prompt_hash="a" * 64,
        rubric="old" + "0" * 61,
    )
    seed_run(
        store,
        "cand",
        category=dict.fromkeys(ids(5), True),
        summary={"gold_0001": 5.0, "gold_0002": 5.0},
        prompt_hash="c" * 64,
        rubric="new" + "0" * 61,
    )

    comparison = compare_runs(store, baseline_id="base", candidate_id="cand")

    assert comparison.summary is not None
    assert comparison.summary.result is None
    assert comparison.summary.absent_reason is not None
    assert "baseline reset" in comparison.summary.absent_reason
    assert {caveat.code for caveat in comparison.blocking(SCOPE_TIER2)} == {"rubric_changed"}
    # Tier 1 survived.
    assert comparison.category
    assert comparison.category[0].result.n_pairs == 5


def test_a_changed_judge_snapshot_blocks_tier_two(store: Store) -> None:
    seed_run(
        store,
        "base",
        category=dict.fromkeys(ids(3), True),
        summary={"gold_0001": 4.0},
        prompt_hash="a" * 64,
        judge="gpt-4o-2024-08-06",
    )
    seed_run(
        store,
        "cand",
        category=dict.fromkeys(ids(3), True),
        summary={"gold_0001": 5.0},
        prompt_hash="c" * 64,
        judge="gpt-4o-2024-11-20",
    )

    comparison = compare_runs(store, baseline_id="base", candidate_id="cand")
    assert comparison.summary is not None
    assert comparison.summary.result is None
    assert {caveat.code for caveat in comparison.blocking(SCOPE_TIER2)} == {"judge_changed"}


def test_an_aborted_run_cannot_be_a_side_of_a_comparison(store: Store) -> None:
    """It graded a subset, so its aggregates describe a different evaluation."""
    seed_run(store, "base", category=dict.fromkeys(ids(5), True))
    seed_run(
        store,
        "cand",
        category=dict.fromkeys(ids(2), True),
        prompt_hash="c" * 64,
        status=STATUS_ABORTED,
    )

    with pytest.raises(ComparisonError, match="not complete"):
        compare_runs(store, baseline_id="base", candidate_id="cand")


def test_a_run_cannot_be_compared_with_itself(store: Store) -> None:
    """Every pair would be concordant by construction.

    The result would be a p-value of 1.0 and a zero delta - indistinguishable
    in a report from a change that was genuinely safe.
    """
    seed_run(store, "base", category=dict.fromkeys(ids(5), True))
    with pytest.raises(ComparisonError, match="compared with itself"):
        compare_runs(store, baseline_id="base", candidate_id="base")


def test_an_unchanged_prompt_and_model_warns_that_this_measures_noise(
    store: Store,
) -> None:
    seed_run(store, "base", category=dict.fromkeys(ids(5), True))
    seed_run(store, "cand", category=dict.fromkeys(ids(5), True))

    comparison = compare_runs(store, baseline_id="base", candidate_id="cand")
    codes = {caveat.code for caveat in comparison.caveats}
    assert "nothing_changed" in codes
    assert not comparison.blocking("both")


def test_changing_the_prompt_and_the_model_together_warns(store: Store) -> None:
    """A delta cannot be attributed to either one."""
    seed_run(store, "base", category=dict.fromkeys(ids(5), True))
    seed_run(
        store,
        "cand",
        category=dict.fromkeys(ids(5), True),
        prompt_hash="c" * 64,
        model=OTHER_MODEL,
    )

    comparison = compare_runs(store, baseline_id="base", candidate_id="cand")
    assert "two_variables_changed" in {caveat.code for caveat in comparison.caveats}


def test_a_calibration_repeat_as_a_side_is_flagged(store: Store) -> None:
    """A noise repeat is a deliberate duplicate, not a candidate."""
    seed_run(store, "base", category=dict.fromkeys(ids(5), True))
    seed_run(
        store,
        "cand",
        category=dict.fromkeys(ids(5), True),
        prompt_hash="c" * 64,
        kind=KIND_CALIBRATION,
    )

    comparison = compare_runs(store, baseline_id="base", candidate_id="cand")
    assert "not_an_eval_run" in {caveat.code for caveat in comparison.caveats}


def test_a_dirty_tree_is_recorded_as_a_caveat(store: Store) -> None:
    seed_run(store, "base", category=dict.fromkeys(ids(3), True), git_sha="abc123-dirty")
    seed_run(store, "cand", category=dict.fromkeys(ids(3), True), prompt_hash="c" * 64)

    comparison = compare_runs(store, baseline_id="base", candidate_id="cand")
    assert "dirty_tree" in {caveat.code for caveat in comparison.caveats}


# --- thresholds -------------------------------------------------------------


def test_thresholds_ignore_an_unmeasured_section() -> None:
    """An unmeasured floor must not become a floor of zero.

    That substitution is the one that licenses any threshold at all, so it is
    the one worth a test: absent has to stay absent.
    """
    report = {
        "sections": {
            "noise_floor": {"status": "unmeasured", "reason": "nobody has run it"},
            "mde": {"status": "unmeasured", "reason": "nor this"},
        }
    }
    thresholds = thresholds_from_report(report)
    assert thresholds.tier1_noise_span is None
    assert thresholds.tier2_noise_span is None
    assert thresholds.tier1_stored_mde is None
    assert len(thresholds.absent) == 2
    assert any("calibrate noise-floor" in reason for reason in thresholds.absent)


def test_thresholds_read_the_measured_values() -> None:
    report = {
        "sections": {
            "noise_floor": {
                "status": "measured",
                "measured_at": "2026-12-09T16:04:23+00:00",
                "graders": {
                    "category_match": {"span": 0.0208, "sd": 0.0073},
                    "summary_quality": {"span": 0.1220, "sd": 0.0378},
                },
            },
            "mde": {
                "status": "measured",
                "measured_at": "2026-12-09T16:08:47+00:00",
                "tier1_category": {
                    "mde_pass_rate_points": 0.1321,
                    "min_flips_for_significance": 6,
                },
                "tier2_summary": {"mde_rubric_points": 0.3137, "judge_run_sd": 0.0378},
            },
        }
    }
    thresholds = thresholds_from_report(report)
    assert thresholds.tier1_noise_span == pytest.approx(0.0208)
    assert thresholds.tier1_stored_mde == pytest.approx(0.1321)
    assert thresholds.tier1_min_flips == 6
    assert thresholds.tier2_noise_span == pytest.approx(0.1220)
    assert thresholds.tier2_stored_mde == pytest.approx(0.3137)
    assert thresholds.tier2_judge_run_sd == pytest.approx(0.0378)
    assert thresholds.absent == ()


def test_exceeding_the_noise_floor_is_unknown_without_a_measured_floor(
    store: Store,
) -> None:
    """None, not False. "No floor measured" is not "the effect is small"."""
    seed_run(store, "base", category=dict.fromkeys(ids(5), True), prompt_hash="a" * 64)
    seed_run(store, "cand", category=dict.fromkeys(ids(5), False), prompt_hash="c" * 64)

    comparison = compare_runs(store, baseline_id="base", candidate_id="cand", report={})
    assert comparison.exceeds_tier1_noise() is None
    assert comparison.exceeds_tier2_noise() is None


def test_an_effect_inside_the_measured_floor_is_reported_as_such(store: Store) -> None:
    """One flip in 96 is smaller than the floor's own 2.1-point span."""
    baseline = dict.fromkeys(ids(96), True)
    candidate = dict(baseline)
    candidate["gold_0031"] = False

    seed_run(store, "base", category=baseline, prompt_hash="a" * 64)
    seed_run(store, "cand", category=candidate, prompt_hash="c" * 64)

    report = {
        "sections": {
            "noise_floor": {
                "status": "measured",
                "graders": {"category_match": {"span": 0.0208, "sd": 0.0073}},
            }
        }
    }
    comparison = compare_runs(store, baseline_id="base", candidate_id="cand", report=report)
    assert comparison.exceeds_tier1_noise() is False

    big = dict.fromkeys(ids(96), True)
    for example_id in ids(20):
        big[example_id] = False
    seed_run(store, "worse", category=big, prompt_hash="d" * 64)
    louder = compare_runs(store, baseline_id="base", candidate_id="worse", report=report)
    assert louder.exceeds_tier1_noise() is True


# --- per-case diff ----------------------------------------------------------


def seed_outputs(
    store: Store,
    run_id: str,
    *,
    outputs: dict[str, tuple[str, str]],
    passed: dict[str, bool],
    scores: dict[str, float] | None = None,
    reasons: dict[str, str] | None = None,
    prompt_hash: str = "a" * 64,
) -> None:
    """Record a run whose rows carry real response bodies."""
    store.start_run(
        RunRecord(
            run_id=run_id,
            started_at=utc_now_iso(),
            finished_at=None,
            status="running",
            prompt_id="v1_baseline",
            prompt_hash=prompt_hash,
            model_snapshot=MODEL,
            judge_snapshot=JUDGE,
            dataset_hash="b" * 64,
            git_sha="deadbeef",
            samples=1,
            rubric_hash=RUBRIC,
        )
    )
    rows: list[ResultRow] = []
    for example_id, (category, summary) in outputs.items():
        body = json.dumps({"category": category, "summary": summary})
        rows.append(
            replace(
                row(run_id, example_id, GRADER_CATEGORY, score=0.0, passed=passed[example_id]),
                score=1.0 if passed[example_id] else 0.0,
                raw_output=body,
            )
        )
        if scores and example_id in scores:
            rows.append(
                replace(
                    row(run_id, example_id, GRADER_SUMMARY, score=scores[example_id], passed=True),
                    raw_output=body,
                    reason=(reasons or {}).get(example_id),
                )
            )
    store.record_results(rows)
    store.finish_run(run_id, STATUS_COMPLETE)


def test_the_diff_shows_both_outputs_for_a_category_flip(store: Store) -> None:
    """An aggregate cannot be acted on; the outputs can.

    "tier 1 fell 8.3pp" says nothing about whether the prompt broke refund
    emails or started answering in the wrong language.
    """
    seed_outputs(
        store,
        "base",
        outputs={"gold_0001": ("billing", "Wants a refund for a duplicate charge.")},
        passed={"gold_0001": True},
        scores={"gold_0001": 5.0},
    )
    seed_outputs(
        store,
        "cand",
        outputs={"gold_0001": ("general", "Has a question about their order.")},
        passed={"gold_0001": False},
        scores={"gold_0001": 2.0},
        reasons={"gold_0001": "Loses the refund request entirely."},
        prompt_hash="c" * 64,
    )

    comparison = compare_runs(store, baseline_id="base", candidate_id="cand")
    diffs = flipped_outputs(
        store,
        comparison,
        examples=[golden("gold_0001", expected="billing")],
    )

    assert len(diffs) == 1
    diff = diffs[0]
    assert diff.change == CHANGE_BROKEN
    assert diff.expected_category == "billing"
    assert diff.before_category == "billing"
    assert diff.after_category == "general"
    assert diff.category_changed is True
    assert diff.before_summary == "Wants a refund for a duplicate charge."
    assert diff.after_summary == "Has a question about their order."
    assert (diff.before_score, diff.after_score) == (5.0, 2.0)
    assert diff.after_reason == "Loses the refund request entirely."


def test_the_diff_reports_fixes_as_well_as_breaks(store: Store) -> None:
    """A change that breaks one case and repairs another is not neutral.

    Its pass rate is flat, and reporting only the breaks would present a swap
    of which inputs work as nothing having happened.
    """
    before = {
        "gold_0001": ("billing", "A refund request."),
        "gold_0002": ("general", "A vague question."),
    }
    after = {
        "gold_0001": ("general", "A vague question."),
        "gold_0002": ("technical", "The export button fails."),
    }
    seed_outputs(store, "base", outputs=before, passed={"gold_0001": True, "gold_0002": False})
    seed_outputs(
        store,
        "cand",
        outputs=after,
        passed={"gold_0001": False, "gold_0002": True},
        prompt_hash="c" * 64,
    )

    comparison = compare_runs(store, baseline_id="base", candidate_id="cand")
    assert comparison.category[0].result.delta_cases == 0  # flat pass rate

    diffs = flipped_outputs(
        store,
        comparison,
        examples=[
            golden("gold_0001", expected="billing"),
            golden("gold_0002", expected="technical"),
        ],
    )
    assert [diff.change for diff in diffs] == [CHANGE_BROKEN, CHANGE_FIXED]
    assert diffs[0].example_id == "gold_0001"
    assert diffs[1].example_id == "gold_0002"


def test_a_category_flip_outranks_a_score_move_on_the_same_case(store: Store) -> None:
    """The louder fact about a case wins its label."""
    seed_outputs(
        store,
        "base",
        outputs={"gold_0001": ("billing", "A refund request.")},
        passed={"gold_0001": True},
        scores={"gold_0001": 5.0},
    )
    seed_outputs(
        store,
        "cand",
        outputs={"gold_0001": ("general", "Something else.")},
        passed={"gold_0001": False},
        scores={"gold_0001": 3.0},
        prompt_hash="c" * 64,
    )
    comparison = compare_runs(store, baseline_id="base", candidate_id="cand")
    diffs = flipped_outputs(store, comparison, examples=[golden("gold_0001", expected="billing")])
    assert [diff.change for diff in diffs] == [CHANGE_BROKEN]


def test_an_unparsable_response_still_renders_a_diff(store: Store) -> None:
    """A run records failures rather than dropping them.

    A diff that refused to render because one side failed to parse would hide
    the most interesting case in the comparison.
    """
    seed_outputs(
        store,
        "base",
        outputs={"gold_0001": ("billing", "A refund request.")},
        passed={"gold_0001": True},
    )
    seed_outputs(
        store,
        "cand",
        outputs={"gold_0001": ("billing", "A refund request.")},
        passed={"gold_0001": False},
        prompt_hash="c" * 64,
    )
    store.connection.execute(
        "UPDATE results SET raw_output = ? WHERE run_id = 'cand'", ("not json at all",)
    )
    store.connection.commit()

    comparison = compare_runs(store, baseline_id="base", candidate_id="cand")
    diffs = flipped_outputs(store, comparison, examples=[golden("gold_0001", expected="billing")])
    assert len(diffs) == 1
    assert diffs[0].after_category is None
    assert diffs[0].after_summary is None
    assert diffs[0].before_category == "billing"


def test_a_holdout_case_in_the_diff_is_marked(store: Store) -> None:
    """Reading the holdout spends a budget that does not refill."""
    seed_outputs(
        store,
        "base",
        outputs={"gold_0001": ("billing", "A refund request.")},
        passed={"gold_0001": True},
    )
    seed_outputs(
        store,
        "cand",
        outputs={"gold_0001": ("general", "Something else.")},
        passed={"gold_0001": False},
        prompt_hash="c" * 64,
    )
    comparison = compare_runs(store, baseline_id="base", candidate_id="cand")
    diffs = flipped_outputs(
        store,
        comparison,
        examples=[golden("gold_0001", expected="billing", split="holdout")],
    )
    assert diffs[0].in_holdout is True


def test_the_diff_limit_keeps_the_worst_cases(store: Store) -> None:
    """Truncation must not drop a break in favour of an improvement."""
    before = {f"gold_{index:04d}": ("billing", "A refund request.") for index in range(1, 6)}
    after = {f"gold_{index:04d}": ("general", "Something else.") for index in range(1, 6)}
    # gold_0001 breaks; the rest are fixed.
    seed_outputs(
        store,
        "base",
        outputs=before,
        passed={"gold_0001": True, **{f"gold_{i:04d}": False for i in range(2, 6)}},
    )
    seed_outputs(
        store,
        "cand",
        outputs=after,
        passed={"gold_0001": False, **{f"gold_{i:04d}": True for i in range(2, 6)}},
        prompt_hash="c" * 64,
    )
    comparison = compare_runs(store, baseline_id="base", candidate_id="cand")
    examples = [golden(f"gold_{index:04d}", expected="billing") for index in range(1, 6)]
    diffs = flipped_outputs(store, comparison, examples=examples, limit=1)
    assert len(diffs) == 1
    assert diffs[0].change == CHANGE_BROKEN


def test_the_payload_carries_both_outputs_and_keeps_the_tiers_apart(store: Store) -> None:
    seed_outputs(
        store,
        "base",
        outputs={"gold_0001": ("billing", "A refund request.")},
        passed={"gold_0001": True},
        scores={"gold_0001": 5.0},
    )
    seed_outputs(
        store,
        "cand",
        outputs={"gold_0001": ("general", "Something else.")},
        passed={"gold_0001": False},
        scores={"gold_0001": 2.0},
        prompt_hash="c" * 64,
    )
    comparison = compare_runs(store, baseline_id="base", candidate_id="cand")
    diffs = flipped_outputs(store, comparison, examples=[golden("gold_0001", expected="billing")])
    payload = comparison_payload(comparison, diffs)

    assert payload["tier1"][0]["newly_broken"] == 1
    assert payload["tier1"][0]["newly_broken_ids"] == ["gold_0001"]
    assert payload["tier2"] is not None
    assert "delta_pass_rate" not in payload["tier2"]
    assert payload["flipped"][0]["before"]["category"] == "billing"
    assert payload["flipped"][0]["after"]["category"] == "general"
    assert payload["flipped"][0]["before"]["judged_score"] == 5.0
    # Serialisable as it stands: a report that needed massaging first is a
    # report that will drift from the objects it describes.
    json.dumps(payload)
