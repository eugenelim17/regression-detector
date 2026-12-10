"""Tests for per-slice comparison and its multiplicity correction.

The arithmetic of Benjamini-Hochberg is tested in `test_stats.py` against a
hand-worked example. What matters here is what goes *into* the family, because
that is the decision the correction cannot protect against: two names for one
set of rows, a registered tag with no members, and a tier whose slice count
has no business changing another tier's q-values.
"""

from pathlib import Path

import pytest

from regressor.compare import GRADER_CATEGORY
from regressor.contracts import Category
from regressor.dataset import GoldenExample
from regressor.policy import derive_thresholds
from regressor.slices import (
    UNIT_PASS_RATE_PROPORTION,
    SliceAnalysis,
    analyse_slices,
    collapse_identical,
    pre_registered_slices,
    slice_payload,
)
from regressor.store import ResultRow, RunRecord, Store, connect, utc_now_iso
from tests.factories import MODEL, golden

JUDGE = "gpt-4o-2024-08-06"
RUBRIC = "r" * 64


@pytest.fixture
def store() -> Store:
    return connect(Path(":memory:"))


def record_run(
    store: Store,
    run_id: str,
    *,
    category: dict[str, bool],
    summary: dict[str, float] | None = None,
    prompt_hash: str = "a" * 64,
) -> None:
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

    def row(example_id: str, grader: str, score: float, passed: bool) -> ResultRow:
        return ResultRow(
            run_id=run_id,
            example_id=example_id,
            sample_index=0,
            grader_name=grader,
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

    rows = [
        row(example_id, "category_match", 1.0 if ok else 0.0, ok)
        for example_id, ok in category.items()
    ]
    rows += [
        row(example_id, "summary_quality", score, score >= 3.0)
        for example_id, score in (summary or {}).items()
    ]
    store.record_results(rows)
    store.finish_run(run_id, "complete")


# --- pre-registration -------------------------------------------------------


def test_slices_are_derived_from_the_cases_and_never_from_the_scores() -> None:
    """A slice chosen after seeing the delta is the delta restated.

    The membership function takes only examples, so there is no path by which
    a result could influence which hypotheses get tested.
    """
    examples = [
        golden("gold_0001", expected="billing", difficulty="hard", slices=["short"]),
        golden("gold_0002", expected="technical", difficulty="easy", slices=["long"]),
    ]
    definitions = pre_registered_slices(examples)
    names = [definition.name for definition in definitions]

    # Every registered label appears, including the ones with no members.
    assert "slice:typos" in names
    assert "category:account" in names
    assert "difficulty:medium" in names
    # Fixed order, from the vocabularies rather than the data.
    assert names == [definition.name for definition in pre_registered_slices(examples)]
    short = next(item for item in definitions if item.name == "slice:short")
    assert short.example_ids == frozenset({"gold_0001"})


def test_identical_slices_collapse_to_one_hypothesis() -> None:
    """`difficulty: hard` and `ambiguous` are the same rows by construction.

    `hard` was defined as "a second category is defensible", which is what the
    `ambiguous` tag means, so the two select identically. Correcting across
    both counts one question twice: it enlarges the family and lets a single
    finding appear as two independent ones.
    """
    # The slice, difficulty and category labels have to cross-cut, or a small
    # fixture coincides by accident and the test stops being about the pair it
    # names. That the first attempt collapsed `short` with `easy` as well is
    # the behaviour working, not failing.
    plan: list[tuple[str, list[str], Category]] = [
        ("hard", ["ambiguous"], "billing"),
        ("hard", ["ambiguous"], "technical"),
        ("hard", ["ambiguous"], "account"),
        ("easy", ["short"], "billing"),
        ("easy", ["short"], "technical"),
        ("medium", ["short"], "account"),
        ("medium", ["short"], "general"),
        ("easy", ["long"], "billing"),
        ("easy", ["long"], "technical"),
        ("easy", ["long"], "account"),
    ]
    examples = [
        golden(f"gold_{index:04d}", difficulty=difficulty, slices=tags, expected=category)
        for index, (difficulty, tags, category) in enumerate(plan, start=1)
    ]
    hypotheses, _ = collapse_identical(pre_registered_slices(examples))
    merged = [item for item in hypotheses if len(item.names) > 1]
    assert len(merged) == 1
    assert set(merged[0].names) == {"difficulty:hard", "slice:ambiguous"}
    assert merged[0].size == 3


def test_empty_slices_are_excluded_with_a_reason() -> None:
    """A test over zero rows is not a null result.

    Counting one would enlarge the correction family while contributing no
    information, making every real slice harder to detect.
    """
    examples = [golden("gold_0001", slices=["short"])]
    _, excluded = collapse_identical(pre_registered_slices(examples))
    names = {name for name, _ in excluded}
    assert "slice:typos" in names
    assert "slice:sarcastic" in names
    assert all("nothing to test" in reason for _, reason in excluded)


# --- correction -------------------------------------------------------------


def dataset_of(count: int, *, judged: int = 0) -> list[GoldenExample]:
    """`count` dev cases, the first `judged` of them carrying a reference."""
    return [
        golden(
            f"gold_{index:04d}",
            expected="billing",
            difficulty="easy",
            slices=["short"],
            reference_summary="A summary." if index <= judged else None,
        )
        for index in range(1, count + 1)
    ]


def test_only_tested_slices_enter_the_correction_family(store: Store) -> None:
    """An untested slice must not enlarge m.

    A placeholder p-value of 1.0 for a slice that could not be tested would
    make every real slice harder to detect - the quiet way a correction turns
    into a way of finding nothing.
    """
    examples = dataset_of(30)
    passing = {f"gold_{index:04d}": True for index in range(1, 31)}
    record_run(store, "base", category=passing)
    record_run(store, "cand", category=passing, prompt_hash="c" * 64)

    analysis = analyse_slices(store, baseline_id="base", candidate_id="cand", examples=examples)
    tested = sum(
        1
        for outcome in analysis.outcomes
        for tier in outcome.tiers
        if tier.tier == 1 and tier.tested
    )
    assert analysis.tier1_correction.m == tested
    # No case is judged, so tier 2 has no family at all - not a family of 1.0s.
    assert analysis.tier2_correction.m == 0


def test_the_two_tiers_are_corrected_separately(store: Store) -> None:
    """Tier-2 slice count must not move tier-1 q-values.

    A pass-rate change and a rubric-score change are different quantities on
    different scales. Pooling them would let the number of judged slices alter
    the significance of a category result, which is not a thing that should be
    able to happen.
    """
    examples = dataset_of(30, judged=25)
    passing = {f"gold_{index:04d}": True for index in range(1, 31)}
    judged_base = {f"gold_{index:04d}": 4.0 for index in range(1, 26)}
    judged_cand = {f"gold_{index:04d}": 5.0 for index in range(1, 26)}

    # Two pairs of runs with identical tier-1 rows. One pair recorded judged
    # scores and the other did not, so only the tier-2 family differs.
    record_run(store, "base", category=passing, summary=judged_base)
    record_run(store, "cand", category=passing, summary=judged_cand, prompt_hash="c" * 64)
    record_run(store, "base_t1", category=passing)
    record_run(store, "cand_t1", category=passing, prompt_hash="c" * 64)

    def tier1_qs(analysis: SliceAnalysis) -> list[float | None]:
        return [
            tier.q_value
            for outcome in analysis.outcomes
            for tier in outcome.tiers
            if tier.tier == 1
        ]

    without_judged = analyse_slices(
        store, baseline_id="base_t1", candidate_id="cand_t1", examples=examples
    )
    with_judged = analyse_slices(store, baseline_id="base", candidate_id="cand", examples=examples)

    assert without_judged.tier2_correction.m == 0
    assert with_judged.tier2_correction.m > 0
    assert tier1_qs(without_judged) == tier1_qs(with_judged)
    assert with_judged.tier1_correction.m == without_judged.tier1_correction.m


def test_q_values_are_never_smaller_than_their_p_values(store: Store) -> None:
    """A correction that made a result more significant would be backwards."""
    baseline = {f"gold_{index:04d}": True for index in range(1, 41)}
    candidate = dict(baseline)
    for index in range(1, 9):
        candidate[f"gold_{index:04d}"] = False

    examples = [
        golden(
            f"gold_{index:04d}",
            expected="billing" if index <= 20 else "technical",
            difficulty="easy" if index <= 20 else "hard",
            slices=["short"] if index <= 20 else ["long"],
        )
        for index in range(1, 41)
    ]
    record_run(store, "base", category=baseline)
    record_run(store, "cand", category=candidate, prompt_hash="c" * 64)

    analysis = analyse_slices(store, baseline_id="base", candidate_id="cand", examples=examples)
    for outcome in analysis.outcomes:
        for tier in outcome.tiers:
            if tier.p_value is not None and tier.q_value is not None:
                assert tier.q_value >= tier.p_value - 1e-12


# --- the loud warning -------------------------------------------------------


def test_a_small_slice_is_flagged_underpowered_and_warned_about_loudly(
    store: Store,
) -> None:
    """Below the floor the result is reported, never concluded from.

    The tests still run - an effect visible at n = 9 is worth seeing - but the
    warning has to be impossible to miss, because the failure mode is quoting
    a small slice as a finding.
    """
    examples = [
        golden(
            f"gold_{index:04d}",
            expected="billing",
            difficulty="easy",
            slices=["short"] if index > 5 else ["uninformative_subject"],
        )
        for index in range(1, 31)
    ]
    passing = {f"gold_{index:04d}": True for index in range(1, 31)}
    record_run(store, "base", category=passing)
    record_run(store, "cand", category=passing, prompt_hash="c" * 64)

    analysis = analyse_slices(store, baseline_id="base", candidate_id="cand", examples=examples)
    small = next(
        outcome
        for outcome in analysis.outcomes
        if outcome.hypothesis.name == "slice:uninformative_subject"
    )
    tier1 = small.tier(1)
    assert tier1 is not None
    assert tier1.n == 5
    assert tier1.underpowered_by_size is True
    assert tier1.tested is True

    warnings = analysis.warnings()
    assert any("UNDERPOWERED" in message for message in warnings)
    assert any("slice:uninformative_subject" in message for message in warnings)
    assert ("slice:uninformative_subject", 1, 5) in analysis.underpowered


def test_the_size_floor_is_separate_from_the_flip_floor(store: Store) -> None:
    """Two different reasons not to conclude, reported separately.

    A slice can have plenty of cases and still be unable to reach
    significance, because McNemar turns on how many cases *flip*. Folding the
    two together would hide which problem a bigger dataset would fix.
    """
    examples = [
        golden(f"gold_{index:04d}", expected="billing", difficulty="easy", slices=["short"])
        for index in range(1, 41)
    ]
    passing = {f"gold_{index:04d}": True for index in range(1, 41)}
    candidate = dict(passing)
    candidate["gold_0001"] = False
    record_run(store, "base", category=passing)
    record_run(store, "cand", category=candidate, prompt_hash="c" * 64)

    analysis = analyse_slices(store, baseline_id="base", candidate_id="cand", examples=examples)
    short = next(
        outcome for outcome in analysis.outcomes if outcome.hypothesis.name == "slice:short"
    )
    tier1 = short.tier(1)
    assert tier1 is not None
    assert tier1.n == 40
    assert tier1.underpowered_by_size is False
    assert tier1.underpowered_by_flips is True


def test_the_payload_carries_the_warnings_and_the_family_sizes(store: Store) -> None:
    """A report that dropped these would present slice q-values as findings."""
    examples = dataset_of(25)
    passing = {f"gold_{index:04d}": True for index in range(1, 26)}
    record_run(store, "base", category=passing)
    record_run(store, "cand", category=passing, prompt_hash="c" * 64)

    payload = slice_payload(
        analyse_slices(store, baseline_id="base", candidate_id="cand", examples=examples)
    )
    assert payload["fdr_alpha"] == 0.05
    assert payload["min_slice_n"] == 20
    assert "tier1" in payload["family_sizes"]
    assert payload["warnings"]
    assert payload["excluded"]
    assert all("q_value" in tier for row in payload["slices"] for tier in row["tiers"])


def test_a_single_judged_pair_is_undefined_rather_than_significant(store: Store) -> None:
    """One pair has no sampling distribution, so its p-value is not evidence.

    Every bootstrap resample of a single pair is the same point, so the
    achieved significance level comes back as 0 or 1 by construction. Left in
    the family, a slice with one judged case that moved by a point would
    report p = 0.0, survive the correction, and be published as a finding off
    one email. That is undefined rather than merely underpowered, so it is
    excluded from the family instead of being flagged inside it.
    """
    examples = [
        golden(
            f"gold_{index:04d}",
            expected="billing",
            difficulty="easy",
            slices=["uninformative_subject"] if index == 1 else ["short"],
            reference_summary="A summary.",
        )
        for index in range(1, 31)
    ]
    passing = {f"gold_{index:04d}": True for index in range(1, 31)}
    record_run(store, "base", category=passing, summary={"gold_0001": 4.0})
    record_run(
        store,
        "cand",
        category=passing,
        summary={"gold_0001": 5.0},
        prompt_hash="c" * 64,
    )

    analysis = analyse_slices(store, baseline_id="base", candidate_id="cand", examples=examples)
    lone = next(
        outcome
        for outcome in analysis.outcomes
        if outcome.hypothesis.name == "slice:uninformative_subject"
    )
    tier2 = lone.tier(2)
    assert tier2 is not None
    assert tier2.n == 1
    assert tier2.p_value is None
    assert tier2.q_value is None
    assert tier2.tested is False
    assert tier2.absent_reason is not None
    assert "no sampling distribution" in tier2.absent_reason
    # The effect is still shown - it just is not offered as a test result.
    assert tier2.effect == pytest.approx(1.0)
    # And it did not dilute anyone else's correction.
    assert analysis.tier2_correction.m == 0


def test_the_tier1_effect_unit_names_what_the_value_actually_is() -> None:
    """A units bug that had no test, and read as a hundredfold understatement.

    The label said "percentage points of pass rate" while the field carried
    `delta_pass_rate`, a proportion - so a slice that fell 33 points reported
    "-0.3333 percentage points". Everything downstream reads this string to
    decide how to render the number, and the policy compares effects in this
    tier against a noise floor measured in the same proportion, so the label
    and the threshold's unit have to be the same string.
    """
    derived = derive_thresholds({}, GRADER_CATEGORY, unit=UNIT_PASS_RATE_PROPORTION)
    assert derived.unit == UNIT_PASS_RATE_PROPORTION
    assert "percentage points" not in UNIT_PASS_RATE_PROPORTION
