"""Tests for the build decision.

The load-bearing test here is `test_a_drop_inside_the_noise_floor_can_never_block`,
and it is written adversarially: the policy file is set to block on any drop at
all, with significance not required, and the verdict still has to come back
WARN. That guarantee is the reason a gate built on these thresholds can be
trusted, and a guarantee that only holds for the default configuration is not
one.
"""

import json
import math
from pathlib import Path

import pytest
from scipy import stats as scipy_stats

from regressor.compare import Comparison, compare_runs
from regressor.policy import (
    VERDICT_BLOCK,
    VERDICT_PASS,
    VERDICT_WARN,
    PolicyError,
    decide,
    default_policy,
    derive_thresholds,
    load_policy,
    noise_band,
    policy_payload,
    write_policy,
)
from regressor.store import ResultRow, RunRecord, Store, connect, utc_now_iso
from tests.factories import MODEL

JUDGE = "gpt-4o-2024-08-06"
RUBRIC = "r" * 64

# The real measured calibration, so the tests exercise the numbers the project
# actually runs with rather than invented ones.
TIER1_SD = 0.007283394778959384
TIER1_SPAN = 0.02083333333333337
TIER2_SD = 0.03778520337763297
TIER2_SPAN = 0.12195121951219434


def report_with_floor(*, tier1: bool = True, tier2: bool = True) -> dict[str, object]:
    graders: dict[str, object] = {}
    if tier1:
        graders["category_match"] = {"sd": TIER1_SD, "span": TIER1_SPAN}
    if tier2:
        graders["summary_quality"] = {"sd": TIER2_SD, "span": TIER2_SPAN}
    return {"sections": {"noise_floor": {"status": "measured", "graders": graders}}}


@pytest.fixture
def store() -> Store:
    return connect(Path(":memory:"))


def seed(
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


def comparison_with(
    store: Store,
    *,
    broken: int,
    total: int = 96,
    report: dict[str, object] | None = None,
) -> Comparison:
    """A candidate that broke `broken` of `total` previously passing cases."""
    baseline = {f"gold_{index:04d}": True for index in range(1, total + 1)}
    candidate = dict(baseline)
    for index in range(1, broken + 1):
        candidate[f"gold_{index:04d}"] = False
    seed(store, "base", category=baseline)
    seed(store, "cand", category=candidate, prompt_hash="c" * 64)
    return compare_runs(
        store, baseline_id="base", candidate_id="cand", report=report or report_with_floor()
    )


# --- the derivation ---------------------------------------------------------


def test_the_noise_band_carries_the_root_two() -> None:
    """A comparison subtracts two noisy runs, so the band is sd * sqrt(2).

    Dropping the factor understates the band by 29%, which would place the
    block threshold inside the noise rather than outside it - the exact
    failure the derivation exists to prevent.
    """
    z = float(scipy_stats.norm.ppf(0.975))
    band = noise_band(sd=0.01, span=None)
    assert band is not None
    assert band == pytest.approx(z * 0.01 * math.sqrt(2))
    assert band == pytest.approx(0.02771, abs=1e-5)
    # Without the sqrt(2) it would be 0.0196, which is smaller.
    assert band > z * 0.01


def test_the_noise_band_takes_the_larger_of_model_and_observation() -> None:
    """Neither dominates: the bound is a model, the span is a fact.

    Ten repeats do not reach the tail - this dataset showed that directly when
    three repeats reported half the span ten did - so the observed span is a
    minimum rather than a maximum.
    """
    # Observed span wider than the normal bound: the span wins.
    assert noise_band(sd=0.001, span=0.5) == pytest.approx(0.5)
    # Normal bound wider than a short-tailed sample: the bound wins.
    tight = noise_band(sd=0.1, span=0.01)
    assert tight is not None
    assert tight > 0.01


def test_no_measured_floor_means_no_thresholds_at_all() -> None:
    """None is not zero. A floor of zero would license any threshold."""
    assert noise_band(sd=None, span=None) is None
    thresholds = derive_thresholds({}, "category_match", unit="pass-rate proportion")
    assert thresholds.warn_drop is None
    assert thresholds.block_drop is None
    assert thresholds.noise_floor is None
    assert thresholds.can_block is False
    assert "calibrate noise-floor" in thresholds.source


def test_the_defaults_come_from_the_measured_calibration() -> None:
    policy = default_policy(report_with_floor())
    assert policy.tier1.noise_floor == pytest.approx(TIER1_SPAN)
    assert policy.tier1.block_drop == pytest.approx(TIER1_SPAN)
    assert policy.tier2.noise_floor == pytest.approx(TIER2_SPAN)
    assert "derived from the measured noise floor" in policy.tier1.source
    assert policy.require_significance_to_block is True


# --- the invariant ----------------------------------------------------------


def test_a_drop_inside_the_noise_floor_can_never_block(store: Store, tmp_path: Path) -> None:
    """The guarantee the whole gate rests on, tested adversarially.

    One broken case in 96 is 1.04pp, inside the measured 2.08pp floor, so it
    is not distinguishable from two identical runs of the same prompt. The
    policy file here is written to be as aggressive as it can be - block on
    any drop, significance not required - and the verdict must still be WARN.
    A guarantee that held only for the default configuration would not be one.
    """
    path = tmp_path / "policy.json"
    path.write_text(
        json.dumps(
            {
                "require_significance_to_block": False,
                "tier1": {"warn_drop": 0.0, "block_drop": 0.0},
            }
        ),
        encoding="utf-8",
    )
    policy = load_policy(path, report_with_floor())
    assert policy.tier1.block_drop == 0.0
    assert policy.require_significance_to_block is False
    # The measured floor survives the override: thresholds are configurable,
    # the floor is not.
    assert policy.tier1.noise_floor == pytest.approx(TIER1_SPAN)

    decision = decide(comparison_with(store, broken=1), policy=policy)

    assert decision.verdict == VERDICT_WARN
    assert decision.exit_code == 0
    assert decision.clamped
    assert "cannot be distinguished" in decision.clamped[0]


def test_a_drop_beyond_the_floor_blocks_when_the_test_can_see_it(store: Store) -> None:
    """Eight broken cases in 96 is 8.3pp, well past the 2.08pp floor.

    Eight one-directional flips also clears the six-flip significance floor,
    so both halves of the block condition are met.
    """
    decision = decide(comparison_with(store, broken=8), policy=default_policy(report_with_floor()))
    assert decision.verdict == VERDICT_BLOCK
    assert decision.exit_code == 1
    reasons = decision.of(VERDICT_BLOCK)
    assert reasons
    assert reasons[0].code == "tier1_regression"
    assert decision.clamped == ()


def test_a_drop_beyond_the_floor_only_warns_when_the_test_cannot(store: Store) -> None:
    """Five flips is past the floor but below the six needed for significance.

    An effect the test cannot distinguish from zero is not something to fail a
    build on, and that distinction is what separates WARN from BLOCK here -
    rather than a second, larger threshold nobody measured.
    """
    decision = decide(comparison_with(store, broken=5), policy=default_policy(report_with_floor()))
    assert decision.verdict == VERDICT_WARN
    assert decision.of(VERDICT_BLOCK) == ()


def test_no_measured_floor_cannot_block_however_it_is_configured(
    store: Store, tmp_path: Path
) -> None:
    """A gate that fails builds without knowing its own noise is the failure."""
    path = tmp_path / "policy.json"
    path.write_text(
        json.dumps(
            {
                "require_significance_to_block": False,
                "tier1": {"warn_drop": 0.0, "block_drop": 0.0},
            }
        ),
        encoding="utf-8",
    )
    policy = load_policy(path, {})
    decision = decide(comparison_with(store, broken=40, report={}), policy=policy)
    assert decision.verdict == VERDICT_WARN
    assert any(reason.code == "tier1_no_threshold" for reason in decision.reasons)


def test_an_improvement_passes(store: Store) -> None:
    baseline = {f"gold_{index:04d}": index > 10 for index in range(1, 97)}
    candidate = {f"gold_{index:04d}": True for index in range(1, 97)}
    seed(store, "base", category=baseline)
    seed(store, "cand", category=candidate, prompt_hash="c" * 64)
    comparison = compare_runs(
        store, baseline_id="base", candidate_id="cand", report=report_with_floor()
    )
    decision = decide(comparison, policy=default_policy(report_with_floor()))
    assert decision.verdict == VERDICT_PASS
    assert decision.exit_code == 0


# --- tier 2 -----------------------------------------------------------------


def test_tier_two_uses_the_interval_for_significance(store: Store) -> None:
    """The CI is the bootstrap's primary inference, so it is what blocks.

    Every judged case drops a full point here: 1.0 is far outside the 0.122
    floor and the interval excludes zero, so both halves hold.
    """
    passing = {f"gold_{index:04d}": True for index in range(1, 97)}
    before = {f"gold_{index:04d}": 5.0 for index in range(1, 42)}
    after = {f"gold_{index:04d}": 4.0 for index in range(1, 42)}
    seed(store, "base", category=passing, summary=before)
    seed(store, "cand", category=passing, summary=after, prompt_hash="c" * 64)
    comparison = compare_runs(
        store, baseline_id="base", candidate_id="cand", report=report_with_floor()
    )
    decision = decide(comparison, policy=default_policy(report_with_floor()))
    assert decision.verdict == VERDICT_BLOCK
    assert any(reason.tier == 2 for reason in decision.of(VERDICT_BLOCK))


def test_a_tier_two_drop_inside_the_judge_drift_cannot_block(store: Store) -> None:
    """0.05 points is less than the judge's own 0.122-point run-to-run span."""
    passing = {f"gold_{index:04d}": True for index in range(1, 97)}
    before = {f"gold_{index:04d}": 5.0 for index in range(1, 41)}
    after = {f"gold_{index:04d}": (4.0 if index <= 2 else 5.0) for index in range(1, 41)}
    seed(store, "base", category=passing, summary=before)
    seed(store, "cand", category=passing, summary=after, prompt_hash="c" * 64)
    comparison = compare_runs(
        store, baseline_id="base", candidate_id="cand", report=report_with_floor()
    )
    decision = decide(comparison, policy=default_policy(report_with_floor()))
    assert decision.of(VERDICT_BLOCK) == ()


# --- caveats and config -----------------------------------------------------


def test_a_changed_rubric_warns_and_does_not_block(store: Store) -> None:
    """A rubric edit is a deliberate baseline reset, not a quality drop."""
    passing = {f"gold_{index:04d}": True for index in range(1, 97)}
    seed(store, "base", category=passing, summary={"gold_0001": 4.0})
    store.start_run(
        RunRecord(
            run_id="cand",
            started_at=utc_now_iso(),
            finished_at=None,
            status="running",
            prompt_id="v1_baseline",
            prompt_hash="c" * 64,
            model_snapshot=MODEL,
            judge_snapshot=JUDGE,
            dataset_hash="b" * 64,
            git_sha="deadbeef",
            samples=1,
            rubric_hash="different" + "0" * 55,
        )
    )
    store.record_results(
        [
            ResultRow(
                run_id="cand",
                example_id=example_id,
                sample_index=0,
                grader_name="category_match",
                score=1.0,
                passed=True,
                reason=None,
                raw_output="{}",
                prompt_tokens=100,
                completion_tokens=20,
                latency_ms=500.0,
                cached=False,
                created_at=utc_now_iso(),
            )
            for example_id in passing
        ]
    )
    store.finish_run("cand", "complete")
    comparison = compare_runs(
        store, baseline_id="base", candidate_id="cand", report=report_with_floor()
    )
    decision = decide(comparison, policy=default_policy(report_with_floor()))
    assert decision.verdict == VERDICT_WARN
    assert any(reason.code == "rubric_changed" for reason in decision.reasons)
    assert decision.of(VERDICT_BLOCK) == ()


def test_a_dirty_tree_does_not_warn_on_its_own() -> None:
    """Otherwise every local run warns, and the signal stops meaning anything."""
    policy = default_policy(report_with_floor())
    assert "dirty_tree" not in policy.warn_on_caveats
    assert "nothing_changed" not in policy.warn_on_caveats


def test_the_config_overrides_only_the_keys_it_names(tmp_path: Path) -> None:
    """A file written to change one tier must not reset the other."""
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"tier1": {"block_drop": 0.5}}), encoding="utf-8")
    policy = load_policy(path, report_with_floor())
    assert policy.tier1.block_drop == pytest.approx(0.5)
    assert policy.tier2.block_drop == pytest.approx(TIER2_SPAN)
    assert policy.alpha == 0.05
    assert any("tier1" in note for note in policy.overrides)


def test_a_missing_config_is_the_derived_policy(tmp_path: Path) -> None:
    """The derived defaults are the policy until somebody writes one down."""
    policy = load_policy(tmp_path / "absent.json", report_with_floor())
    assert policy.path is None
    assert policy.tier1.block_drop == pytest.approx(TIER1_SPAN)


def test_a_corrupt_or_impossible_config_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "policy.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(PolicyError, match="invalid JSON"):
        load_policy(path, report_with_floor())

    path.write_text(json.dumps({"alpha": 2.0}), encoding="utf-8")
    with pytest.raises(PolicyError, match="alpha"):
        load_policy(path, report_with_floor())

    path.write_text(json.dumps({"tier1": {"block_drop": -1.0}}), encoding="utf-8")
    with pytest.raises(PolicyError, match="negative"):
        load_policy(path, report_with_floor())

    path.write_text(json.dumps({"slice_max_verdict": "MAYBE"}), encoding="utf-8")
    with pytest.raises(PolicyError, match="slice_max_verdict"):
        load_policy(path, report_with_floor())


def test_the_written_policy_records_its_own_derivation(tmp_path: Path) -> None:
    """A committed threshold that does not say where it came from is a guess."""
    path = tmp_path / "policy.json"
    write_policy(path, default_policy(report_with_floor()))
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["tier1"]["measured_noise_floor"] == pytest.approx(TIER1_SPAN)
    assert "measured noise floor" in payload["tier1"]["source"]
    assert payload["schema_version"] == 1
    assert policy_payload(load_policy(path, report_with_floor()))["tier1"]["block_drop"] == (
        pytest.approx(TIER1_SPAN)
    )
