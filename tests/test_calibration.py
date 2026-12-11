"""Tests for the calibration layer: labels, sections, and the report file.

The properties that matter here are about honesty rather than arithmetic - that
an absent measurement is reported as absent, that a label cannot be attached to
a summary it was not written for, and that measuring one thing does not erase
the record of another.
"""

import json
from pathlib import Path

import pytest

from regressor.calibration import (
    SECTION_ANNOTATORS,
    SECTION_JUDGE,
    SECTION_MDE,
    SECTION_NOISE_FLOOR,
    SECTION_SUMMARY_ANNOTATORS,
    STATUS_MEASURED,
    STATUS_UNMEASURED,
    CalibrationError,
    HumanLabel,
    annotator_section,
    append_human_label,
    collect_judged_summaries,
    compare_noise_floor,
    drift_payload,
    judge_section,
    load_human_labels,
    load_report,
    mde_section,
    measure_noise_floor,
    noise_floor_section,
    pending_for_labelling,
    summary_annotator_section,
    summary_fingerprint,
    utc_now_iso,
    write_section,
)
from regressor.judge import JudgeConfig
from regressor.runner import RunnerConfig, run_eval
from regressor.store import KIND_CALIBRATION, Store, connect
from tests.factories import golden, prompt_config
from tests.stubs import StubProvider, classification, verdict

SUMMARY = "Customer was charged twice for INV-4417 and asks for a refund."
REFERENCE = "Customer reports a duplicate charge on INV-4417 and wants a refund."


@pytest.fixture
def store() -> Store:
    return connect(Path(":memory:"))


def label(
    example_id: str = "gold_0001",
    *,
    summary: str = SUMMARY,
    score: int = 4,
    rubric_hash: str | None = None,
    run_id: str | None = "run_1",
    labeller_id: str = "tester",
) -> HumanLabel:
    return HumanLabel(
        example_id=example_id,
        summary_sha256=summary_fingerprint(summary),
        candidate_summary=summary,
        score=score,
        labeller_id=labeller_id,
        labelled_at=utc_now_iso(),
        run_id=run_id,
        rubric_hash=rubric_hash,
    )


# --- fingerprints and labels ------------------------------------------------


def test_the_fingerprint_ignores_only_whitespace() -> None:
    assert summary_fingerprint("a  b\n c") == summary_fingerprint("a b c")
    assert summary_fingerprint("a b c") != summary_fingerprint("a b c.")


def test_a_label_cannot_be_attached_to_a_summary_it_was_not_written_for() -> None:
    """Otherwise a label would be counted as an opinion about different text."""
    with pytest.raises(ValueError, match="never judged"):
        HumanLabel(
            example_id="gold_0001",
            summary_sha256=summary_fingerprint("one summary"),
            candidate_summary="a different summary",
            score=4,
            labeller_id="tester",
            labelled_at=utc_now_iso(),
        )


@pytest.mark.parametrize("score", [0, 6, -1])
def test_a_score_off_the_scale_is_refused(score: int) -> None:
    with pytest.raises(ValueError, match="score"):
        label(score=score)


def test_a_blank_note_is_a_typo_not_an_absent_note() -> None:
    with pytest.raises(ValueError, match="notes is empty"):
        HumanLabel(
            example_id="gold_0001",
            summary_sha256=summary_fingerprint(SUMMARY),
            candidate_summary=SUMMARY,
            score=4,
            labeller_id="tester",
            labelled_at=utc_now_iso(),
            notes="   ",
        )


def test_labels_round_trip_and_stay_sorted(tmp_path: Path) -> None:
    path = tmp_path / "human_labels.jsonl"
    append_human_label(path, label("gold_0009"))
    append_human_label(path, label("gold_0002", summary="Another summary entirely."))

    loaded = load_human_labels(path)

    assert [item.example_id for item in loaded] == ["gold_0002", "gold_0009"]


def test_a_missing_label_file_means_no_labels_yet(tmp_path: Path) -> None:
    assert load_human_labels(tmp_path / "absent.jsonl") == ()


def test_one_person_cannot_score_the_same_summary_twice(tmp_path: Path) -> None:
    """A revisit would weight that item twice and inflate that person's agreement."""
    path = tmp_path / "human_labels.jsonl"
    append_human_label(path, label(labeller_id="eugene"))

    with pytest.raises(CalibrationError, match="has already scored"):
        append_human_label(path, label(score=5, labeller_id="eugene"))


def test_a_second_person_may_score_a_summary_already_scored(tmp_path: Path) -> None:
    """Two people on one summary is the measurement, not the double-count.

    Keyed on the summary alone, as the refusal first was, a second labeller could
    not record a single score - every summary already had one - so the
    human-human baseline was unreachable by construction.
    """
    path = tmp_path / "human_labels.jsonl"
    append_human_label(path, label(score=4, labeller_id="eugene"))
    append_human_label(path, label(score=5, labeller_id="sam"))

    stored = load_human_labels(path)
    assert [(item.labeller_id, item.score) for item in stored] == [("eugene", 4), ("sam", 5)]


def test_a_corrupt_label_file_is_an_error_not_a_silent_skip(tmp_path: Path) -> None:
    path = tmp_path / "human_labels.jsonl"
    path.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(CalibrationError, match="invalid JSON"):
        load_human_labels(path)


# --- reading the judge's answers back ---------------------------------------


async def judged_run(store: Store, *, summary: str = SUMMARY, score: int = 4) -> str:
    provider = StubProvider(
        feature=[classification(category="billing", summary=summary)],
        judge=[verdict(score=score, reason="Keeps the invoice number.")],
    )
    result = await run_eval(
        [golden("gold_0001", expected="billing", reference_summary=REFERENCE)],
        prompt_config(),
        store=store,
        settings=RunnerConfig(judge=JudgeConfig()),
        client=provider.client,
    )
    return result.run_id


async def test_judged_summaries_are_read_back_out_of_the_rows(store: Store) -> None:
    run_id = await judged_run(store)

    judged = collect_judged_summaries(store, run_id)

    assert len(judged) == 1
    assert judged[0].candidate_summary == SUMMARY
    assert judged[0].summary_sha256 == summary_fingerprint(SUMMARY)
    assert judged[0].judge_score == 4.0


async def test_pending_excludes_what_is_already_labelled(store: Store) -> None:
    run_id = await judged_run(store)
    judged = collect_judged_summaries(store, run_id)

    assert len(pending_for_labelling(judged, [], "tester")) == 1
    assert pending_for_labelling(judged, [label()], "tester") == ()


async def test_pending_is_per_labeller_so_a_second_person_has_work(store: Store) -> None:
    """A second opinion on the same summaries is the human-human baseline.

    Filtered on every label regardless of who wrote it, the second labeller would
    open the command and be told there was nothing left to score - which is the
    one sitting this measurement cannot do without.
    """
    run_id = await judged_run(store)
    judged = collect_judged_summaries(store, run_id)
    first = [label(labeller_id="eugene")]

    assert pending_for_labelling(judged, first, "eugene") == ()
    assert len(pending_for_labelling(judged, first, "sam")) == 1


# --- the judge section ------------------------------------------------------


def test_the_judge_section_is_unmeasured_with_no_labels() -> None:
    payload = judge_section([], [], run_id="run_1", judge_snapshot="gpt-4o-2024-08-06")

    assert payload["status"] == STATUS_UNMEASURED
    assert payload["reason"] == "no human labels have been written yet"
    assert "regressor label" in payload["next_step"]


async def test_the_judge_section_measures_matched_summaries(store: Store) -> None:
    run_id = await judged_run(store, score=4)
    judged = collect_judged_summaries(store, run_id)

    payload = judge_section(
        judged, [label(score=4)], run_id=run_id, judge_snapshot="gpt-4o-2024-08-06"
    )

    assert payload["status"] == STATUS_MEASURED
    assert payload["matched"] == 1
    assert payload["exact"] == 1
    assert payload["mean_judge_minus_human"] == 0.0
    assert payload["agreement"]["raw_agreement"] == 1.0


async def test_the_judge_section_records_the_direction_of_the_drift(store: Store) -> None:
    """A consistent sign is a rubric problem; scatter is noise. Different fixes."""
    run_id = await judged_run(store, score=5)
    judged = collect_judged_summaries(store, run_id)

    payload = judge_section(judged, [label(score=3)], run_id=run_id, judge_snapshot="j")

    assert payload["mean_judge_minus_human"] == 2.0
    assert payload["judge_higher"] == 1
    assert payload["judge_lower"] == 0


async def test_a_label_for_another_summary_is_stale_not_evidence(store: Store) -> None:
    run_id = await judged_run(store, summary="The summary this run produced.")
    judged = collect_judged_summaries(store, run_id)

    payload = judge_section(
        judged,
        [label(summary="A summary from an older prompt.")],
        run_id=run_id,
        judge_snapshot="j",
    )

    assert payload["status"] == STATUS_UNMEASURED
    assert payload["stale_labels"] == ["gold_0001"]
    assert payload["matched"] == 0


async def test_a_label_written_under_another_rubric_is_excluded(store: Store) -> None:
    """The rubric defines the scale, so a score on the old one is not a measurement."""
    run_id = await judged_run(store)
    judged = collect_judged_summaries(store, run_id)

    payload = judge_section(
        judged,
        [label(rubric_hash="a" * 64)],
        run_id=run_id,
        judge_snapshot="j",
        rubric_hash="b" * 64,
    )

    assert payload["labels_under_a_different_rubric"] == ["gold_0001"]
    assert payload["matched"] == 0


async def test_a_label_under_the_same_rubric_counts(store: Store) -> None:
    run_id = await judged_run(store)
    judged = collect_judged_summaries(store, run_id)

    payload = judge_section(
        judged,
        [label(rubric_hash="b" * 64)],
        run_id=run_id,
        judge_snapshot="j",
        rubric_hash="b" * 64,
    )

    assert payload["matched"] == 1
    assert payload["labels_under_a_different_rubric"] == []


# --- the annotator section --------------------------------------------------


def test_an_empty_secondary_file_is_unmeasured_and_says_what_that_costs() -> None:
    payload = annotator_section([golden("gold_0001")], [])

    assert payload["status"] == STATUS_UNMEASURED
    assert "never been measured" in payload["reason"]
    assert "one annotator" in payload["consequence"]
    assert payload["next_step"] == "uv run regressor dataset add --secondary"


def test_annotator_agreement_is_measured_on_the_overlap() -> None:
    primary = [
        golden("gold_0001", expected="billing"),
        golden("gold_0002", expected="technical"),
        golden("gold_0003", expected="account"),
    ]
    secondary = [
        golden("gold_0001", expected="billing"),
        golden("gold_0002", expected="technical"),
        golden("gold_0003", expected="general"),
    ]

    payload = annotator_section(primary, secondary)

    assert payload["status"] == STATUS_MEASURED
    assert payload["overlap"] == 3
    assert payload["agreement"]["raw_agreement"] == pytest.approx(2 / 3)
    assert payload["agreement"]["weighting"] == "unweighted"


def test_a_secondary_annotation_with_no_primary_case_is_reported() -> None:
    payload = annotator_section([golden("gold_0001")], [golden("gold_0077")])

    assert payload["secondary_without_primary"] == ["gold_0077"]
    assert payload["status"] == STATUS_UNMEASURED


# --- the noise floor section ------------------------------------------------


def test_a_cached_noise_floor_is_marked_as_meaningless() -> None:
    """Replayed responses are identical, so the floor would read as exactly zero."""
    payload = noise_floor_section(
        run_ids=["r1", "r2"],
        per_grader={"category_match": [0.9, 0.9]},
        units={"category_match": "ratio"},
        cases=96,
        judged_cases=41,
        cached=True,
    )

    assert payload["cache_bypassed"] is False
    assert "meaningless" in payload["warning"]


def test_too_few_repeats_is_caveated() -> None:
    payload = noise_floor_section(
        run_ids=["r1", "r2"],
        per_grader={"category_match": [0.90, 0.88]},
        units={"category_match": "ratio"},
        cases=96,
        judged_cases=41,
        cached=False,
    )

    assert payload["status"] == STATUS_MEASURED
    assert "too few" in payload["caveat"]
    assert payload["graders"]["category_match"]["span"] == pytest.approx(0.02)


# --- measuring the noise floor ----------------------------------------------


async def test_the_noise_floor_forces_real_calls_every_repeat(store: Store) -> None:
    """The cache is off on purpose: a replayed repeat would measure nothing."""
    examples = [
        golden(f"gold_{index:04d}", body=f"Problem {index} with export.") for index in range(1, 4)
    ]
    provider = StubProvider(feature=[classification()])

    measurement = await measure_noise_floor(
        examples,
        prompt_config(),
        store=store,
        settings=RunnerConfig(judge=None, use_cache=True),
        repeats=4,
        client=provider.client,
    )

    assert len(measurement.run_ids) == 4
    assert provider.feature_calls == 12
    assert len(measurement.per_grader["category_match"]) == 4


async def test_the_noise_floor_needs_more_than_one_repeat(store: Store) -> None:
    with pytest.raises(CalibrationError, match="at least 2 repeats"):
        await measure_noise_floor(
            [golden("gold_0001")],
            prompt_config(),
            store=store,
            settings=RunnerConfig(judge=None),
            repeats=1,
            client=StubProvider(feature=[classification()]).client,
        )


async def test_an_aborted_repeat_is_excluded_from_the_floor(store: Store) -> None:
    """A partial repeat scored a different subset, so its spread is not noise."""
    examples = [
        golden(f"gold_{index:04d}", body=f"Problem {index} with export.") for index in range(1, 6)
    ]
    provider = StubProvider(feature=[classification()])

    measurement = await measure_noise_floor(
        examples,
        prompt_config(),
        store=store,
        settings=RunnerConfig(judge=None, concurrency=1, budget_usd=0.0002),
        repeats=5,
        client=provider.client,
    )

    assert measurement.aborted
    assert len(measurement.run_ids) < 5


async def test_the_floor_collects_both_tiers_in_their_own_units(store: Store) -> None:
    examples = [golden("gold_0001", reference_summary=REFERENCE)]
    provider = StubProvider(feature=[classification()], judge=[verdict(score=5)])

    measurement = await measure_noise_floor(
        examples,
        prompt_config(),
        store=store,
        settings=RunnerConfig(judge=JudgeConfig()),
        repeats=2,
        client=provider.client,
    )

    assert measurement.per_grader["category_match"] == [1.0, 1.0]
    assert measurement.per_grader["summary_quality"] == [5.0, 5.0]
    assert measurement.units["summary_quality"] == "points_1_5"
    assert measurement.units["category_match"] == "ratio"


# --- the MDE section --------------------------------------------------------


def test_the_mde_section_reports_the_tiers_separately() -> None:
    payload = mde_section(
        tier1_n=96,
        tier1_pass_rate=0.875,
        tier2_n=41,
        tier2_scores=[5.0] * 30 + [4.0] * 11,
        judge_run_sd=0.02,
    )

    assert payload["tier1_category"]["mde_pass_rate_points"] is not None
    assert payload["tier2_summary"]["mde_rubric_points"] is not None
    assert payload["tier1_category"]["min_flips_for_significance"] == 6
    # Different tests, different scales, never combined into one figure.
    assert "McNemar" in payload["tier1_category"]["test"]
    assert "bootstrap" in payload["tier2_summary"]["test"]
    assert "separately" in payload["note"]


def test_an_assumed_discordant_rate_carries_its_caveat() -> None:
    assumed = mde_section(
        tier1_n=96, tier1_pass_rate=0.875, tier2_n=0, tier2_scores=None, judge_run_sd=None
    )
    supplied = mde_section(
        tier1_n=96,
        tier1_pass_rate=0.875,
        tier2_n=0,
        tier2_scores=None,
        judge_run_sd=None,
        discordant_rate=0.1,
    )

    assert assumed["tier1_category"]["discordant_rate_caveat"] is not None
    assert supplied["tier1_category"]["discordant_rate_caveat"] is None


def test_a_tier_one_only_run_reports_no_tier_two_sensitivity() -> None:
    """A --no-judge run has nothing to say about tier 2, and says that."""
    payload = mde_section(
        tier1_n=96, tier1_pass_rate=0.875, tier2_n=0, tier2_scores=None, judge_run_sd=None
    )

    tier2 = payload["tier2_summary"]
    assert tier2["mde_rubric_points"] is None
    assert tier2["n"] == 0
    assert "no judged cases" in tier2["note"]
    # Still the same shape, so a reader finds the field and sees it is absent.
    assert set(tier2) >= {"test", "n", "paired_se", "mde_rubric_points", "assumptions"}


def test_the_tier_two_mde_says_when_judge_noise_is_not_counted() -> None:
    payload = mde_section(
        tier1_n=96,
        tier1_pass_rate=0.875,
        tier2_n=41,
        tier2_scores=[5.0, 4.0, 5.0],
        judge_run_sd=None,
    )

    assert payload["tier2_summary"]["judge_run_sd"] is None
    assert "no measured noise floor" in payload["tier2_summary"]["assumptions"]


# --- two humans on one summary ----------------------------------------------


def test_summary_agreement_is_unmeasured_with_one_labeller() -> None:
    """And it says what the absence costs, rather than reporting a zero.

    An unmeasured instrument recorded as 0.0 would present the judge as having
    no human baseline *and* look like a measurement of total disagreement.
    """
    payload = summary_annotator_section([label(labeller_id="eugene")])

    assert payload["status"] == STATUS_UNMEASURED
    assert "only one person" in payload["reason"]
    assert "below human parity" in payload["consequence"]
    assert "--labeller" in payload["next_step"]


def test_summary_agreement_pairs_two_labellers_on_the_same_text() -> None:
    labels = [
        label("gold_0001", summary="A", score=4, labeller_id="eugene"),
        label("gold_0001", summary="A", score=4, labeller_id="sam"),
        label("gold_0002", summary="B", score=5, labeller_id="eugene"),
        label("gold_0002", summary="B", score=3, labeller_id="sam"),
    ]
    payload = summary_annotator_section(labels)

    assert payload["status"] == STATUS_MEASURED
    assert payload["labellers"] == ["eugene", "sam"]
    assert payload["overlap"] == 2
    # Quadratic, matching the judge figure: a human-human number computed under
    # different weighting is not the comparison it exists to be.
    assert payload["agreement"]["weighting"] == "quadratic"


def test_summary_agreement_ignores_summaries_only_one_person_scored() -> None:
    """Agreement is only defined on what both people read."""
    labels = [
        label("gold_0001", summary="A", score=4, labeller_id="eugene"),
        label("gold_0001", summary="A", score=5, labeller_id="sam"),
        label("gold_0002", summary="B", score=1, labeller_id="eugene"),
    ]
    payload = summary_annotator_section(labels)

    assert payload["overlap"] == 1
    assert payload["labels_by_first"] == 2
    assert payload["labels_by_second"] == 1


def test_summary_agreement_excludes_a_pair_scored_under_different_rubrics() -> None:
    """The rubric defines the scale, so a cross-rubric pair measures the edit."""
    labels = [
        label("gold_0001", summary="A", score=5, labeller_id="eugene", rubric_hash="aa"),
        label("gold_0001", summary="A", score=2, labeller_id="sam", rubric_hash="bb"),
        label("gold_0002", summary="B", score=4, labeller_id="eugene", rubric_hash="aa"),
        label("gold_0002", summary="B", score=4, labeller_id="sam", rubric_hash="aa"),
    ]
    payload = summary_annotator_section(labels)

    assert payload["overlap"] == 1
    assert payload["pairs_under_different_rubrics"] == ["gold_0001"]


def test_summary_agreement_refuses_to_pick_a_pair_out_of_three() -> None:
    """Which two people a coefficient is between is not a thing to guess."""
    labels = [
        label("gold_0001", summary="A", score=4, labeller_id=name)
        for name in ("eugene", "sam", "dana")
    ]
    payload = summary_annotator_section(labels)

    assert payload["status"] == STATUS_UNMEASURED
    assert "3 people" in payload["reason"]
    assert "--labellers" in payload["next_step"]

    chosen = summary_annotator_section(labels, labellers=("eugene", "sam"))
    assert chosen["status"] == STATUS_MEASURED
    assert chosen["overlap"] == 1


# --- the report file --------------------------------------------------------


def test_sections_merge_rather_than_overwrite(tmp_path: Path) -> None:
    """The measurements cost different things; one must not erase another."""
    path = tmp_path / "calibration.json"
    write_section(path, SECTION_ANNOTATORS, {"status": STATUS_UNMEASURED})
    report = write_section(path, SECTION_JUDGE, {"status": STATUS_MEASURED})

    assert set(report["sections"]) == {SECTION_JUDGE, SECTION_ANNOTATORS}
    assert sorted(report["missing_sections"]) == sorted(
        [SECTION_SUMMARY_ANNOTATORS, SECTION_NOISE_FLOOR, SECTION_MDE]
    )
    assert load_report(path)["sections"][SECTION_ANNOTATORS]["status"] == STATUS_UNMEASURED


def test_the_report_records_what_is_still_missing(tmp_path: Path) -> None:
    path = tmp_path / "calibration.json"
    report = write_section(path, SECTION_MDE, {"status": STATUS_MEASURED})
    assert SECTION_NOISE_FLOOR in report["missing_sections"]


def test_an_unknown_section_is_refused(tmp_path: Path) -> None:
    with pytest.raises(CalibrationError, match="unknown calibration section"):
        write_section(tmp_path / "calibration.json", "vibes", {})


def test_a_corrupt_report_is_an_error_not_a_fresh_start(tmp_path: Path) -> None:
    """Starting over would silently discard measurements that cost money."""
    path = tmp_path / "calibration.json"
    path.write_text("{oops}", encoding="utf-8")
    with pytest.raises(CalibrationError, match="invalid JSON"):
        load_report(path)


def test_a_missing_report_starts_empty(tmp_path: Path) -> None:
    report = load_report(tmp_path / "absent.json")
    assert report["sections"] == {}


async def test_noise_floor_repeats_are_marked_as_calibration(store: Store) -> None:
    """So a later comparison cannot adopt one as a known-good baseline."""
    examples = [golden("gold_0001"), golden("gold_0002", body="A different problem.")]
    provider = StubProvider(feature=[classification()])

    measurement = await measure_noise_floor(
        examples,
        prompt_config(),
        store=store,
        settings=RunnerConfig(judge=None),
        repeats=2,
        client=provider.client,
    )

    for run_id in measurement.run_ids:
        record = store.fetch_run(run_id)
        assert record is not None
        assert record.kind == KIND_CALIBRATION

    config = prompt_config()
    assert store.latest_complete_run(config.content_hash, config.model_snapshot) is None


# --- noise-floor drift ------------------------------------------------------


def floor_report(
    *, mean: float, p5: float, p95: float, span: float, grader: str = "category_match"
) -> dict[str, object]:
    return {
        "sections": {
            SECTION_NOISE_FLOOR: {
                "status": STATUS_MEASURED,
                "graders": {grader: {"mean": mean, "p5": p5, "p95": p95, "span": span}},
            }
        }
    }


COMMITTED = floor_report(mean=0.86875, p5=0.85417, p95=0.875, span=0.02083)


def test_a_fresh_floor_matching_the_committed_one_is_not_drift() -> None:
    drift = compare_noise_floor(
        COMMITTED,
        per_grader={"category_match": [0.875, 0.8646, 0.8646, 0.8542]},
        units={"category_match": "ratio"},
    )[0]
    assert drift.drifted is False
    assert drift.mean_outside_band is False
    assert drift.span_wider is False


def test_a_mean_outside_the_committed_band_is_drift() -> None:
    """The band is the committed measurement's own statement about where a
    repeat should land, so a mean outside it is that record disagreeing with
    today's provider in its own terms - no invented tolerance needed.
    """
    drift = compare_noise_floor(
        COMMITTED,
        per_grader={"category_match": [0.80, 0.81, 0.80]},
        units={"category_match": "ratio"},
    )[0]
    assert drift.mean_outside_band is True
    assert drift.drifted is True


def test_a_wider_span_than_committed_is_drift_with_no_margin() -> None:
    """A span is a minimum, not an estimate.

    More repeats reach further into the tail - measured directly here when
    three repeats reported half the span ten did - so a wider span is new
    information about the floor every time.
    """
    drift = compare_noise_floor(
        COMMITTED,
        per_grader={"category_match": [0.90, 0.84, 0.87]},
        units={"category_match": "ratio"},
    )[0]
    assert drift.span_wider is True
    assert drift.mean_outside_band is False
    assert drift.drifted is True


def test_a_tighter_span_inside_the_band_is_not_drift() -> None:
    drift = compare_noise_floor(
        COMMITTED,
        per_grader={"category_match": [0.87, 0.87, 0.8646]},
        units={"category_match": "ratio"},
    )[0]
    assert drift.drifted is False


def test_no_committed_floor_is_reported_rather_than_treated_as_agreement() -> None:
    """Nothing to drift from is not the same as nothing has drifted."""
    drift = compare_noise_floor(
        {}, per_grader={"category_match": [0.87, 0.86]}, units={"category_match": "ratio"}
    )[0]
    assert drift.calibrated_mean is None
    assert drift.drifted is False
    assert drift.note is not None
    assert "nothing to drift from" in drift.note


def test_an_unmeasured_committed_section_is_not_read_for_values() -> None:
    """An `unmeasured` section carries a reason, not a number."""
    report = {"sections": {SECTION_NOISE_FLOOR: {"status": "unmeasured", "reason": "not run"}}}
    drift = compare_noise_floor(report, per_grader={"category_match": [0.87, 0.86]}, units={})[0]
    assert drift.calibrated_span is None
    assert drift.note is not None


def test_a_single_repeat_cannot_establish_a_fresh_floor() -> None:
    """One repeat has no spread, so there is nothing to compare."""
    assert compare_noise_floor(COMMITTED, per_grader={"category_match": [0.875]}, units={}) == ()


def test_the_drift_payload_is_serialisable_and_names_the_verdict() -> None:
    drifts = compare_noise_floor(
        COMMITTED,
        per_grader={"category_match": [0.80, 0.81, 0.80]},
        units={"category_match": "ratio"},
    )
    payload = drift_payload(drifts)
    assert payload["drifted"] is True
    assert payload["graders"][0]["mean_outside_band"] is True
    json.dumps(payload)
