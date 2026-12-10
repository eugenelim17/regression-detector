"""Tests for the published HTML report.

Two things are worth testing about a page. That it says the right things in
the right order - the calibration panel above the results, because the
reliability of the instrument decides what every number below it means - and
that it is genuinely self-contained, because it is opened from a filesystem or
a static host long after the build that produced it.

The chart gets its own tests. It is the one part of this rendering that does
arithmetic, and the arithmetic is where a trend line can lie: a band drawn in
the wrong place would show a run inside the noise floor as a decline, which is
precisely the misreading the band exists to prevent.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from regressor.calibration import calibration_panel, panel_payload
from regressor.report import (
    MIN_TREND_POINTS,
    ROLE_BASELINE,
    ROLE_CANDIDATE,
    ROLE_HISTORY,
    chart_geometry,
    render_report,
    report_context,
    trend_payload,
    trend_series,
    write_report,
)
from regressor.store import KIND_CALIBRATION, KIND_EVAL, ResultRow, RunRecord, Store, connect
from tests.factories import MODEL

JUDGE = "gpt-4o-2024-08-06"
DATASET = "d" * 64


def document(**overrides: Any) -> dict[str, Any]:
    """A comparison document of the shape `compare --json-out` writes."""
    base: dict[str, Any] = {
        "verdict": "WARN",
        "reasons": [
            {
                "code": "tier1_drop",
                "verdict": "WARN",
                "tier": 1,
                "message": "category pass rate dropped by 4.17pp (4 case(s))",
            }
        ],
        "noise_floor_held": ["tier 1: a drop of 1.04pp met the block threshold but lies inside"],
        "policy": {"tier1": {"block_drop": 0.0208, "measured_noise_floor": 0.0208}},
        "comparison": {
            "baseline": {
                "run_id": "run_base",
                "started_at": "2026-11-11T02:41:28+00:00",
                "prompt_id": "v1_baseline",
                "prompt_hash": "a" * 64,
                "model_snapshot": MODEL,
                "judge_snapshot": JUDGE,
                "rubric_hash": "r" * 64,
                "dataset_hash": DATASET,
                "git_sha": "deadbeef",
            },
            "candidate": {
                "run_id": "run_cand",
                "started_at": "2026-12-10T16:31:43+00:00",
                "prompt_id": "v2_tighter",
                "prompt_hash": "c" * 64,
                "model_snapshot": MODEL,
                "judge_snapshot": JUDGE,
                "rubric_hash": "r" * 64,
                "dataset_hash": DATASET,
                "git_sha": "cafebabe",
            },
            "alpha": 0.05,
            "power": 0.8,
            "caveats": [
                {
                    "code": "dirty_tree",
                    "severity": "warns",
                    "scope": "both",
                    "message": "the baseline run was recorded from a dirty tree",
                }
            ],
            "tier1": [
                {
                    "grader": "category_match",
                    "tier": 1,
                    "n_pairs": 96,
                    "test": "exact binomial",
                    "both_pass": 80,
                    "newly_broken": 4,
                    "newly_fixed": 0,
                    "both_fail": 12,
                    "baseline_pass_rate": 0.875,
                    "candidate_pass_rate": 0.8333,
                    "delta_pass_rate": -0.0417,
                    "delta_cases": -4,
                    "p_value": 0.125,
                    "discordant_rate": 0.0417,
                    "odds_ratio": None,
                    "underpowered": True,
                    "min_flips_for_significance": 6,
                    "newly_broken_ids": ["gold_0003"],
                    "newly_fixed_ids": [],
                    "remeasured_mde": None,
                    "exceeds_measured_noise_floor": True,
                }
            ],
            "tier2": {
                "grader": "summary_quality",
                "tier": 2,
                "n": 41,
                "test": "paired bootstrap",
                "resamples": 10000,
                "baseline_mean": 4.512,
                "candidate_mean": 4.39,
                "mean_difference": -0.122,
                "ci_low": -0.244,
                "ci_high": -0.01,
                "confidence": 0.95,
                "p_value": 0.0312,
                "standardised_effect": -0.31,
                "excludes_zero": True,
                "cases_worse": 5,
                "cases_better": 1,
                "largest_drops": [],
                "exceeds_measured_noise_floor": False,
            },
            "thresholds": {
                "tier1_noise_span": 0.0208,
                "tier2_noise_span": 0.122,
                "absent": [],
            },
            "flipped": [
                {
                    "example_id": "gold_0003",
                    "change": "tier1_broken",
                    "expected_category": "billing",
                    "acceptable_categories": ["billing"],
                    "input_excerpt": "Charged twice for March, invoice INV-4417.",
                    "before": {
                        "category": "billing",
                        "summary": "Wants a refund for a duplicate charge.",
                        "judged_score": 5.0,
                        "judge_reason": "faithful and complete",
                    },
                    "after": {
                        "category": "general",
                        "summary": "Has a question.",
                        "judged_score": 2.0,
                        "judge_reason": "loses the refund ask",
                    },
                    "in_holdout": False,
                }
            ],
        },
        "slices": {
            "fdr_alpha": 0.05,
            "min_slice_n": 20,
            "family_sizes": {"tier1": 12, "tier2": 11},
            "collapsed": [],
            "excluded": [],
            "warnings": ["2 slice result(s) have fewer than 20 paired cases"],
            "slices": [
                {
                    "name": "slice:short",
                    "identical_to": [],
                    "cases": 66,
                    "tiers": [
                        {
                            "tier": 1,
                            "grader": "category_match",
                            "n": 66,
                            "effect": -0.0909,
                            "effect_unit": "pass-rate proportion",
                            "p_value": 0.004,
                            "q_value": 0.012,
                            "underpowered_by_size": False,
                            "underpowered_by_flips": False,
                            "absent_reason": None,
                        },
                        {
                            "tier": 2,
                            "grader": "summary_quality",
                            "n": 4,
                            "effect": None,
                            "effect_unit": "rubric points",
                            "p_value": None,
                            "q_value": None,
                            "underpowered_by_size": True,
                            "underpowered_by_flips": None,
                            "absent_reason": "4 judged pair(s)",
                        },
                    ],
                }
            ],
        },
        "calibration": panel_payload(calibration_panel(calibration_report())),
        "trend": trend_payload(
            [],
            centre=0.875,
            half_width=0.0208,
        ),
    }
    return base | overrides


def calibration_report() -> dict[str, Any]:
    """A measured calibration record, shaped like reports/calibration.json."""
    return {
        "sections": {
            "judge": {
                "status": "measured",
                "measured_at": "2026-12-09T16:30:36+00:00",
                "agreement": {
                    "kappa": 0.5733,
                    "weighting": "quadratic",
                    "n": 41,
                    "kappa_ci": {"low": 0.326, "high": 0.784, "confidence": 0.95},
                },
            },
            "annotators": {
                "status": "measured",
                "measured_at": "2026-12-07T02:11:32+00:00",
                "agreement": {
                    "kappa": 0.6718,
                    "weighting": "unweighted",
                    "n": 30,
                    "kappa_ci": {"low": 0.394, "high": 0.893, "confidence": 0.95},
                },
            },
            "noise_floor": {
                "status": "measured",
                "measured_at": "2026-12-09T16:08:00+00:00",
                "graders": {
                    "category_match": {"span": 0.0208, "sd": 0.0073, "repeats": 10},
                    "summary_quality": {"span": 0.122, "sd": 0.0378, "repeats": 10},
                },
            },
            "mde": {
                "status": "measured",
                "measured_at": "2026-12-09T16:08:47+00:00",
                "power": 0.8,
                "tier1_category": {
                    "mde_pass_rate_points": 0.1321,
                    "n": 96,
                    "test": "exact McNemar on discordant pairs",
                },
                "tier2_summary": {
                    "mde_rubric_points": 0.3137,
                    "n": 41,
                    "test": "paired bootstrap on the mean judged score",
                },
            },
        }
    }


# --- self-contained ---------------------------------------------------------


def test_the_page_fetches_nothing() -> None:
    """No CDN, no font, no stylesheet, no script.

    The page is opened from a filesystem or a static host long after the
    build, which is exactly when a network dependency renders differently or
    not at all.
    """
    page = render_report(document())
    assert page.startswith("<!doctype html>")
    assert "<style>" in page
    assert "http://" not in page
    assert "https://" not in page
    assert "<script" not in page
    assert "@import" not in page


def test_the_page_escapes_model_output() -> None:
    """A summary is model output, and model output is not markup."""
    doc = document()
    doc["comparison"]["flipped"][0]["after"]["summary"] = "<script>alert('x')</script> & \"quoted\""
    page = render_report(doc)
    assert "<script>alert" not in page
    assert "&lt;script&gt;alert" in page
    assert "&amp;" in page


def test_an_email_excerpt_is_escaped_too() -> None:
    doc = document()
    doc["comparison"]["flipped"][0]["input_excerpt"] = "Why was I charged <twice> & ignored?"
    page = render_report(doc)
    assert "&lt;twice&gt;" in page
    assert "<twice>" not in page


# --- the calibration panel leads --------------------------------------------


def test_the_calibration_panel_comes_before_every_result() -> None:
    """The headline is the reliability of the instrument, not the pass rate.

    A page that led with 87.5% would invite a reader to compare it with some
    other project's number, when the only honest reading of a pass rate here
    is against this dataset's own floor and its own minimum detectable effect.
    """
    page = render_report(document())
    assert page.index("Calibration") < page.index("Run metadata")
    assert page.index("Calibration") < page.index("Verdict")
    assert page.index("Calibration") < page.index("Per tier")
    assert page.index("Calibration") < page.index("87.5%")


def test_the_panel_carries_all_four_instruments_with_their_intervals() -> None:
    page = render_report(document())
    assert "Judge vs. human" in page
    assert "0.5733" in page
    assert "95% CI [0.326, 0.784]" in page
    assert "Annotator vs. annotator" in page
    assert "0.6718" in page
    # The floors and the MDEs, as widths rather than signed effects.
    assert "2.08pp" in page
    assert "13.21pp" in page
    assert "0.1220" in page
    assert "0.3137" in page


def test_an_unmeasured_instrument_says_so_and_names_the_command() -> None:
    """An absent measurement is never a zero.

    A panel that rendered "not measured" as 0.000 would present an
    uncalibrated instrument as a perfectly precise one.
    """
    report = calibration_report()
    report["sections"]["judge"] = {
        "status": "unmeasured",
        "reason": "no human labels have been written yet",
        "next_step": "uv run regressor label",
    }
    page = render_report(document(calibration=panel_payload(calibration_panel(report))))
    assert "not measured" in page
    assert "no human labels have been written yet" in page
    assert "uv run regressor label" in page
    assert "0.0000" not in page.split("Run metadata")[0]


def test_a_page_with_no_calibration_record_says_that_rather_than_omitting_it() -> None:
    page = render_report(document(calibration=[]))
    assert "No calibration record was supplied" in page


# --- metadata ---------------------------------------------------------------


def test_the_metadata_names_everything_a_delta_could_be_attributed_to() -> None:
    page = render_report(document())
    for field in ("prompt hash", "model snapshot", "judge snapshot", "dataset hash", "git sha"):
        assert field in page
    assert "a" * 64 in page
    assert DATASET in page
    assert "cafebabe" in page


def test_a_field_that_differs_between_the_runs_is_marked() -> None:
    """A reader has to see which of prompt, model, judge or rubric moved."""
    page = render_report(document())
    rows = page.split("<tr>")
    prompt_row = next(row for row in rows if ">prompt<" in row)
    model_row = next(row for row in rows if ">model snapshot<" in row)
    assert "font-weight:600" in prompt_row
    assert "font-weight:600" not in model_row


# --- results ----------------------------------------------------------------


def test_the_page_reports_both_tiers_separately_and_never_combined() -> None:
    page = render_report(document())
    assert "category_match" in page
    assert "summary_quality" in page
    assert "-4.17pp" in page
    assert "-0.122 pts" in page
    assert "95% CI on the mean difference" in page.replace("\n  ", " ")
    assert "10,000 resamples" in page


def test_the_page_carries_the_verdict_and_why() -> None:
    page = render_report(document())
    assert 'class="verdict warn"' in page
    assert "category pass rate dropped by 4.17pp" in page
    assert "Noise floor held" in page
    assert "dirty_tree" in page


def test_the_slice_table_reports_q_values_and_flags_small_slices() -> None:
    page = render_report(document())
    assert "Benjamini-Hochberg across 12 tier-1" in page
    assert "slice:short" in page
    assert "0.0120" in page
    assert "n&lt;20" in page
    # An untested slice shows an em dash rather than a zero.
    assert "—" in page


def test_the_changed_cases_carry_the_input_and_both_outputs() -> None:
    page = render_report(document())
    assert "gold_0003" in page
    assert "Charged twice for March" in page
    assert "Wants a refund for a duplicate charge." in page
    assert "Has a question." in page
    assert "loses the refund ask" in page


def test_an_unjudged_case_is_not_rendered_as_a_zero() -> None:
    doc = document()
    doc["comparison"]["flipped"][0]["before"]["judged_score"] = None
    doc["comparison"]["flipped"][0]["after"]["judged_score"] = None
    page = render_report(doc)
    assert "unjudged" in page


def test_a_document_missing_its_verdict_is_an_error() -> None:
    """Not a page with a blank badge, which would still look like a report."""
    doc = document()
    del doc["verdict"]
    with pytest.raises(KeyError):
        render_report(doc)


def test_the_page_renders_from_a_json_round_trip(tmp_path: Path) -> None:
    """CI writes the document to a file and publishes the page elsewhere."""
    doc = json.loads(json.dumps(document()))
    path = write_report(tmp_path / "out" / "report.html", doc)
    assert path.exists()
    assert path.read_text(encoding="utf-8").startswith("<!doctype html>")


# --- the trend chart --------------------------------------------------------


def chart_document(rates: list[float], **band: float) -> dict[str, Any]:
    payload = trend_payload(
        [],
        centre=band.get("centre", 0.875),
        half_width=band.get("half_width", 0.0208),
    )
    payload["points"] = [
        {
            "run_id": f"run_{index}",
            "started_at": f"2026-12-{index + 1:02d}T00:00:00+00:00",
            "prompt_id": "v1_baseline",
            "prompt_hash": "a" * 64,
            "pass_rate": rate,
            "n": 96,
            "role": ROLE_HISTORY,
        }
        for index, rate in enumerate(rates)
    ]
    payload["runs_plotted"] = len(rates)
    payload["underpowered"] = len(rates) < MIN_TREND_POINTS
    return document(trend=payload)


def test_a_higher_pass_rate_is_drawn_higher() -> None:
    """The sign of the y-axis, which is the one thing a chart cannot get wrong."""
    geometry = chart_geometry(chart_document([0.80, 0.90])["trend"])
    assert geometry is not None
    low, high = geometry["points"]
    assert high["y"] < low["y"]


def test_the_band_is_centred_on_the_baseline_and_a_run_inside_it_plots_inside() -> None:
    """The whole point of the band.

    A run one point below the baseline is inside the measured floor, and a
    plain line would invite a reader to see a decline. The band is what makes
    "indistinguishable from the baseline" visible.
    """
    geometry = chart_geometry(chart_document([0.875, 0.865, 0.70])["trend"])
    assert geometry is not None
    band = geometry["band"]
    on_baseline, inside, outside = geometry["points"]
    assert band is not None
    assert on_baseline["y"] == band["centre_y"]
    assert band["y"] <= inside["y"] <= band["y"] + band["height"]
    assert outside["y"] > band["y"] + band["height"]


def test_a_single_point_is_centred_rather_than_pinned_to_the_axis() -> None:
    geometry = chart_geometry(chart_document([0.875])["trend"])
    assert geometry is not None
    point = geometry["points"][0]
    assert geometry["plot"]["left"] < point["x"] < geometry["plot"]["right"]


def test_identical_runs_do_not_collapse_the_axis() -> None:
    """Ten repeats of one prompt with a zero band is a real input.

    A zero-height range would divide by zero or draw the line on the axis.
    """
    geometry = chart_geometry(chart_document([0.875, 0.875], half_width=0.0)["trend"])
    assert geometry is not None
    assert all(
        geometry["plot"]["top"] <= point["y"] <= geometry["plot"]["bottom"]
        for point in geometry["points"]
    )


def test_no_points_means_no_chart_rather_than_an_empty_frame() -> None:
    assert chart_geometry(trend_payload([], centre=0.875, half_width=0.02)) is None
    assert chart_geometry(None) is None
    page = render_report(document())
    assert "No run history is available" in page


def test_a_short_history_says_so_on_the_page() -> None:
    """Otherwise a confident two-point line reads as a trend.

    The run log is per-machine and gitignored, so a fresh checkout has almost
    none of it - which is a fact about the checkout, not about the prompt.
    """
    page = render_report(chart_document([0.875, 0.865]))
    assert "run log" in page
    assert f"fewer than the {MIN_TREND_POINTS}" in page


def test_the_chart_marks_the_baseline_and_the_candidate() -> None:
    doc = chart_document([0.875, 0.8333])
    doc["trend"]["points"][0]["role"] = ROLE_BASELINE
    doc["trend"]["points"][1]["role"] = ROLE_CANDIDATE
    page = render_report(doc)
    assert 'class="dot baseline"' in page
    assert 'class="dot candidate"' in page


def test_the_axis_is_scaled_to_the_data_not_to_zero_and_one() -> None:
    """A fixed 0-100% axis flattens a 2-point band into an invisible wobble.

    Telling a 2-point band from a 4-point regression is the one thing this
    chart exists to do.
    """
    geometry = chart_geometry(chart_document([0.875, 0.8333])["trend"])
    assert geometry is not None
    labels = [tick["label"] for tick in geometry["y_ticks"]]
    assert "0.0%" not in labels
    assert "100.0%" not in labels


# --- the series -------------------------------------------------------------


@pytest.fixture
def store() -> Store:
    return connect(Path(":memory:"))


def record(
    store: Store,
    run_id: str,
    *,
    passed: int,
    total: int = 4,
    kind: str = KIND_EVAL,
    status: str = "complete",
    dataset_hash: str = DATASET,
    started_at: str = "2026-12-01T00:00:00+00:00",
) -> None:
    store.start_run(
        RunRecord(
            run_id=run_id,
            started_at=started_at,
            finished_at=None,
            status="running",
            prompt_id="v1_baseline",
            prompt_hash="a" * 64,
            model_snapshot=MODEL,
            judge_snapshot=JUDGE,
            dataset_hash=dataset_hash,
            git_sha="deadbeef",
            samples=1,
            rubric_hash="r" * 64,
            kind=kind,
        )
    )
    store.record_results(
        [
            ResultRow(
                run_id=run_id,
                example_id=f"gold_{index:04d}",
                sample_index=0,
                grader_name="category_match",
                score=1.0 if index <= passed else 0.0,
                passed=index <= passed,
                reason=None,
                raw_output="{}",
                prompt_tokens=10,
                completion_tokens=2,
                latency_ms=1.0,
                cached=False,
                created_at=started_at,
            )
            for index in range(1, total + 1)
        ]
    )
    store.finish_run(run_id, status)


def test_the_series_reads_oldest_first(store: Store) -> None:
    record(store, "run_a", passed=4, started_at="2026-12-01T00:00:00+00:00")
    record(store, "run_b", passed=3, started_at="2026-12-02T00:00:00+00:00")
    series = trend_series(store)
    assert [point.run_id for point in series] == ["run_a", "run_b"]
    assert [point.pass_rate for point in series] == [1.0, 0.75]


def test_a_calibration_repeat_is_not_in_the_trend(store: Store) -> None:
    """A noise-floor repeat is a deliberate duplicate of one configuration.

    Plotting it would make the line part picture of the prompt and part
    picture of the instrument, drawn as one line.
    """
    record(store, "run_eval", passed=4)
    record(store, "run_repeat", passed=2, kind=KIND_CALIBRATION)
    assert [point.run_id for point in trend_series(store)] == ["run_eval"]


def test_an_aborted_run_is_not_in_the_trend(store: Store) -> None:
    """It graded a subset, so its pass rate is over different cases."""
    record(store, "run_ok", passed=4)
    record(store, "run_part", passed=1, status="aborted")
    assert [point.run_id for point in trend_series(store)] == ["run_ok"]


def test_a_run_over_a_different_dataset_is_not_in_the_trend(store: Store) -> None:
    """A five-case smoke run and a 96-case evaluation are different questions."""
    record(store, "run_full", passed=4)
    record(store, "run_other", passed=1, dataset_hash="z" * 64)
    series = trend_series(store, dataset_hash=DATASET)
    assert [point.run_id for point in series] == ["run_full"]


def test_the_series_tags_the_two_runs_being_compared(store: Store) -> None:
    record(store, "run_old", passed=4, started_at="2026-12-01T00:00:00+00:00")
    record(store, "run_base", passed=4, started_at="2026-12-02T00:00:00+00:00")
    record(store, "run_cand", passed=3, started_at="2026-12-03T00:00:00+00:00")
    series = trend_series(store, baseline_run_id="run_base", candidate_run_id="run_cand")
    assert [point.role for point in series] == [ROLE_HISTORY, ROLE_BASELINE, ROLE_CANDIDATE]


def test_the_series_keeps_the_most_recent_runs(store: Store) -> None:
    for index in range(6):
        record(
            store, f"run_{index}", passed=4, started_at=f"2026-12-{index + 1:02d}T00:00:00+00:00"
        )
    series = trend_series(store, limit=3)
    assert [point.run_id for point in series] == ["run_3", "run_4", "run_5"]


def test_the_band_is_absent_when_no_floor_has_been_measured() -> None:
    """None is not zero: with no floor there is no band to draw."""
    payload = trend_payload([], centre=0.875, half_width=None)
    assert payload["band"] is None
    context = report_context(chart_document([0.875, 0.86]) | {"trend": payload})
    assert context["chart"] is None
