"""Tests for the Slack alerter.

The webhook is four lines and is not what these are about. What matters is the
restraint: an alert spends attention that was committed elsewhere, so the
behaviour worth pinning down is everything that stops one being sent - a single
noisy run, a repeat of something already said, a drop inside the instrument's
own movement, a slice too small to support the claim - and the one thing that
must never happen, which is the webhook appearing in output.
"""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from regressor.alerts import (
    ACTION_FIRED,
    ACTION_HELD_INSIDE_INSTRUMENT,
    ACTION_HELD_NO_FINDING,
    ACTION_HELD_NOT_SUSTAINED,
    ACTION_HELD_PASS,
    ACTION_SUPPRESSED_DUPLICATE,
    BUCKET_INSIDE_FLOOR,
    BUCKET_LARGEST,
    BUCKET_UNMEASURED_FLOOR,
    ENV_WEBHOOK,
    SLACK_BLOCK_LIMIT,
    SLACK_SECTION_CHARS,
    AlertError,
    AlertRecord,
    append_alert_record,
    decide_alert,
    decision_payload,
    findings_from_document,
    load_alert_log,
    load_document,
    magnitude_bucket,
    post_alert,
    record_for,
    report_url,
    send_alert,
    slack_message,
    webhook_from_env,
)

# Deliberately not a real-looking Slack URL. The pre-commit hook blocks
# anything matching `hooks.slack.com/services/...`, and it is right to: a
# fixture shaped like the real thing is indistinguishable from a leak in a
# diff. `.invalid` is reserved by RFC 2606 and every transport here is mocked,
# so the host is never resolved.
WEBHOOK = "https://hooks.slack.invalid/services/T000SECRET/B000SECRET/not-a-real-token"

NOW = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)


def document(**overrides: Any) -> dict[str, Any]:
    """A comparison document of the shape `compare --json-out` writes.

    Modelled on the real WARN this gate produced on PR #1: tier 1 fell 4.17
    points over four one-directional flips, which is outside the measured
    2.08-point floor but below the six flips needed to reach significance.
    """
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
        "noise_floor_held": [],
        "policy": {},
        "comparison": {
            "baseline": {
                "run_id": "run_base",
                "prompt_id": "v1_baseline",
                "prompt_hash": "a" * 64,
                "model_snapshot": "gpt-4o-mini-2024-07-18",
                "judge_snapshot": "gpt-4o-2024-08-06",
                "git_sha": "deadbeef",
            },
            "candidate": {
                "run_id": "run_cand",
                "prompt_id": "v2_tighter",
                "prompt_hash": "c" * 64,
                "model_snapshot": "gpt-4o-mini-2024-07-18",
                "judge_snapshot": "gpt-4o-2024-08-06",
                "git_sha": "cafebabe",
            },
            "alpha": 0.05,
            "power": 0.8,
            "caveats": [],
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
                    "newly_broken_ids": ["gold_0003", "gold_0031"],
                    "newly_fixed_ids": [],
                    "remeasured_mde": None,
                    "exceeds_measured_noise_floor": True,
                },
                {
                    "grader": "parse_valid",
                    "tier": 1,
                    "n_pairs": 96,
                    "test": "exact binomial",
                    "both_pass": 90,
                    "newly_broken": 3,
                    "newly_fixed": 0,
                    "both_fail": 3,
                    "baseline_pass_rate": 0.97,
                    "candidate_pass_rate": 0.94,
                    "delta_pass_rate": -0.03,
                    "delta_cases": -3,
                    "p_value": 0.25,
                    "discordant_rate": 0.03,
                    "odds_ratio": None,
                    "underpowered": True,
                    "min_flips_for_significance": 6,
                    "newly_broken_ids": [],
                    "newly_fixed_ids": [],
                    "remeasured_mde": None,
                    "exceeds_measured_noise_floor": None,
                },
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
                "largest_drops": [{"example_id": "gold_0018", "delta": -1.0}],
                "exceeds_measured_noise_floor": False,
            },
            "thresholds": {
                "tier1_noise_span": 0.0208,
                "tier1_stored_mde": 0.132,
                "tier2_noise_span": 0.122,
                "tier2_stored_mde": 0.314,
                "absent": [],
            },
            "flipped": [
                {
                    "example_id": "gold_0003",
                    "change": "tier1_broken",
                    "expected_category": "billing",
                    "acceptable_categories": ["billing"],
                    "input_excerpt": "Subject: charged twice <again> & still waiting",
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
                },
                {
                    "example_id": "gold_0031",
                    "change": "tier1_broken",
                    "expected_category": "account",
                    "acceptable_categories": ["account", "technical"],
                    "input_excerpt": "Cannot sign in since the email change.",
                    "before": {
                        "category": "account",
                        "summary": "Locked out after changing email.",
                        "judged_score": 4.0,
                        "judge_reason": "covers the ask",
                    },
                    "after": {
                        "category": "general",
                        "summary": "Cannot log in.",
                        "judged_score": 3.0,
                        "judge_reason": "drops the cause",
                    },
                    "in_holdout": True,
                },
                {
                    "example_id": "gold_0018",
                    "change": "tier2_drop",
                    "expected_category": "technical",
                    "acceptable_categories": ["technical"],
                    "input_excerpt": "The export button 500s every time.",
                    "before": {
                        "category": "technical",
                        "summary": "Export returns a 500 on every click.",
                        "judged_score": 5.0,
                        "judge_reason": "faithful",
                    },
                    "after": {
                        "category": "technical",
                        "summary": "Something is broken.",
                        "judged_score": 3.0,
                        "judge_reason": "omits the endpoint",
                    },
                    "in_holdout": False,
                },
                {
                    "example_id": "gold_0007",
                    "change": "tier1_fixed",
                    "expected_category": "technical",
                    "acceptable_categories": ["technical"],
                    "input_excerpt": "App crashes on upload.",
                    "before": {
                        "category": "general",
                        "summary": "A complaint.",
                        "judged_score": 2.0,
                        "judge_reason": "vague",
                    },
                    "after": {
                        "category": "technical",
                        "summary": "App crashes when uploading a file.",
                        "judged_score": 5.0,
                        "judge_reason": "faithful",
                    },
                    "in_holdout": False,
                },
            ],
        },
        "slices": {
            "fdr_alpha": 0.05,
            "min_slice_n": 20,
            "family_sizes": {"tier1": 6, "tier2": 2},
            "collapsed": [],
            "excluded": [],
            "warnings": [],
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
                        }
                    ],
                },
                {
                    "name": "difficulty:hard",
                    "identical_to": ["slice:ambiguous"],
                    "cases": 12,
                    "tiers": [
                        {
                            "tier": 1,
                            "grader": "category_match",
                            "n": 12,
                            "effect": -0.25,
                            "effect_unit": "pass-rate proportion",
                            "p_value": 0.001,
                            "q_value": 0.004,
                            "underpowered_by_size": True,
                            "underpowered_by_flips": False,
                            "absent_reason": None,
                        }
                    ],
                },
                {
                    "name": "category:billing",
                    "identical_to": [],
                    "cases": 30,
                    "tiers": [
                        {
                            "tier": 1,
                            "grader": "category_match",
                            "n": 30,
                            "effect": -0.03,
                            "effect_unit": "pass-rate proportion",
                            "p_value": 0.6,
                            "q_value": 0.8,
                            "underpowered_by_size": False,
                            "underpowered_by_flips": True,
                            "absent_reason": None,
                        }
                    ],
                },
            ],
        },
    }
    return base | overrides


def fired(
    *fingerprints: str, at: datetime = NOW, run: str = "run_prev", verdict: str = "WARN"
) -> AlertRecord:
    return AlertRecord(
        at=at.isoformat(timespec="seconds"),
        candidate_run_id=run,
        baseline_run_id="run_base",
        verdict=verdict,
        action=ACTION_FIRED,
        fingerprints=fingerprints,
        reason="fired",
    )


def warned(*fingerprints: str, run: str = "run_prev") -> AlertRecord:
    return AlertRecord(
        at=NOW.isoformat(timespec="seconds"),
        candidate_run_id=run,
        baseline_run_id="run_base",
        verdict="WARN",
        action=ACTION_HELD_NOT_SUSTAINED,
        fingerprints=fingerprints,
        reason="held",
    )


# --- findings ---------------------------------------------------------------


def test_only_drops_become_findings() -> None:
    """A gain is not an interruption.

    It also must not enter the fingerprint space: a slice that improved and
    then got worse would otherwise be deduplicated against its own good news.
    """
    gained = document()
    gained["comparison"]["tier1"][0]["delta_pass_rate"] = 0.0417
    gained["comparison"]["tier2"]["mean_difference"] = 0.122
    for row in gained["slices"]["slices"]:
        row["tiers"][0]["effect"] = 0.05
    assert findings_from_document(gained) == ()


def test_parse_valid_is_not_assessed_here() -> None:
    """Its own noise floor is not in the document, so it has no yardstick.

    Bucketing it against `category_match`'s floor would be inventing a
    threshold for the one output that wakes somebody up, and a parse-rate
    collapse is an outage, which the exit-code contract reports separately.
    """
    scopes = {finding.scope for finding in findings_from_document(document())}
    assert "tier1:category_match" in scopes
    assert not any("parse_valid" in scope for scope in scopes)


def test_a_drop_inside_the_measured_floor_is_recorded_but_cannot_fire() -> None:
    """Tier 2 here fell 0.122 points against a measured span of 0.122."""
    findings = {finding.scope: finding for finding in findings_from_document(document())}
    tier2 = findings["tier2:summary_quality"]
    assert tier2.bucket == BUCKET_INSIDE_FLOOR
    assert tier2.eligible is False
    assert tier2.ineligible_reason is not None
    assert "inside the measured noise floor" in tier2.ineligible_reason


def test_an_undersized_slice_is_reported_but_never_fires() -> None:
    """The README says this dataset cannot support a finding from one."""
    findings = {finding.scope: finding for finding in findings_from_document(document())}
    small = findings["difficulty:hard:tier1"]
    assert small.q_value == 0.004
    assert small.eligible is False
    assert small.ineligible_reason is not None
    assert "size floor" in small.ineligible_reason
    # And a slice that did not survive the correction is not a finding at all.
    assert "category:billing:tier1" not in findings


def test_a_surviving_slice_carries_its_q_value() -> None:
    findings = {finding.scope: finding for finding in findings_from_document(document())}
    surviving = findings["slice:short:tier1"]
    assert surviving.q_value == 0.012
    assert surviving.eligible is True


def test_a_document_with_no_slice_analysis_still_yields_tier_findings() -> None:
    scopes = {finding.scope for finding in findings_from_document(document(slices=None))}
    assert scopes == {"tier1:category_match", "tier2:summary_quality"}


# --- magnitude buckets ------------------------------------------------------


@pytest.mark.parametrize(
    ("effect", "floor", "expected"),
    [
        (-0.0208, 0.0208, BUCKET_INSIDE_FLOOR),
        (-0.03, 0.0208, "1-2x"),
        (-0.0417, 0.0208, "2-4x"),
        (-0.0624, 0.0208, "2-4x"),
        (-0.1, 0.0208, "4-8x"),
        (-0.5, 0.0208, BUCKET_LARGEST),
        (-0.0417, None, BUCKET_UNMEASURED_FLOOR),
        (-0.0417, 0.0, BUCKET_LARGEST),
    ],
)
def test_buckets_are_multiples_of_the_measured_floor(
    effect: float, floor: float | None, expected: str
) -> None:
    assert magnitude_bucket(effect, floor) == expected


def test_a_regression_remeasured_within_a_floor_keeps_its_fingerprint() -> None:
    """The reason the bucket is coarse at all.

    Two measurements of one regression differ by up to a floor on their own, so
    a fingerprint that tracked the value would look new every run and suppress
    nothing - which is how a channel gets muted.
    """
    first = document()
    second = document()
    second["comparison"]["tier1"][0]["delta_pass_rate"] = -0.0417 - 0.0199
    assert findings_from_document(first)[0].fingerprint == (
        findings_from_document(second)[0].fingerprint
    )


# --- when to fire -----------------------------------------------------------


def test_pass_sends_nothing() -> None:
    decision = decide_alert(document(verdict="PASS"), now=NOW)
    assert decision.action == ACTION_HELD_PASS
    assert decision.should_send is False


def test_a_single_warn_never_fires() -> None:
    """The whole point. One WARN is one draw of a noisy instrument."""
    decision = decide_alert(document(), now=NOW)
    assert decision.action == ACTION_HELD_NOT_SUSTAINED
    assert "two consecutive runs" in decision.reason


def test_a_warn_fires_when_the_previous_run_warned_about_the_same_thing() -> None:
    history = [warned("tier1:category_match|drop|2-4x")]
    decision = decide_alert(document(), history, now=NOW + timedelta(hours=1))
    assert decision.action == ACTION_FIRED
    assert decision.fingerprints == ("tier1:category_match|drop|2-4x",)
    assert "sustained across two consecutive runs" in decision.reason


def test_a_warn_about_something_else_does_not_sustain_this_one() -> None:
    history = [warned("tier2:summary_quality|drop|8x+")]
    decision = decide_alert(document(), history, now=NOW + timedelta(hours=1))
    assert decision.action == ACTION_HELD_NOT_SUSTAINED
    assert "a different finding" in decision.reason


def test_a_pass_in_between_resets_the_streak() -> None:
    history = [
        warned("tier1:category_match|drop|2-4x", run="run_a"),
        AlertRecord(
            at=NOW.isoformat(timespec="seconds"),
            candidate_run_id="run_b",
            baseline_run_id="run_base",
            verdict="PASS",
            action=ACTION_HELD_PASS,
            fingerprints=(),
            reason="pass",
        ),
    ]
    decision = decide_alert(document(), history, now=NOW + timedelta(hours=1))
    assert decision.action == ACTION_HELD_NOT_SUSTAINED
    assert "was PASS" in decision.reason


def test_re_running_the_alerter_on_one_document_does_not_manufacture_a_streak() -> None:
    """Two evaluations of the same run are one run.

    Without the run-id test, `regressor alert` twice in a row would satisfy the
    two-consecutive-runs rule by itself - turning the evidence the rule asks
    for into a side effect of typing the command again.
    """
    history = [warned("tier1:category_match|drop|2-4x", run="run_cand")]
    decision = decide_alert(document(), history, now=NOW + timedelta(hours=1))
    assert decision.action == ACTION_HELD_NOT_SUSTAINED
    assert "no earlier run is recorded" in decision.reason


def test_block_fires_on_the_first_run() -> None:
    """BLOCK needs no second opinion.

    The policy has already certified the drop as outside the measured floor and
    distinguishable from zero. An alerter that asked for a repeat would mean the
    gate and the alert disagreed about whether the build should have failed.
    """
    decision = decide_alert(document(verdict="BLOCK"), now=NOW)
    assert decision.action == ACTION_FIRED
    assert "the gate failed the build" in decision.reason


def test_a_warn_with_nothing_outside_the_instrument_is_held_even_when_sustained() -> None:
    quiet = document()
    quiet["comparison"]["tier1"][0]["delta_pass_rate"] = -0.0104
    quiet["slices"] = None
    history = [warned("tier1:category_match|drop|inside_floor")]
    decision = decide_alert(quiet, history, now=NOW + timedelta(hours=1))
    assert decision.action == ACTION_HELD_INSIDE_INSTRUMENT
    assert "no finding is distinguishable from the instrument" in decision.reason


def test_a_warn_from_a_caveat_alone_sends_nothing() -> None:
    """ "Statistically confirmed" excludes a verdict that rests on a caveat.

    A changed rubric or a widened dataset warns because the comparison is hard
    to read, not because quality fell, and there is no effect to fingerprint.
    """
    flat = document()
    flat["comparison"]["tier1"][0]["delta_pass_rate"] = 0.0
    flat["comparison"]["tier2"]["mean_difference"] = 0.0
    flat["slices"] = None
    flat["reasons"] = [
        {"code": "rubric_changed", "verdict": "WARN", "tier": None, "message": "rubric changed"}
    ]
    decision = decide_alert(flat, now=NOW)
    assert decision.action == ACTION_HELD_NO_FINDING
    assert decision.should_send is False
    assert "not from evidence that quality fell" in decision.reason


# --- deduplication ----------------------------------------------------------


def test_the_same_finding_inside_the_window_is_suppressed() -> None:
    history = [
        warned("tier1:category_match|drop|2-4x", run="run_a"),
        fired("tier1:category_match|drop|2-4x", run="run_b"),
    ]
    decision = decide_alert(document(), history, now=NOW + timedelta(hours=3))
    assert decision.action == ACTION_SUPPRESSED_DUPLICATE
    assert decision.suppressed_by is not None
    assert decision.suppressed_until is not None
    assert "suppression window has not expired" in decision.reason


def test_the_same_finding_after_the_window_fires_again() -> None:
    history = [
        warned("tier1:category_match|drop|2-4x", run="run_a"),
        fired("tier1:category_match|drop|2-4x", run="run_b"),
    ]
    decision = decide_alert(document(), history, now=NOW + timedelta(hours=25))
    assert decision.action == ACTION_FIRED


def test_a_shrinking_window_is_respected() -> None:
    history = [
        warned("tier1:category_match|drop|2-4x", run="run_a"),
        fired("tier1:category_match|drop|2-4x", run="run_b"),
    ]
    decision = decide_alert(document(), history, now=NOW + timedelta(hours=3), window_hours=1.0)
    assert decision.action == ACTION_FIRED


def test_a_regression_that_grew_past_its_bucket_fires_again() -> None:
    """Dedupe must not silence a regression getting worse."""
    history = [
        warned("tier1:category_match|drop|2-4x", run="run_a"),
        fired("tier1:category_match|drop|2-4x", run="run_b"),
    ]
    worse = document(verdict="BLOCK")
    worse["comparison"]["tier1"][0]["delta_pass_rate"] = -0.12
    decision = decide_alert(worse, history, now=NOW + timedelta(hours=1))
    assert decision.action == ACTION_FIRED
    assert "tier1:category_match|drop|4-8x" in decision.new_fingerprints


def test_one_new_finding_among_suppressed_ones_still_fires() -> None:
    history = [fired("tier1:category_match|drop|2-4x", run="run_b", verdict="BLOCK")]
    decision = decide_alert(document(verdict="BLOCK"), history, now=NOW + timedelta(hours=1))
    assert decision.action == ACTION_FIRED
    # The tier-1 finding is old news; the slice is not.
    assert decision.new_fingerprints == ("slice:short:tier1|drop|4-8x",)


def test_a_held_evaluation_does_not_suppress_a_later_alert() -> None:
    """Only a delivered alert deduplicates. Nobody read the held one."""
    history = [
        warned("tier1:category_match|drop|2-4x", run="run_a"),
        warned("tier1:category_match|drop|2-4x", run="run_b"),
    ]
    decision = decide_alert(document(), history, now=NOW + timedelta(hours=1))
    assert decision.action == ACTION_FIRED


# --- the log ----------------------------------------------------------------


def test_the_log_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "alerts.jsonl"
    first = fired("a|drop|1-2x", run="run_a")
    second = warned("b|drop|2-4x", run="run_b")
    append_alert_record(path, first)
    append_alert_record(path, second)
    assert load_alert_log(path) == (first, second)


def test_a_missing_log_is_not_an_error(tmp_path: Path) -> None:
    """The first ever evaluation has no history, and that is the normal state."""
    assert load_alert_log(tmp_path / "nope.jsonl") == ()


def test_a_malformed_log_line_is_refused(tmp_path: Path) -> None:
    """Loudly, rather than by skipping it.

    This file is read to decide whether to wake somebody. A reader that
    silently dropped a line it did not understand would be deciding on state
    that is not what it looks like.
    """
    path = tmp_path / "alerts.jsonl"
    append_alert_record(path, fired("a|drop|1-2x"))
    with path.open("a", encoding="utf-8") as handle:
        handle.write("{not json}\n")
    with pytest.raises(AlertError, match="invalid JSON"):
        load_alert_log(path)


def test_every_evaluation_is_recorded_with_its_fingerprints() -> None:
    """Including the ones that sent nothing: that is what the streak reads."""
    decision = decide_alert(document(), now=NOW)
    record = record_for(document(), decision, at=NOW.isoformat(timespec="seconds"))
    assert record.action == ACTION_HELD_NOT_SUSTAINED
    assert record.candidate_run_id == "run_cand"
    assert record.fingerprints
    assert "tier1:category_match|drop|2-4x" in record.fingerprints


def test_the_log_is_one_json_object_per_line(tmp_path: Path) -> None:
    path = tmp_path / "alerts.jsonl"
    append_alert_record(path, fired("a|drop|1-2x"))
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert sorted(json.loads(lines[0])) == [
        "action",
        "at",
        "baseline_run_id",
        "candidate_run_id",
        "fingerprints",
        "reason",
        "verdict",
    ]


# --- the message ------------------------------------------------------------


def block_text(message: dict[str, Any]) -> str:
    parts: list[str] = []
    for block in message["blocks"]:
        if "text" in block:
            parts.append(str(block["text"]["text"]))
        for element in block.get("elements", ()):
            parts.append(str(element["text"]))
    return "\n".join(parts)


def sustained() -> Any:
    history = [warned("tier1:category_match|drop|2-4x")]
    return decide_alert(document(), history, now=NOW + timedelta(hours=1))


def test_the_message_states_the_verdict_and_both_tiers_with_uncertainty() -> None:
    text = block_text(slack_message(document(), sustained()))
    assert "WARN · regression detector" in text
    assert "87.5% → 83.3%" in text
    assert "-4.17pp" in text and "(-4 cases)" in text
    assert "b=4 broken / c=0 fixed" in text
    assert "p=0.1250" in text
    # Tier 2 in its own units, with the interval beside the effect.
    assert "-0.122 pts" in text
    assert "95% CI [-0.244, -0.010]" in text


def test_the_message_names_the_floor_each_effect_is_read_against() -> None:
    text = block_text(slack_message(document(), sustained()))
    assert "outside the 2.08pp floor" in text
    assert "inside the 0.122-point floor" in text


def test_the_message_lists_affected_slices_with_q_values() -> None:
    text = block_text(slack_message(document(), sustained()))
    assert "slice:short:tier1" in text
    assert "q=0.0120" in text
    # The undersized slice is shown, and shown as not firing.
    assert "difficulty:hard:tier1" in text
    assert "size floor" in text


def test_the_message_carries_the_three_worst_cases_inline() -> None:
    message = slack_message(document(), sustained())
    text = block_text(message)
    assert "3 worst of 4 changed case(s)" in text
    # Breaks first, then the largest judged fall; the fix is not here.
    assert text.index("gold_0003") < text.index("gold_0018")
    assert "gold_0007" not in text
    # Each case brings its input, both outputs and the judge's reason.
    assert "The export button 500s every time." in text
    assert "Export returns a 500 on every click." in text
    assert "Something is broken." in text
    assert "omits the endpoint" in text


def test_the_message_marks_a_holdout_case() -> None:
    assert "*holdout*" in block_text(slack_message(document(), sustained()))


def test_slack_markup_in_an_email_is_escaped() -> None:
    """`<` opens a link in mrkdwn and would eat the rest of the line."""
    text = block_text(slack_message(document(), sustained()))
    assert "&lt;again&gt;" in text
    assert "&amp; still waiting" in text


def test_the_message_has_a_notification_fallback() -> None:
    """Without `text`, an alert arrives as "this content can't be displayed"."""
    message = slack_message(document(), sustained())
    assert message["text"].startswith("WARN: category pass rate")
    assert "run_cand" in message["text"]


def test_the_message_links_to_the_full_report() -> None:
    text = block_text(slack_message(document(), sustained(), url="https://example/run/1"))
    assert "<https://example/run/1|full report>" in text
    without = block_text(slack_message(document(), sustained()))
    assert "full report in the build artifacts" in without


def test_the_message_says_when_the_next_repeat_would_be_allowed() -> None:
    text = block_text(slack_message(document(), sustained()))
    assert "suppressed until" in text


def test_the_message_fits_inside_slack_limits() -> None:
    message = slack_message(document(), sustained())
    assert len(message["blocks"]) <= SLACK_BLOCK_LIMIT
    for block in message["blocks"]:
        if "text" in block:
            assert len(block["text"]["text"]) <= SLACK_SECTION_CHARS


def test_a_long_email_is_truncated_rather_than_dropped() -> None:
    long = document()
    long["comparison"]["flipped"][0]["input_excerpt"] = "word " * 400
    text = block_text(slack_message(long, sustained()))
    assert "…" in text
    assert len(text) < 6000


def test_report_url_falls_back_to_the_workflow_run() -> None:
    assert (
        report_url(
            None,
            {
                "GITHUB_SERVER_URL": "https://github.com",
                "GITHUB_REPOSITORY": "eugene/regression-detector",
                "GITHUB_RUN_ID": "42",
            },
        )
        == "https://github.com/eugene/regression-detector/actions/runs/42"
    )
    assert report_url(None, {}) is None
    assert report_url("https://explicit", {"GITHUB_RUN_ID": "42"}) == "https://explicit"


# --- the webhook is a credential --------------------------------------------


def test_the_webhook_is_read_from_the_environment_only() -> None:
    assert webhook_from_env({ENV_WEBHOOK: WEBHOOK}) == WEBHOOK
    assert webhook_from_env({}) is None
    # An empty or whitespace value is not a webhook. A CI secret that was never
    # set arrives as "", and treating that as configured would turn a missing
    # secret into a connection error instead of a clear message.
    assert webhook_from_env({ENV_WEBHOOK: "   "}) is None


def test_no_command_line_flag_can_supply_the_webhook() -> None:
    """An architectural guard. A flag puts a credential in shell history.

    It also lands in a CI log's command echo and in the process table, which is
    why the only way in is the environment.
    """
    package = Path(__file__).resolve().parents[1] / "src" / "regressor"
    offenders = [
        path.name
        for path in sorted(package.glob("*.py"))
        if "--webhook" in path.read_text(encoding="utf-8")
    ]
    assert offenders == []


def test_a_rejected_alert_does_not_report_the_url() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(403, text="invalid_token")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(AlertError) as caught:
        post_alert({"text": "hi"}, webhook=WEBHOOK, client=client)
    assert "403" in str(caught.value)
    assert "invalid_token" in str(caught.value)
    assert_no_secret(caught.value)


def test_an_unreachable_webhook_does_not_report_the_url() -> None:
    """httpx puts the request URL in the string form of most of its errors."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("nodename nor servname provided", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(AlertError) as caught:
        post_alert({"text": "hi"}, webhook=WEBHOOK, client=client)
    assert_no_secret(caught.value)


def test_a_body_echoing_the_url_is_redacted() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text=f"no_service for {WEBHOOK}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(AlertError) as caught:
        post_alert({"text": "hi"}, webhook=WEBHOOK, client=client)
    assert_no_secret(caught.value)
    assert "<redacted>" in str(caught.value)


def assert_no_secret(exc: BaseException) -> None:
    """Neither the message nor the exception chain may carry the URL."""
    current: BaseException | None = exc
    while current is not None:
        assert WEBHOOK not in str(current), f"{type(current).__name__} leaked the webhook"
        assert "T000SECRET" not in str(current)
        current = current.__cause__ or current.__context__


def test_a_missing_webhook_names_the_variable_and_not_a_flag() -> None:
    with pytest.raises(AlertError) as caught:
        send_alert(document(), sustained(), environ={})
    assert ENV_WEBHOOK in str(caught.value)
    assert "--dry-run" in str(caught.value)


def test_the_payload_posted_is_the_block_kit_message() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, text="ok")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    body = send_alert(document(), sustained(), environ={ENV_WEBHOOK: WEBHOOK}, client=client)
    assert body == "ok"
    assert seen["blocks"][0]["type"] == "header"
    assert seen["text"]


def test_the_decision_payload_carries_every_finding_and_why_it_did_or_did_not_fire() -> None:
    payload = decision_payload(decide_alert(document(), now=NOW))
    assert payload["would_send"] is False
    scopes = {finding["scope"]: finding for finding in payload["findings"]}
    assert scopes["tier2:summary_quality"]["eligible_to_fire"] is False
    assert scopes["tier1:category_match"]["magnitude_bucket"] == "2-4x"
    assert scopes["tier1:category_match"]["measured_noise_floor"] == 0.0208


# --- the document -----------------------------------------------------------


def test_the_document_must_be_a_comparison(tmp_path: Path) -> None:
    path = tmp_path / "doc.json"
    path.write_text(json.dumps({"hello": "world"}), encoding="utf-8")
    with pytest.raises(AlertError, match="not a comparison document"):
        load_document(path)


def test_a_missing_document_names_the_command_that_writes_one(tmp_path: Path) -> None:
    with pytest.raises(AlertError, match="--json-out"):
        load_document(tmp_path / "nope.json")


def test_effects_are_rendered_in_the_unit_a_person_reads() -> None:
    """`-0.0417` is not how anybody reads four cases in ninety-six."""
    message = slack_message(document(), sustained())
    assert message["text"] == "WARN: category pass rate -4.17pp (run_cand)"
    assert "-9.09pp" in block_text(message)


def test_an_unjudged_case_does_not_print_its_score_as_none() -> None:
    """Only 41 of 96 dev cases carry a reference summary.

    A case without one was never judged, which is a property of the dataset
    rather than of the model, and `None` reads as a zero.
    """
    unjudged = document()
    for case in unjudged["comparison"]["flipped"]:
        case["before"]["judged_score"] = None
        case["after"]["judged_score"] = None
    text = block_text(slack_message(unjudged, sustained()))
    assert "· None" not in text
    assert "unjudged" in text


def test_a_broad_regression_does_not_list_every_fingerprint_in_one_sentence() -> None:
    """Seven slices tripping at once is what a real broken prompt produced."""
    broad = document(verdict="BLOCK")
    broad["slices"]["slices"] = [
        {
            "name": f"category:{name}",
            "identical_to": [],
            "cases": 30,
            "tiers": [
                {
                    "tier": 1,
                    "grader": "category_match",
                    "n": 30,
                    "effect": -0.3,
                    "effect_unit": "pass-rate proportion",
                    "p_value": 0.001,
                    "q_value": 0.002,
                    "underpowered_by_size": False,
                    "underpowered_by_flips": False,
                    "absent_reason": None,
                }
            ],
        }
        for name in ("billing", "technical", "account", "general")
    ]
    decision = decide_alert(broad, now=NOW)
    assert decision.action == ACTION_FIRED
    assert "and 2 more" in decision.reason
    assert len(decision.fingerprints) == 5


def test_a_case_with_no_second_routing_does_not_repeat_its_own_label() -> None:
    """`acceptable_categories` always contains the expected label.

    Printing it whole would repeat the line above it on the 88 dataset cases
    that have no alternative routing.
    """
    text = block_text(slack_message(document(), sustained()))
    assert "expected `billing`\n" in text
    assert "(also accepted: `technical`)" in text
