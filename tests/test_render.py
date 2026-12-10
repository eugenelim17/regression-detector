"""Tests for the markdown and HTML renderings of a comparison.

These format; they do not compute. So what is worth testing is that they
format the right thing, and in particular that an absent figure stays absent:
`None` in the document means "not computed" - an untested slice, a tier with
no pairs - and rendering it as a zero would turn a gap in the evidence into a
measurement.
"""

import json
import re
from typing import Any

import pytest

from regressor.render import COMMENT_MARKER, html_diff, markdown_diff


def document(**overrides: Any) -> dict[str, Any]:
    """A comparison document of the shape `compare --json` emits."""
    base: dict[str, Any] = {
        "verdict": "BLOCK",
        "reasons": [
            {
                "code": "tier1_regression",
                "verdict": "BLOCK",
                "tier": 1,
                "message": "category pass rate dropped by 8.33pp (8 case(s))",
            },
            {"code": "dataset_changed", "verdict": "WARN", "tier": None, "message": "widened"},
        ],
        "noise_floor_held": [],
        "policy": {"tier1": {"block_drop": 0.0208}},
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
                    "both_pass": 76,
                    "newly_broken": 8,
                    "newly_fixed": 0,
                    "both_fail": 12,
                    "baseline_pass_rate": 0.875,
                    "candidate_pass_rate": 0.7917,
                    "delta_pass_rate": -0.0833,
                    "delta_cases": -8,
                    "p_value": 0.0078,
                    "discordant_rate": 0.0833,
                    "odds_ratio": None,
                    "underpowered": False,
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
                "candidate_mean": 4.1,
                "mean_difference": -0.412,
                "ci_low": -0.61,
                "ci_high": -0.21,
                "confidence": 0.95,
                "p_value": 0.0004,
                "standardised_effect": -0.65,
                "excludes_zero": True,
                "cases_worse": 9,
                "cases_better": 1,
                "largest_drops": [{"example_id": "gold_0018", "delta": -2.0}],
                "exceeds_measured_noise_floor": True,
            },
            "thresholds": {"tier1_noise_span": 0.0208, "absent": []},
            "flipped": [
                {
                    "example_id": "gold_0003",
                    "change": "tier1_broken",
                    "expected_category": "billing",
                    "acceptable_categories": ["billing"],
                    "before": {
                        "category": "billing",
                        "summary": "Wants a refund for a duplicate charge.",
                        "judged_score": 5.0,
                        "judge_reason": "faithful",
                    },
                    "after": {
                        "category": "general",
                        "summary": "Has a question.",
                        "judged_score": 2.0,
                        "judge_reason": "loses the ask",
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
                            "effect": -0.09,
                            "effect_unit": "pp",
                            "p_value": 0.02,
                            "q_value": 0.12,
                            "underpowered_by_size": False,
                            "underpowered_by_flips": False,
                            "absent_reason": None,
                        },
                        {
                            "tier": 2,
                            "grader": "summary_quality",
                            "n": 1,
                            "effect": None,
                            "effect_unit": "points",
                            "p_value": None,
                            "q_value": None,
                            "underpowered_by_size": True,
                            "underpowered_by_flips": None,
                            "absent_reason": "1 judged pair(s)",
                        },
                    ],
                }
            ],
        },
    }
    return base | overrides


# --- markdown ---------------------------------------------------------------


def test_the_comment_leads_with_the_verdict_and_carries_a_marker() -> None:
    """The marker is what lets a workflow edit its comment instead of adding one.

    Twenty comments across a branch's pushes is how a useful signal gets muted.
    """
    text = markdown_diff(document())
    assert text.startswith(COMMENT_MARKER)
    assert "## 🛑 BLOCK" in text
    # The verdict and both tier rows are above the first collapsed section, so
    # they are visible without a click.
    assert text.index("category_match") < text.index("<details>")
    assert text.index("summary_quality") < text.index("<details>")


def test_the_comment_states_both_tiers_in_their_own_units() -> None:
    text = markdown_diff(document())
    assert "-8.33pp (-8)" in text
    assert "87.5%" in text and "79.2%" in text
    assert "-0.412 pts" in text
    assert "[-0.610, -0.210]" in text
    assert "10,000 resamples" in text


def test_the_comment_folds_away_everything_after_the_tiers() -> None:
    text = markdown_diff(document())
    assert text.count("<details>") == 2
    assert "Per slice" in text
    assert "1 changed case(s)" in text
    # The per-case before/after is present, inside the fold.
    assert "Wants a refund for a duplicate charge." in text
    assert "Has a question." in text


def test_an_absent_figure_renders_as_absent_not_as_zero() -> None:
    """A slice that could not be tested must not look like a null result."""
    text = markdown_diff(document())
    slice_block = text[text.index("| slice |") :]
    row = next(line for line in slice_block.splitlines() if "| 2 |" in line)
    assert "—" in row
    assert "+0.0000" not in row
    assert "0.0000" not in row


def test_a_tier_two_that_was_not_compared_says_so() -> None:
    doc = document()
    doc["comparison"]["tier2"] = {
        "grader": "summary_quality",
        "tier": 2,
        "absent_reason": "the judge rubric changed",
    }
    text = markdown_diff(doc)
    assert "Tier 2 not compared: the judge rubric changed" in text


def test_the_noise_floor_clamp_is_quoted_when_it_fires() -> None:
    doc = document(verdict="WARN", noise_floor_held=["tier 1: a drop of 1.04pp ..."])
    text = markdown_diff(doc)
    assert "Noise floor held." in text
    assert "## ⚠️ WARN" in text


# --- html -------------------------------------------------------------------


def test_the_html_page_is_self_contained() -> None:
    """An artifact is opened from a filesystem, often long after the build.

    Anything fetched over the network would render differently or not at all.
    """
    page = html_diff(document())
    assert page.startswith("<!doctype html>")
    assert "<style>" in page
    assert "http://" not in page
    assert "https://" not in page
    assert "<script" not in page


def test_the_html_page_escapes_the_model_output() -> None:
    """Summaries are model output and go into HTML; they are not markup.

    A summary containing a tag would otherwise break the page at best and
    inject into it at worst.
    """
    doc = document()
    doc["comparison"]["flipped"][0]["after"]["summary"] = "<script>alert('x')</script> & \"quoted\""
    page = html_diff(doc)
    assert "<script>alert" not in page
    assert "&lt;script&gt;alert" in page
    assert "&amp;" in page


def test_the_html_page_carries_the_verdict_and_both_tiers() -> None:
    page = html_diff(document())
    assert 'class="verdict block"' in page
    assert "BLOCK" in page
    assert "category_match" in page
    assert "summary_quality" in page
    assert "gold_0003" in page
    assert "Benjamini-Hochberg across 12 tier-1" in page


def test_the_html_page_marks_a_changed_identity_field() -> None:
    """A reader has to see which of prompt, model, judge or rubric moved."""
    page = html_diff(document())
    rows = re.findall(r"<tr><td>(\w[\w ]*)</td><td( style=\"font-weight:600\")?>", page)
    changed = {label for label, bold in rows if bold}
    assert "prompt" in changed
    assert "prompt hash" in changed
    assert "model" not in changed


def test_both_renderings_accept_a_document_with_no_slices() -> None:
    """`--no-slices` is a supported way to run a comparison."""
    doc = document(slices=None)
    assert "Per slice" not in markdown_diff(doc)
    assert "Per slice" not in html_diff(doc)


def test_both_renderings_survive_a_round_trip_through_json() -> None:
    """CI writes the document to a file and renders it elsewhere."""
    doc = json.loads(json.dumps(document()))
    assert markdown_diff(doc)
    assert html_diff(doc)


def test_a_holdout_case_is_marked_in_both_renderings() -> None:
    doc = document()
    doc["comparison"]["flipped"][0]["in_holdout"] = True
    assert "holdout" in markdown_diff(doc)
    assert "holdout" in html_diff(doc)


@pytest.mark.parametrize("verdict", ["PASS", "WARN", "BLOCK"])
def test_every_verdict_renders(verdict: str) -> None:
    doc = document(verdict=verdict)
    assert verdict in markdown_diff(doc)
    assert verdict in html_diff(doc)


def test_a_p_value_is_never_rendered_with_a_sign() -> None:
    """A probability cannot be negative, so a leading `+` is noise.

    An effect needs its sign - the direction is the finding - and the first
    version of the markdown table signed everything, printing `p = +1.0000` on
    a real pull request. The HTML and terminal renderings had it right, which
    is the point worth remembering: a shared document stops three renderings
    disagreeing about the data, not about how they format it.
    """
    text = markdown_diff(document())
    slice_table = text[text.index("| slice |") :]
    row = next(line for line in slice_table.splitlines() if "`slice:short`" in line)
    cells = [cell.strip() for cell in row.strip("|").split("|")]
    _, _, _, effect, p_value, q_value, _ = cells
    # The effect keeps its sign.
    assert effect == "-0.0900"
    # The probabilities do not carry one.
    assert p_value == "0.0200"
    assert q_value == "0.1200"
    assert "+" not in p_value
    assert "+" not in q_value


def test_every_rendering_formats_probabilities_the_same_way() -> None:
    """The three renderings must agree on more than the numbers."""
    doc = document()
    assert "+0.0200" not in markdown_diff(doc)
    assert "+0.0200" not in html_diff(doc)
