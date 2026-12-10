"""The markdown rendering of a comparison, and the formatters every view shares.

The terminal output in `cli.py` is for a person watching a command finish;
this is for the pull request comment, where the reader has the diff on screen
and wants the verdict and the two tier rows without a click. The full page a
reviewer opens cold is `report.py`.

The number formatters are public and exported deliberately. The comment, the
HTML page and the Slack message all quote the same figures, and three private
copies of "a pass rate is a percentage to one decimal place" is how two of
them end up disagreeing about a rounding - which is a smaller version of what
`p = +1.0000` was.

Nothing here decides anything. There is no threshold, no verdict and no
arithmetic in this module; it formats what it is given. A renderer that
recomputed a figure would be a second implementation of the comparison, and
the two would diverge on the first change to either.
"""

import json
from collections.abc import Mapping
from typing import Any

# A hidden marker so a workflow can find its own previous comment and edit it
# instead of appending a new one to every push. Twenty comments on a pull
# request is how a useful signal gets muted.
COMMENT_MARKER = "<!-- regressor-comparison -->"

VERDICT_BADGE = {
    "PASS": ("✅", "pass"),
    "WARN": ("⚠️", "warn"),
    "BLOCK": ("🛑", "block"),
}


def percent(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def points(value: float | None) -> str:
    return "—" if value is None else f"{value:+.3f}"


def pp(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:+.2f}pp"


def pp_magnitude(value: float | None) -> str:
    """A proportion as percentage points, unsigned.

    A noise floor and a minimum detectable effect are widths, not directions,
    and `+2.08pp` for a floor invites the reader to look for the sign's
    meaning. Effects keep their sign through `pp`; widths do not have one.
    """
    return "—" if value is None else f"{value * 100:.2f}pp"


def judged(value: float | None) -> str:
    """A judged score, or the fact that there is not one.

    Only 41 of the 96 dev cases carry a reference summary, and a case without
    one was never judged - a property of the dataset, not of the model.
    Rendering that as `None` reads as a zero or a failure.
    """
    return "unjudged" if value is None else f"{value:.1f}/5"


def number(value: float | None, places: int, *, signed: bool = False) -> str:
    """A figure, or an em dash when it is genuinely absent.

    `None` here always means "not computed" - an untested slice, a tier with
    no pairs - never zero, so it must not render as one.

    `signed` is off by default and must be asked for. An effect needs its sign,
    because the direction is the whole finding; a p-value or a q-value is a
    probability and can never be negative, so a leading `+` on one is noise in
    a table meant to be read closely. The first version of this signed
    everything, and printed `p = +1.0000` on a real pull request.
    """
    if value is None:
        return "—"
    return f"{value:+.{places}f}" if signed else f"{value:.{places}f}"


def floor_note(exceeds: bool | None) -> str:
    """How an effect sits against the measured floor, or that it was not asked.

    `None` means this grader is not assessed against a floor - the gate reads
    `category_match` for tier 1 and `summary_quality` for tier 2 - and must not
    render as "no floor was measured", which is a different and more alarming
    claim.
    """
    if exceeds is None:
        return "not assessed"
    return "outside the measured noise floor" if exceeds else "inside the measured noise floor"


def _identity(side: Mapping[str, Any]) -> str:
    return (
        f"`{side['run_id']}` — prompt `{side['prompt_id']}` "
        f"(`{str(side['prompt_hash'])[:12]}`), model `{side['model_snapshot']}`"
    )


def markdown_diff(document: Mapping[str, Any]) -> str:
    """A pull request comment: the verdict, the tiers, and the rest folded away.

    Everything past the per-tier table goes inside `<details>`. A comment long
    enough to need scrolling is one nobody reads to the end of, and the whole
    value of posting it on the pull request is that the verdict and the two
    tier rows are visible without a click.
    """
    comparison = document["comparison"]
    verdict = str(document["verdict"])
    badge, _ = VERDICT_BADGE.get(verdict, ("", ""))
    lines: list[str] = [
        COMMENT_MARKER,
        f"## {badge} {verdict}",
        "",
        f"- **baseline** {_identity(comparison['baseline'])}",
        f"- **candidate** {_identity(comparison['candidate'])}",
        "",
        "| tier | grader | n | baseline | candidate | effect | p | vs. noise floor |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for tier in comparison["tier1"]:
        lines.append(
            f"| {tier['tier']} | `{tier['grader']}` | {tier['n_pairs']} "
            f"| {percent(tier['baseline_pass_rate'])} "
            f"| {percent(tier['candidate_pass_rate'])} "
            f"| {pp(tier['delta_pass_rate'])} ({tier['delta_cases']:+d}) "
            f"| {tier['p_value']:.4f} "
            f"| {floor_note(tier['exceeds_measured_noise_floor'])} |"
        )
    tier2 = comparison.get("tier2")
    if tier2 and tier2.get("n") is not None:
        lines.append(
            f"| {tier2['tier']} | `{tier2['grader']}` | {tier2['n']} "
            f"| {tier2['baseline_mean']:.3f} | {tier2['candidate_mean']:.3f} "
            f"| {points(tier2['mean_difference'])} pts "
            f"| {tier2['p_value']:.4f} "
            f"| {floor_note(tier2['exceeds_measured_noise_floor'])} |"
        )
    elif tier2:
        lines += ["", f"_Tier 2 not compared: {tier2.get('absent_reason')}_"]

    if tier2 and tier2.get("ci_low") is not None:
        lines += [
            "",
            f"Tier-2 95% CI on the mean difference: "
            f"[{tier2['ci_low']:+.3f}, {tier2['ci_high']:+.3f}] "
            f"over {tier2['resamples']:,} resamples.",
        ]

    reasons = document.get("reasons") or []
    if reasons:
        lines += ["", "### Why", ""]
        lines += [
            f"- **{reason['verdict']}** {reason['message']}"
            for reason in reasons
            if reason["verdict"] != "PASS"
        ]
    for held in document.get("noise_floor_held") or []:
        lines += ["", f"> **Noise floor held.** {held}"]

    lines += _markdown_details(document)
    lines += [
        "",
        "<sub>Tiers are reported separately and never combined. Thresholds come from the "
        "measured noise floor in `reports/calibration.json`; a change at or inside it cannot "
        "fail a build.</sub>",
    ]
    return "\n".join(lines) + "\n"


def _markdown_details(document: Mapping[str, Any]) -> list[str]:
    lines: list[str] = []
    slices = document.get("slices")
    if slices:
        rows: list[str] = []
        for row in slices["slices"]:
            for tier in row["tiers"]:
                flags = " ".join(
                    label
                    for label, on in (
                        ("n<20", tier["underpowered_by_size"]),
                        ("few flips", tier["underpowered_by_flips"]),
                    )
                    if on
                )
                rows.append(
                    f"| `{row['name']}` | {tier['tier']} | {tier['n']} "
                    f"| {number(tier['effect'], 4, signed=True)} "
                    f"| {number(tier['p_value'], 4)} "
                    f"| {number(tier['q_value'], 4)} | {flags} |"
                )
        lines += [
            "",
            f"<details><summary>Per slice — Benjamini-Hochberg across "
            f"{slices['family_sizes']['tier1']} tier-1 and "
            f"{slices['family_sizes']['tier2']} tier-2 hypotheses</summary>",
            "",
            "| slice | tier | n | effect | p | q | |",
            "|---|---:|---:|---:|---:|---:|---|",
            *rows,
            "",
        ]
        for warning in slices.get("warnings") or []:
            lines.append(f"- {warning}")
        lines += ["", "</details>"]

    flipped = document["comparison"].get("flipped") or []
    if flipped:
        lines += [
            "",
            f"<details><summary>{len(flipped)} changed case(s)</summary>",
            "",
        ]
        for case in flipped:
            lines += [
                f"**`{case['example_id']}`** — {case['change']}"
                + (" · **holdout**" if case["in_holdout"] else ""),
                "",
                f"- expected: `{case['expected_category']}`",
                f"- category: `{case['before']['category']}` → `{case['after']['category']}`",
                f"- judged: {case['before']['judged_score']} → {case['after']['judged_score']}",
                f"- before: {case['before']['summary']}",
                f"- after: {case['after']['summary']}",
                "",
            ]
        lines += ["</details>"]
    return lines


def diff_document(path_text: str) -> dict[str, Any]:
    """Parse a `compare --json` document from text, for rendering it later."""
    payload = json.loads(path_text)
    if not isinstance(payload, dict):
        raise TypeError(f"expected a JSON object, got {type(payload).__name__}")
    return payload
