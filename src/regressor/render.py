"""Renderings of a comparison for somewhere other than a terminal.

The terminal output in `cli.py` is for a person watching a command finish.
These two are for the places CI has to leave a result: a pull request comment
and an uploaded artifact. All three render the same document - the dict that
`regressor compare --json` emits - so none of them can disagree with another
about what happened.

Nothing here decides anything. There is no threshold, no verdict and no
arithmetic in this module; it formats what it is given. A renderer that
recomputed a figure would be a second implementation of the comparison, and
the two would diverge on the first change to either.
"""

import html
import json
from collections.abc import Mapping, Sequence
from typing import Any

# A hidden marker so a workflow can find its own previous comment and edit it
# instead of appending a new one to every push. Twenty comments on a pull
# request is how a useful signal gets muted.
COMMENT_MARKER = "<!-- regressor-comparison -->"

_VERDICT_BADGE = {
    "PASS": ("✅", "pass"),
    "WARN": ("⚠️", "warn"),
    "BLOCK": ("🛑", "block"),
}


def _percent(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def _points(value: float | None) -> str:
    return "—" if value is None else f"{value:+.3f}"


def _pp(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:+.2f}pp"


def _number(value: float | None, places: int, *, signed: bool = False) -> str:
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


def _floor_note(exceeds: bool | None) -> str:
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
    badge, _ = _VERDICT_BADGE.get(verdict, ("", ""))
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
            f"| {_percent(tier['baseline_pass_rate'])} "
            f"| {_percent(tier['candidate_pass_rate'])} "
            f"| {_pp(tier['delta_pass_rate'])} ({tier['delta_cases']:+d}) "
            f"| {tier['p_value']:.4f} "
            f"| {_floor_note(tier['exceeds_measured_noise_floor'])} |"
        )
    tier2 = comparison.get("tier2")
    if tier2 and tier2.get("n") is not None:
        lines.append(
            f"| {tier2['tier']} | `{tier2['grader']}` | {tier2['n']} "
            f"| {tier2['baseline_mean']:.3f} | {tier2['candidate_mean']:.3f} "
            f"| {_points(tier2['mean_difference'])} pts "
            f"| {tier2['p_value']:.4f} "
            f"| {_floor_note(tier2['exceeds_measured_noise_floor'])} |"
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
                    f"| {_number(tier['effect'], 4, signed=True)} "
                    f"| {_number(tier['p_value'], 4)} "
                    f"| {_number(tier['q_value'], 4)} | {flags} |"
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


_STYLE = """
:root { color-scheme: light dark; }
body { font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
       margin: 0 auto; max-width: 60rem; padding: 2rem 1.25rem; }
h1 { font-size: 1.5rem; margin-bottom: .25rem; }
h2 { font-size: 1.1rem; margin-top: 2rem; border-bottom: 1px solid #8884; padding-bottom: .3rem; }
table { border-collapse: collapse; width: 100%; margin: .75rem 0; font-size: .92rem; }
th, td { border-bottom: 1px solid #8883; padding: .4rem .55rem; text-align: left; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: .88em; }
.verdict { display: inline-block; padding: .3rem .7rem; border-radius: .4rem;
           font-weight: 700; letter-spacing: .04em; }
.pass { background: #1a7f371a; color: #1a7f37; }
.warn { background: #9a67001a; color: #9a6700; }
.block { background: #cf222e1a; color: #cf222e; }
.muted { color: #666; font-size: .88rem; }
.case { border: 1px solid #8883; border-radius: .4rem; padding: .7rem .9rem; margin: .6rem 0; }
.case.broke { border-color: #cf222e88; }
.before { color: #cf222e; }
.after { color: #1a7f37; }
blockquote { border-left: 3px solid #8884; margin: .8rem 0; padding: .2rem 0 .2rem .9rem; }
"""


def _esc(value: object) -> str:
    return html.escape(str(value), quote=False)


def html_diff(document: Mapping[str, Any]) -> str:
    """A self-contained page, for uploading as a build artifact.

    No external stylesheet, font or script: an artifact is downloaded and
    opened from a filesystem, often long after the build, and anything fetched
    over the network would render differently or not at all.
    """
    comparison = document["comparison"]
    verdict = str(document["verdict"])
    _, css_class = _VERDICT_BADGE.get(verdict, ("", "muted"))
    parts: list[str] = [
        "<!doctype html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>regressor — {_esc(verdict)} — {_esc(comparison['candidate']['run_id'])}</title>",
        f"<style>{_STYLE}</style></head><body>",
        "<h1>Regression comparison</h1>",
        f'<p><span class="verdict {css_class}">{_esc(verdict)}</span></p>',
        "<table><tr><th></th><th>baseline</th><th>candidate</th></tr>",
    ]
    for label, key in (
        ("run", "run_id"),
        ("prompt", "prompt_id"),
        ("prompt hash", "prompt_hash"),
        ("model", "model_snapshot"),
        ("judge", "judge_snapshot"),
        ("git", "git_sha"),
    ):
        left = comparison["baseline"].get(key)
        right = comparison["candidate"].get(key)
        changed = ' style="font-weight:600"' if left != right else ""
        parts.append(
            f"<tr><td>{_esc(label)}</td><td{changed}><code>{_esc(left)}</code></td>"
            f"<td{changed}><code>{_esc(right)}</code></td></tr>"
        )
    parts.append("</table>")

    parts += [
        "<h2>Per tier</h2>",
        "<table><tr><th>tier</th><th>grader</th>",
        '<th class="num">n</th><th class="num">baseline</th>',
        '<th class="num">candidate</th><th class="num">effect</th>',
        '<th class="num">p</th><th>vs. noise floor</th></tr>',
    ]
    for tier in comparison["tier1"]:
        parts.append(
            f"<tr><td>{tier['tier']}</td><td><code>{_esc(tier['grader'])}</code></td>"
            f'<td class="num">{tier["n_pairs"]}</td>'
            f'<td class="num">{_percent(tier["baseline_pass_rate"])}</td>'
            f'<td class="num">{_percent(tier["candidate_pass_rate"])}</td>'
            f'<td class="num">{_pp(tier["delta_pass_rate"])} ({tier["delta_cases"]:+d})</td>'
            f'<td class="num">{tier["p_value"]:.4f}</td>'
            f"<td>{_esc(_floor_note(tier['exceeds_measured_noise_floor']))}</td></tr>"
        )
    tier2 = comparison.get("tier2")
    if tier2 and tier2.get("n") is not None:
        parts.append(
            f"<tr><td>{tier2['tier']}</td><td><code>{_esc(tier2['grader'])}</code></td>"
            f'<td class="num">{tier2["n"]}</td>'
            f'<td class="num">{tier2["baseline_mean"]:.3f}</td>'
            f'<td class="num">{tier2["candidate_mean"]:.3f}</td>'
            f'<td class="num">{_points(tier2["mean_difference"])} pts</td>'
            f'<td class="num">{tier2["p_value"]:.4f}</td>'
            f"<td>{_esc(_floor_note(tier2['exceeds_measured_noise_floor']))}</td></tr>"
        )
    parts.append("</table>")
    if tier2 and tier2.get("ci_low") is not None:
        parts.append(
            f'<p class="muted">Tier-2 {tier2["confidence"]:.0%} CI on the mean difference: '
            f"[{tier2['ci_low']:+.3f}, {tier2['ci_high']:+.3f}] over "
            f"{tier2['resamples']:,} resamples.</p>"
        )
    elif tier2:
        parts.append(
            f'<p class="muted">Tier 2 not compared: {_esc(tier2.get("absent_reason"))}</p>'
        )

    reasons = [r for r in (document.get("reasons") or []) if r["verdict"] != "PASS"]
    if reasons:
        parts.append("<h2>Why</h2><ul>")
        parts += [
            f"<li><strong>{_esc(r['verdict'])}</strong> {_esc(r['message'])}</li>" for r in reasons
        ]
        parts.append("</ul>")
    for held in document.get("noise_floor_held") or []:
        parts.append(f"<blockquote><strong>Noise floor held.</strong> {_esc(held)}</blockquote>")

    parts += _html_slices(document)
    parts += _html_cases(comparison.get("flipped") or [])
    parts += [
        '<p class="muted">Tiers are reported separately and never combined. Thresholds come '
        "from the measured noise floor in <code>reports/calibration.json</code>; a change at "
        "or inside it cannot fail a build.</p>",
        "</body></html>",
    ]
    return "\n".join(parts) + "\n"


def _html_slices(document: Mapping[str, Any]) -> list[str]:
    slices = document.get("slices")
    if not slices:
        return []
    parts = [
        "<h2>Per slice</h2>",
        f'<p class="muted">Benjamini-Hochberg across '
        f"{slices['family_sizes']['tier1']} tier-1 and "
        f"{slices['family_sizes']['tier2']} tier-2 hypotheses.</p>",
        '<table><tr><th>slice</th><th class="num">tier</th><th class="num">n</th>'
        '<th class="num">effect</th><th class="num">p</th><th class="num">q</th><th></th></tr>',
    ]
    for row in slices["slices"]:
        for tier in row["tiers"]:
            flags = []
            if tier["underpowered_by_size"]:
                flags.append("n&lt;20")
            if tier["underpowered_by_flips"]:
                flags.append("few flips")
            effect = "—" if tier["effect"] is None else f"{tier['effect']:+.4f}"
            p_value = "—" if tier["p_value"] is None else f"{tier['p_value']:.4f}"
            q_value = "—" if tier["q_value"] is None else f"{tier['q_value']:.4f}"
            parts.append(
                f"<tr><td><code>{_esc(row['name'])}</code></td>"
                f'<td class="num">{tier["tier"]}</td><td class="num">{tier["n"]}</td>'
                f'<td class="num">{effect}</td><td class="num">{p_value}</td>'
                f'<td class="num">{q_value}</td><td>{" ".join(flags)}</td></tr>'
            )
    parts.append("</table>")
    warnings = slices.get("warnings") or []
    if warnings:
        parts.append("<ul>")
        parts += [f"<li>{_esc(warning)}</li>" for warning in warnings]
        parts.append("</ul>")
    return parts


def _html_cases(flipped: Sequence[Mapping[str, Any]]) -> list[str]:
    if not flipped:
        return ["<h2>Changed cases</h2><p>No case changed verdict or judged score.</p>"]
    parts = [f"<h2>Changed cases ({len(flipped)})</h2>"]
    for case in flipped:
        broke = " broke" if case["change"] == "tier1_broken" else ""
        holdout = " · <strong>holdout</strong>" if case["in_holdout"] else ""
        parts += [
            f'<div class="case{broke}">',
            f"<p><code>{_esc(case['example_id'])}</code> — {_esc(case['change'])}{holdout}<br>"
            f'<span class="muted">expected <code>{_esc(case["expected_category"])}</code>, '
            f"judged {_esc(case['before']['judged_score'])} → "
            f"{_esc(case['after']['judged_score'])}</span></p>",
            f'<p class="before">- <code>{_esc(case["before"]["category"])}</code> '
            f"{_esc(case['before']['summary'])}</p>",
            f'<p class="after">+ <code>{_esc(case["after"]["category"])}</code> '
            f"{_esc(case['after']['summary'])}</p>",
            "</div>",
        ]
    return parts


def diff_document(path_text: str) -> dict[str, Any]:
    """Parse a `compare --json` document from text, for rendering it later."""
    payload = json.loads(path_text)
    if not isinstance(payload, dict):
        raise TypeError(f"expected a JSON object, got {type(payload).__name__}")
    return payload
