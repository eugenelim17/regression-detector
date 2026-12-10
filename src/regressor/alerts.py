"""Slack alerting: the only output in this project that interrupts a person.

Every other rendering is pulled - a terminal someone is watching, a pull
request comment they open, an artifact they download. An alert is pushed, and
it spends attention that was already committed to something else. That makes
the bar for sending one higher than the bar for reporting, and most of this
module is about *not* sending.

The webhook itself is four lines. These are the decisions that are not.

**Fire on BLOCK, or on a WARN that two consecutive runs both produced.** A
single WARN is one draw of a noisy instrument: the measured tier-1 floor spans
2.1 points over ten repeats of an unchanged prompt, so a WARN a little outside
that is exactly what an unlucky pair of runs looks like. The cheapest available
evidence that it is not is the same finding surviving an independent repeat, so
that is what a WARN has to show before it rings. BLOCK needs no second run,
because the policy has already certified the drop as outside the measured floor
*and* distinguishable from zero - and an alerter that second-guessed that would
mean the gate and the alert disagreed about whether the build should have
failed.

**Deduplicate on identity, not on value.** The fingerprint is
(scope, direction, magnitude bucket). Scope is the thing that moved - a tier or
a named slice - direction is which way, and the magnitude is bucketed in
multiples of the measured noise floor rather than used raw. Raw would never
match: the same regression re-measured moves by up to a floor on its own, so an
exact-valued fingerprint would look new on every run and suppress nothing,
which is the failure that trains people to mute a channel. The buckets double
in width for the same reason - a regression has to actually grow before it is
allowed to interrupt again.

**Suppressions are logged, not swallowed.** `.regressor/alerts.jsonl` records
every evaluation, including the ones that sent nothing and why. "Why didn't I
get an alert?" is the question an alerter has to be able to answer about
itself, and it is also the state the two-consecutive-runs rule reads.

**The webhook URL comes from the environment and goes nowhere else.** No flag,
no config file, no field on any dataclass, no log line, and nothing raised from
here carries it - `httpx` puts the request URL in the string form of most of
its exceptions, so failures are re-raised with a message this module composed
itself and with the chain dropped.

One number here is a convention rather than a measurement, and it is worth
saying so plainly: the suppression window. Nothing in this project measures how
long a regression stays interesting, so the 24-hour default is a statement
about a working day, not about the instrument. That is exactly why it is
configurable and why every suppression it causes is written down - unlike the
thresholds in `policy.py`, it cannot be defended by pointing at a calibration.
"""

import json
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from regressor.policy import VERDICT_BLOCK, VERDICT_PASS, VERDICT_WARN
from regressor.slices import UNIT_PASS_RATE_PROPORTION

# Read from the environment, never from an argument. See the module docstring.
ENV_WEBHOOK = "SLACK_WEBHOOK_URL"

# Per-machine state, under the same gitignored directory as the run log: it is
# a record of what this checkout has already said, not a shared artifact.
ALERTS_RELPATH = Path(".regressor") / "alerts.jsonl"

# A convention, not a measurement. See the module docstring.
DEFAULT_SUPPRESSION_HOURS = 24.0

POST_TIMEOUT_SECONDS = 10.0

# What happened to one evaluation. Recorded on every run, because the absence
# of an alert is itself a decision that has to be reviewable.
ACTION_FIRED = "fired"
# Recorded when the alert was warranted and the post failed. Deliberately not
# `fired`: the dedupe below only suppresses on `fired`, so a delivery failure
# leaves the next run free to say the same thing, while the run itself is still
# in the history the two-consecutive-runs rule reads.
ACTION_DELIVERY_FAILED = "delivery_failed"
ACTION_SUPPRESSED_DUPLICATE = "suppressed_duplicate"
ACTION_HELD_NOT_SUSTAINED = "held_not_sustained"
ACTION_HELD_INSIDE_INSTRUMENT = "held_inside_instrument"
# Kept distinct from the one above, because the two are different facts about
# the comparison: "something fell, by less than this instrument can resolve"
# against "nothing fell at all, and the verdict is about how to read the
# numbers". A log that spelled both the same way would hide the difference at
# exactly the point somebody is asking why they were not told.
ACTION_HELD_NO_FINDING = "held_no_finding"
# The suppression is for ruff's hardcoded-password rule, which matches the
# literal "pass". It is the verdict this project uses for a clean build.
ACTION_HELD_PASS = "held_pass"  # noqa: S105

DIRECTION_DROP = "drop"
DIRECTION_GAIN = "gain"

# Where a finding came from, which decides how it is rendered and - for a
# slice - whether it is allowed to fire on its own.
SOURCE_TIER = "tier"
SOURCE_SLICE = "slice"

# Magnitude buckets, in multiples of the measured noise floor.
BUCKET_INSIDE_FLOOR = "inside_floor"
BUCKET_UNMEASURED_FLOOR = "unmeasured_floor"
BUCKET_LARGEST = "8x+"
_BUCKET_EDGES = (2.0, 4.0, 8.0)

# The gate assesses exactly two graders against a measured floor, and those are
# the two that can produce a finding here. `parse_valid` is deliberately not one
# of them: its own floor is not extracted into the comparison document, so
# bucketing it would mean borrowing `category_match`'s - inventing a threshold
# for the one output that wakes somebody up. A parse-rate collapse is an
# outage, which the exit-code contract already reports as infrastructure.
GRADER_TIER1 = "category_match"
GRADER_TIER2 = "summary_quality"

# How much of a case to put in the message. A Slack section tops out at 3000
# characters and a block nobody scrolls is a block nobody reads; the full text
# is in the report the alert links to.
INPUT_EXCERPT_CHARS = 240
SUMMARY_EXCERPT_CHARS = 200
JUDGE_REASON_CHARS = 200
WORST_CASES = 3

# Slack's own limits, asserted on the way out rather than discovered as a 400.
SLACK_BLOCK_LIMIT = 50
SLACK_SECTION_CHARS = 3000
SLACK_HEADER_CHARS = 150

_VERDICT_EMOJI = {VERDICT_PASS: "✅", VERDICT_WARN: "⚠️", VERDICT_BLOCK: "🛑"}

CHANGE_BROKEN = "tier1_broken"
CHANGE_SCORE_DROP = "tier2_drop"
_WORST_FIRST = {CHANGE_BROKEN: 0, CHANGE_SCORE_DROP: 1}


class AlertError(RuntimeError):
    """An alert could not be evaluated or delivered.

    Never carries the webhook URL. See the module docstring.
    """


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def default_alerts_path() -> Path:
    return Path.cwd() / ALERTS_RELPATH


def webhook_from_env(environ: Mapping[str, str] | None = None) -> str | None:
    """The webhook, or None when it is not configured.

    Takes the whole environment rather than the URL, so that no caller is in a
    position to pass one in from a flag or a file.
    """
    source = os.environ if environ is None else environ
    value = source.get(ENV_WEBHOOK, "").strip()
    return value or None


def _redact(text: str, secret: str | None) -> str:
    """Remove the webhook from a string, wherever it came from.

    Defence in depth. Nothing here is supposed to put the URL in a message in
    the first place; this is what stops a library's wording from doing it.
    """
    if not secret:
        return text
    return text.replace(secret, "<redacted>")


def _truncate(text: str | None, limit: int) -> str:
    if not text:
        return "—"
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 1].rstrip() + "…"


def _mrkdwn(text: str | None, limit: int) -> str:
    """Escape the three characters Slack's mrkdwn treats as markup.

    An email body is arbitrary text and `<` opens a link in mrkdwn, so an
    unescaped one silently eats the rest of the line - which in this message is
    a model output somebody is trying to read.
    """
    escaped = _truncate(text, limit)
    return escaped.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# --- findings ---------------------------------------------------------------


def magnitude_bucket(effect: float, floor: float | None) -> str:
    """Which multiple-of-the-noise-floor band an effect falls in.

    Coarse on purpose: this is a dedupe identity, not a threshold. Two
    re-measurements of one regression differ by up to a floor, so a band
    narrower than that would hand the same regression a new fingerprint every
    run and suppress nothing at all.
    """
    if floor is None:
        return BUCKET_UNMEASURED_FLOOR
    if floor <= 0.0:
        # Repeats that never moved give a floor of zero. The ratio is then
        # undefined rather than small, and the largest band is the honest place
        # for it: every drop is outside an instrument that showed no movement.
        return BUCKET_LARGEST
    multiple = abs(effect) / floor
    if multiple <= 1.0:
        return BUCKET_INSIDE_FLOOR
    for edge in _BUCKET_EDGES:
        if multiple < edge:
            return f"{edge / 2:.0f}-{edge:.0f}x"
    return BUCKET_LARGEST


@dataclass(frozen=True)
class Finding:
    """One thing that moved, in the form the dedupe keys on.

    `eligible` is separate from "exists". A finding that is inside the measured
    floor, or sits in a slice too small to support a claim, belongs in the
    message - it is context for the one that fired - but must not be what wakes
    somebody up.
    """

    scope: str
    label: str
    # "tier" or "slice". Explicit rather than inferred from the scope string:
    # a slice's scope is its pre-registered hypothesis name, which already
    # carries its own prefix (`slice:short`, `category:billing`), so there is
    # no spelling of it a reader could pattern-match on reliably.
    source: str
    tier: int
    direction: str
    effect: float
    effect_unit: str
    floor: float | None
    bucket: str
    n: int
    p_value: float | None
    q_value: float | None
    eligible: bool
    ineligible_reason: str | None

    @property
    def fingerprint(self) -> str:
        return f"{self.scope}|{self.direction}|{self.bucket}"


def _tier_finding(
    *,
    scope: str,
    label: str,
    tier: int,
    effect: float,
    unit: str,
    floor: float | None,
    n: int,
    p_value: float | None,
) -> Finding:
    bucket = magnitude_bucket(effect, floor)
    inside = bucket in (BUCKET_INSIDE_FLOOR, BUCKET_UNMEASURED_FLOOR)
    reason = None
    if bucket == BUCKET_INSIDE_FLOOR:
        reason = "at or inside the measured noise floor"
    elif bucket == BUCKET_UNMEASURED_FLOOR:
        reason = "no measured noise floor for this tier"
    return Finding(
        scope=scope,
        label=label,
        source=SOURCE_TIER,
        tier=tier,
        direction=DIRECTION_DROP if effect < 0 else DIRECTION_GAIN,
        effect=effect,
        effect_unit=unit,
        floor=floor,
        bucket=bucket,
        n=n,
        p_value=p_value,
        q_value=None,
        eligible=not inside,
        ineligible_reason=reason,
    )


def findings_from_document(document: Mapping[str, Any]) -> tuple[Finding, ...]:
    """Everything in one comparison that got worse, as fingerprintable findings.

    Only drops. An improvement is not an interruption, and a fingerprint space
    that included gains would let a prompt that helps one slice suppress a
    later alert about the same slice getting worse.
    """
    comparison = document.get("comparison") or {}
    thresholds = comparison.get("thresholds") or {}
    tier1_floor = _number(thresholds.get("tier1_noise_span"))
    tier2_floor = _number(thresholds.get("tier2_noise_span"))

    findings: list[Finding] = []
    for tier in comparison.get("tier1") or []:
        if tier.get("grader") != GRADER_TIER1:
            continue
        delta = _number(tier.get("delta_pass_rate"))
        if delta is None or delta >= 0:
            continue
        findings.append(
            _tier_finding(
                scope="tier1:category_match",
                label="category pass rate",
                tier=1,
                effect=delta,
                unit="pass-rate proportion",
                floor=tier1_floor,
                n=int(tier.get("n_pairs") or 0),
                p_value=_number(tier.get("p_value")),
            )
        )

    tier2 = comparison.get("tier2") or {}
    mean_difference = _number(tier2.get("mean_difference"))
    if mean_difference is not None and mean_difference < 0:
        findings.append(
            _tier_finding(
                scope="tier2:summary_quality",
                label="judged summary score",
                tier=2,
                effect=mean_difference,
                unit="rubric points",
                floor=tier2_floor,
                n=int(tier2.get("n") or 0),
                p_value=_number(tier2.get("p_value")),
            )
        )

    findings.extend(_slice_findings(document, tier1_floor, tier2_floor))
    return tuple(findings)


def _slice_findings(
    document: Mapping[str, Any], tier1_floor: float | None, tier2_floor: float | None
) -> list[Finding]:
    """Slices that got worse and survived the across-slice correction.

    Two things are deliberate. The floor used to bucket a slice is the
    whole-dataset one, because no slice has its own measured floor - acceptable
    because the bucket is an identity rather than a threshold, and stated here
    so nobody later reads it as a per-slice measurement. And a slice below the
    size floor is recorded but not eligible to fire: the README already says
    this dataset cannot support a finding from one, and waking somebody on the
    least reliable number in the report is how an alerter loses its audience.
    """
    slices = document.get("slices") or {}
    fdr_alpha = _number(slices.get("fdr_alpha"))
    findings: list[Finding] = []
    for row in slices.get("slices") or []:
        for tier in row.get("tiers") or []:
            q_value = _number(tier.get("q_value"))
            effect = _number(tier.get("effect"))
            if q_value is None or effect is None or effect >= 0:
                continue
            if fdr_alpha is not None and q_value > fdr_alpha:
                continue
            tier_number = int(tier.get("tier") or 0)
            floor = tier1_floor if tier_number == 1 else tier2_floor
            bucket = magnitude_bucket(effect, floor)
            small = bool(tier.get("underpowered_by_size"))
            inside = bucket in (BUCKET_INSIDE_FLOOR, BUCKET_UNMEASURED_FLOOR)
            reason = None
            if small:
                reason = f"n={tier.get('n')} is below the slice size floor"
            elif bucket == BUCKET_INSIDE_FLOOR:
                reason = "at or inside the measured noise floor"
            elif bucket == BUCKET_UNMEASURED_FLOOR:
                reason = "no measured noise floor for this tier"
            findings.append(
                Finding(
                    scope=f"{row.get('name')}:tier{tier_number}",
                    label=f"slice {row.get('name')}",
                    source=SOURCE_SLICE,
                    tier=tier_number,
                    direction=DIRECTION_DROP,
                    effect=effect,
                    effect_unit=str(tier.get("effect_unit") or ""),
                    floor=floor,
                    bucket=bucket,
                    n=int(tier.get("n") or 0),
                    p_value=_number(tier.get("p_value")),
                    q_value=q_value,
                    eligible=not small and not inside,
                    ineligible_reason=reason,
                )
            )
    return findings


def _number(value: object) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


# --- the log ----------------------------------------------------------------


@dataclass(frozen=True)
class AlertRecord:
    """One evaluation, whatever came of it."""

    at: str
    candidate_run_id: str
    baseline_run_id: str
    verdict: str
    action: str
    fingerprints: tuple[str, ...]
    reason: str

    @property
    def fired(self) -> bool:
        return self.action == ACTION_FIRED

    def to_json(self) -> str:
        return json.dumps(
            {
                "at": self.at,
                "candidate_run_id": self.candidate_run_id,
                "baseline_run_id": self.baseline_run_id,
                "verdict": self.verdict,
                "action": self.action,
                "fingerprints": list(self.fingerprints),
                "reason": self.reason,
            },
            sort_keys=True,
        )

    @property
    def moment(self) -> datetime | None:
        try:
            parsed = datetime.fromisoformat(self.at)
        except ValueError:
            return None
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def load_alert_log(path: Path) -> tuple[AlertRecord, ...]:
    """Every recorded evaluation, oldest first.

    A malformed line is an error rather than a skip. This file is written one
    whole line at a time and read to decide whether to wake somebody; a reader
    that silently dropped a line it did not understand would be deciding on
    state that is not what it looks like. The remedy is to delete the file,
    which costs one suppression window.
    """
    if not path.exists():
        return ()
    records: list[AlertRecord] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AlertError(f"{path}:{number}: invalid JSON in the alert log: {exc}") from exc
        if not isinstance(payload, Mapping):
            raise AlertError(f"{path}:{number}: expected a JSON object in the alert log")
        try:
            records.append(
                AlertRecord(
                    at=str(payload["at"]),
                    candidate_run_id=str(payload["candidate_run_id"]),
                    baseline_run_id=str(payload["baseline_run_id"]),
                    verdict=str(payload["verdict"]),
                    action=str(payload["action"]),
                    fingerprints=tuple(str(item) for item in payload.get("fingerprints", ())),
                    reason=str(payload.get("reason", "")),
                )
            )
        except KeyError as exc:
            raise AlertError(f"{path}:{number}: alert log entry is missing {exc}") from exc
    return tuple(records)


def append_alert_record(path: Path, record: AlertRecord) -> None:
    """Append one evaluation, creating the log if this is the first.

    One `write` of one complete line, so a reader never sees half an entry.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(record.to_json() + "\n")


# --- the decision -----------------------------------------------------------


@dataclass(frozen=True)
class AlertDecision:
    """Whether to send, and the sentence explaining either answer."""

    action: str
    verdict: str
    reason: str
    findings: tuple[Finding, ...]
    fingerprints: tuple[str, ...]
    new_fingerprints: tuple[str, ...]
    suppressed_by: AlertRecord | None
    suppressed_until: str | None

    @property
    def should_send(self) -> bool:
        return self.action == ACTION_FIRED


def _previous_run(history: Sequence[AlertRecord], candidate_run_id: str) -> AlertRecord | None:
    """The most recent evaluation of a *different* candidate run.

    The run id test is what stops re-running `alert` on one document from
    counting as a second consecutive run and manufacturing the sustained WARN
    it is supposed to be evidence of.
    """
    for record in reversed(history):
        if record.candidate_run_id != candidate_run_id:
            return record
    return None


def _suppressing(
    history: Sequence[AlertRecord],
    fingerprint: str,
    *,
    now: datetime,
    window: timedelta,
) -> AlertRecord | None:
    """The most recent alert that already said this, if it is still in window."""
    for record in reversed(history):
        if not record.fired or fingerprint not in record.fingerprints:
            continue
        moment = record.moment
        if moment is None or now - moment > window:
            return None
        return record
    return None


def decide_alert(
    document: Mapping[str, Any],
    history: Sequence[AlertRecord] = (),
    *,
    now: datetime | None = None,
    window_hours: float = DEFAULT_SUPPRESSION_HOURS,
) -> AlertDecision:
    """Whether this comparison is worth interrupting somebody with.

    The order of the gates is the order of the claims they make: is there
    anything wrong, has it been confirmed, and has it already been said.
    """
    moment = now or datetime.now(UTC)
    window = timedelta(hours=window_hours)
    verdict = str(document.get("verdict", ""))
    candidate = str(((document.get("comparison") or {}).get("candidate") or {}).get("run_id", ""))

    findings = findings_from_document(document)
    eligible = tuple(finding for finding in findings if finding.eligible)
    fingerprints = tuple(dict.fromkeys(finding.fingerprint for finding in eligible))

    if verdict == VERDICT_BLOCK and not fingerprints:
        # The policy only reaches BLOCK through a tier regression, so this is
        # unreachable today. It is handled anyway, and handled by firing: a
        # failed build nobody hears about is a worse failure than a redundant
        # alert, and the gate - not this module - is the authority on BLOCK.
        fingerprints = (f"verdict:{VERDICT_BLOCK}|{DIRECTION_DROP}|unbucketed",)

    if verdict == VERDICT_PASS or not fingerprints:
        return AlertDecision(
            action=_held_action(verdict, findings),
            verdict=verdict,
            reason=_nothing_to_say(verdict, findings),
            findings=findings,
            fingerprints=(),
            new_fingerprints=(),
            suppressed_by=None,
            suppressed_until=None,
        )

    if verdict == VERDICT_WARN:
        previous = _previous_run(history, candidate)
        shared = (
            tuple(code for code in fingerprints if code in previous.fingerprints)
            if previous is not None and previous.verdict == VERDICT_WARN
            else ()
        )
        if not shared:
            return AlertDecision(
                action=ACTION_HELD_NOT_SUSTAINED,
                verdict=verdict,
                reason=_not_sustained(previous, fingerprints),
                findings=findings,
                fingerprints=fingerprints,
                new_fingerprints=(),
                suppressed_by=None,
                suppressed_until=None,
            )
        fingerprints = shared

    suppressors = {
        code: _suppressing(history, code, now=moment, window=window) for code in fingerprints
    }
    new = tuple(code for code, record in suppressors.items() if record is None)
    if not new:
        blocking = next(record for record in suppressors.values() if record is not None)
        until = None
        blocked_at = blocking.moment
        if blocked_at is not None:
            until = (blocked_at + window).isoformat(timespec="seconds")
        return AlertDecision(
            action=ACTION_SUPPRESSED_DUPLICATE,
            verdict=verdict,
            reason=(
                f"every finding here was already alerted on at {blocking.at} "
                f"({', '.join(sorted(fingerprints))}), and the "
                f"{window_hours:g}h suppression window has not expired"
            ),
            findings=findings,
            fingerprints=fingerprints,
            new_fingerprints=(),
            suppressed_by=blocking,
            suppressed_until=until,
        )

    return AlertDecision(
        action=ACTION_FIRED,
        verdict=verdict,
        reason=_firing_reason(verdict, new, window_hours),
        findings=findings,
        fingerprints=fingerprints,
        new_fingerprints=new,
        suppressed_by=None,
        suppressed_until=(moment + window).isoformat(timespec="seconds"),
    )


def _held_action(verdict: str, findings: Sequence[Finding]) -> str:
    if verdict == VERDICT_PASS:
        return ACTION_HELD_PASS
    return ACTION_HELD_INSIDE_INSTRUMENT if findings else ACTION_HELD_NO_FINDING


def _nothing_to_say(verdict: str, findings: Sequence[Finding]) -> str:
    if verdict == VERDICT_PASS:
        return "PASS: nothing to report"
    if not findings:
        return (
            f"{verdict} with no measured drop in either tier - the verdict comes from a "
            f"caveat about how to read the comparison, not from evidence that quality fell"
        )
    held = "; ".join(
        f"{finding.scope} {finding.effect:+.4f} ({finding.ineligible_reason})"
        for finding in findings
    )
    return f"{verdict}, but no finding is distinguishable from the instrument: {held}"


def _codes(fingerprints: Sequence[str], shown: int = 3) -> str:
    """Name a few fingerprints rather than all of them.

    A broad regression trips every slice at once - the deliberately broken
    prompt this was first fired on produced seven - and a sentence that lists
    all of them is one nobody finishes reading. The full set is in the log and
    in the per-slice block.
    """
    ordered = sorted(fingerprints)
    if len(ordered) <= shown:
        return ", ".join(ordered)
    return f"{', '.join(ordered[:shown])} and {len(ordered) - shown} more"


def _not_sustained(previous: AlertRecord | None, fingerprints: Sequence[str]) -> str:
    codes = _codes(fingerprints)
    if previous is None:
        return (
            f"WARN on {codes}, and no earlier run is recorded, so this is one draw of the "
            f"instrument. A WARN needs the same finding in two consecutive runs"
        )
    if previous.verdict != VERDICT_WARN:
        return (
            f"WARN on {codes}, but the previous run ({previous.candidate_run_id}) was "
            f"{previous.verdict}, so this is the first run to show it"
        )
    return (
        f"WARN on {codes}, but the previous run ({previous.candidate_run_id}) warned about "
        f"{', '.join(sorted(previous.fingerprints)) or 'nothing'} - a different finding, so "
        f"neither is sustained yet"
    )


def _firing_reason(verdict: str, new: Sequence[str], window_hours: float) -> str:
    codes = _codes(new)
    if verdict == VERDICT_BLOCK:
        return f"BLOCK on {codes}; the gate failed the build and nobody has been told yet"
    return (
        f"WARN sustained across two consecutive runs on {codes}; further alerts on the same "
        f"finding are suppressed for {window_hours:g}h"
    )


# --- the message ------------------------------------------------------------


def report_url(explicit: str | None, environ: Mapping[str, str] | None = None) -> str | None:
    """Where the full report is, if that can be known from here.

    Falls back to the workflow run that produced it, which is where the HTML
    artifact is attached. An alert with no way back to the evidence is an alert
    that gets argued with instead of acted on.
    """
    if explicit:
        return explicit
    source = os.environ if environ is None else environ
    server = source.get("GITHUB_SERVER_URL")
    repository = source.get("GITHUB_REPOSITORY")
    run_id = source.get("GITHUB_RUN_ID")
    if server and repository and run_id:
        return f"{server}/{repository}/actions/runs/{run_id}"
    return None


def worst_cases(
    document: Mapping[str, Any], limit: int = WORST_CASES
) -> tuple[Mapping[str, Any], ...]:
    """The cases worth putting in the message, worst first.

    Breaks before score drops, and within the score drops the largest fall
    first. Fixes and gains are deliberately not here: the alert names the
    damage, and the counts in the statistics block are what keep a swap - six
    broken, six fixed, a flat pass rate - from reading as nothing happening.
    """
    flipped = [
        case
        for case in (document.get("comparison") or {}).get("flipped") or []
        if case.get("change") in _WORST_FIRST
    ]

    def rank(case: Mapping[str, Any]) -> tuple[int, float, str]:
        before = _number((case.get("before") or {}).get("judged_score"))
        after = _number((case.get("after") or {}).get("judged_score"))
        fall = (after - before) if before is not None and after is not None else 0.0
        return (_WORST_FIRST[str(case["change"])], fall, str(case.get("example_id", "")))

    return tuple(sorted(flipped, key=rank)[:limit])


def _tier_lines(comparison: Mapping[str, Any]) -> list[str]:
    """One line per tier, effect and uncertainty together, never one alone."""
    lines: list[str] = []
    for tier in comparison.get("tier1") or []:
        if tier.get("grader") != GRADER_TIER1:
            continue
        floor = _number((comparison.get("thresholds") or {}).get("tier1_noise_span"))
        against = (
            "no measured floor"
            if floor is None
            else (
                f"{'outside' if tier.get('exceeds_measured_noise_floor') else 'inside'} the "
                f"{floor * 100:.2f}pp floor"
            )
        )
        lines.append(
            f"*tier 1* `{tier['grader']}` n={tier['n_pairs']} — "
            f"{tier['baseline_pass_rate'] * 100:.1f}% → {tier['candidate_pass_rate'] * 100:.1f}%, "
            f"*{tier['delta_pass_rate'] * 100:+.2f}pp* ({tier['delta_cases']:+d} cases), "
            f"b={tier['newly_broken']} broken / c={tier['newly_fixed']} fixed, "
            f"p={tier['p_value']:.4f}, {against}"
        )
    tier2 = comparison.get("tier2") or {}
    if tier2.get("n") is not None:
        floor = _number((comparison.get("thresholds") or {}).get("tier2_noise_span"))
        against = (
            "no measured floor"
            if floor is None
            else (
                f"{'outside' if tier2.get('exceeds_measured_noise_floor') else 'inside'} the "
                f"{floor:.3f}-point floor"
            )
        )
        lines.append(
            f"*tier 2* `{tier2['grader']}` n={tier2['n']} — "
            f"{tier2['baseline_mean']:.3f} → {tier2['candidate_mean']:.3f}, "
            f"*{tier2['mean_difference']:+.3f} pts* "
            f"{tier2['confidence']:.0%} CI [{tier2['ci_low']:+.3f}, {tier2['ci_high']:+.3f}], "
            f"p={tier2['p_value']:.4f}, "
            f"{tier2['cases_worse']} worse / {tier2['cases_better']} better, {against}"
        )
    elif tier2.get("absent_reason"):
        lines.append(f"*tier 2* not compared — {_mrkdwn(str(tier2['absent_reason']), 400)}")
    return lines


def _slice_lines(findings: Sequence[Finding]) -> list[str]:
    rows = [finding for finding in findings if finding.source == SOURCE_SLICE]
    if not rows:
        return ["No slice survived the Benjamini-Hochberg correction across slices."]
    lines: list[str] = []
    for finding in rows:
        flag = "" if finding.eligible else f"  _({finding.ineligible_reason})_"
        q_value = "—" if finding.q_value is None else f"{finding.q_value:.4f}"
        lines.append(f"`{finding.scope}` {_effect(finding)}, q={q_value}, n={finding.n}{flag}")
    return lines


def _judged(score: object) -> str:
    """A judged score, or a dash when the case has no reference summary.

    Printing `None` would read as a zero or a failure. Only 41 of the 96 dev
    cases carry a reference, and a case without one was never judged - which
    is a property of the dataset, not of the model.
    """
    number = _number(score)
    return "unjudged" if number is None else f"{number:.1f}/5"


def _case_block(case: Mapping[str, Any]) -> dict[str, Any]:
    before = case.get("before") or {}
    after = case.get("after") or {}
    holdout = " · *holdout*" if case.get("in_holdout") else ""
    # Only the *second* reading is worth printing. `acceptable_categories`
    # always contains the expected label, so listing it whole repeats the line
    # above on the 88 cases that have no alternative routing.
    expected = case.get("expected_category")
    acceptable = ", ".join(
        f"`{item}`" for item in case.get("acceptable_categories") or () if item != expected
    )
    text = "\n".join(
        [
            f"*`{case.get('example_id')}`* · {case.get('change')}{holdout}",
            f"expected `{expected}`" + (f" (also accepted: {acceptable})" if acceptable else ""),
            f"> {_mrkdwn(case.get('input_excerpt'), INPUT_EXCERPT_CHARS)}",
            f"*before* `{before.get('category')}` · {_judged(before.get('judged_score'))} — "
            f"{_mrkdwn(before.get('summary'), SUMMARY_EXCERPT_CHARS)}",
            f"*after* `{after.get('category')}` · {_judged(after.get('judged_score'))} — "
            f"{_mrkdwn(after.get('summary'), SUMMARY_EXCERPT_CHARS)}",
            f"_judge:_ {_mrkdwn(after.get('judge_reason'), JUDGE_REASON_CHARS)}",
        ]
    )
    return _section(text)


def _section(text: str) -> dict[str, Any]:
    return {"type": "section", "text": {"type": "mrkdwn", "text": text[:SLACK_SECTION_CHARS]}}


def _identity(side: Mapping[str, Any]) -> str:
    return (
        f"`{side.get('run_id')}` · prompt `{side.get('prompt_id')}` "
        f"(`{str(side.get('prompt_hash'))[:12]}`) · model `{side.get('model_snapshot')}`"
    )


def _effect(finding: Finding) -> str:
    """One effect in the unit a person reads it in.

    A tier-1 effect is stored as a proportion because that is what the test
    works in, but nobody reads `-0.0417` as four cases in ninety-six. The
    conversion lives here rather than in the stored number, so the arithmetic
    and the presentation cannot disagree.
    """
    if finding.effect_unit == UNIT_PASS_RATE_PROPORTION:
        return f"{finding.effect * 100:+.2f}pp"
    return f"{finding.effect:+.3f} {finding.effect_unit}"


def fallback_text(document: Mapping[str, Any], decision: AlertDecision) -> str:
    """The one line a notification shows before anyone opens Slack.

    Slack renders `blocks` and uses `text` for the push notification and the
    sidebar, so a message without it arrives as "this content can't be
    displayed" on exactly the devices an alert is meant to reach.
    """
    headline = next(
        (
            f"{finding.label} {_effect(finding)}"
            for finding in decision.findings
            if finding.eligible
        ),
        "regression detected",
    )
    candidate = ((document.get("comparison") or {}).get("candidate") or {}).get("run_id")
    return f"{decision.verdict}: {headline} ({candidate})"


def slack_message(
    document: Mapping[str, Any],
    decision: AlertDecision,
    *,
    url: str | None = None,
) -> dict[str, Any]:
    """The Block Kit payload. Formats; decides nothing.

    Ordered the way the report is: the verdict, then the statistics, then the
    slices, then the cases - aggregates first, but never only aggregates. "Tier
    1 fell 4 points" is not actionable; three emails with their before and
    after are.
    """
    comparison = document.get("comparison") or {}
    verdict = decision.verdict
    emoji = _VERDICT_EMOJI.get(verdict, "")
    blocks: list[dict[str, Any]] = [
        {
            "type": "header",
            "text": {
                "type": "plain_text",
                "text": f"{emoji} {verdict} · regression detector"[:SLACK_HEADER_CHARS],
                "emoji": True,
            },
        },
        _section(
            "\n".join(
                [
                    f"*candidate* {_identity(comparison.get('candidate') or {})}",
                    f"*baseline* {_identity(comparison.get('baseline') or {})}",
                    f"*why now* {_mrkdwn(decision.reason, 600)}",
                ]
            )
        ),
    ]

    tier_lines = _tier_lines(comparison)
    if tier_lines:
        blocks.append(_section("\n".join(tier_lines)))
    blocks.append(_section("*Per slice*\n" + "\n".join(_slice_lines(decision.findings))))

    reasons = [
        reason
        for reason in document.get("reasons") or []
        if reason.get("verdict") in (VERDICT_WARN, VERDICT_BLOCK)
    ]
    if reasons:
        blocks.append(
            _section(
                "*Why the verdict*\n"
                + "\n".join(
                    f"• *{reason['verdict']}* {_mrkdwn(str(reason['message']), 300)}"
                    for reason in reasons
                )
            )
        )

    cases = worst_cases(document)
    if cases:
        blocks.append({"type": "divider"})
        total = len(comparison.get("flipped") or [])
        blocks.append(_section(f"*{len(cases)} worst of {total} changed case(s)*"))
        blocks.extend(_case_block(case) for case in cases)

    link = f" · <{url}|full report>" if url else " · full report in the build artifacts"
    blocks.append(
        {
            "type": "context",
            "elements": [
                {
                    "type": "mrkdwn",
                    "text": (
                        f"Tiers are never combined. Thresholds come from the measured noise "
                        f"floor; a change at or inside it cannot fail a build."
                        f"{link}"
                    ),
                }
            ],
        }
    )
    if decision.suppressed_until:
        blocks.append(
            {
                "type": "context",
                "elements": [
                    {
                        "type": "mrkdwn",
                        "text": (
                            f"Repeats of {', '.join(sorted(decision.new_fingerprints))} are "
                            f"suppressed until {decision.suppressed_until}."
                        ),
                    }
                ],
            }
        )

    return {"text": fallback_text(document, decision), "blocks": blocks[:SLACK_BLOCK_LIMIT]}


# --- delivery ---------------------------------------------------------------


def post_alert(
    payload: Mapping[str, Any],
    *,
    webhook: str,
    timeout: float = POST_TIMEOUT_SECONDS,
    client: httpx.Client | None = None,
) -> str:
    """POST one Block Kit payload, and return Slack's body.

    Every failure path is re-raised as an `AlertError` whose message this
    module composed, with `from None` to drop the chain. `httpx` puts the
    request URL in the string form of most of its exceptions and in the
    traceback's frames, and this URL is the credential.
    """
    owned = client is None
    http = client or httpx.Client(timeout=timeout)
    try:
        response = http.post(webhook, json=dict(payload))
    except httpx.HTTPError as exc:
        detail = _redact(type(exc).__name__, webhook)
        raise AlertError(f"the Slack webhook could not be reached ({detail})") from None
    finally:
        if owned:
            http.close()

    body = _redact(response.text.strip(), webhook)[:200]
    if response.status_code != httpx.codes.OK:
        raise AlertError(
            f"Slack rejected the alert with HTTP {response.status_code}: {body or 'no body'}"
        ) from None
    return body


def send_alert(
    document: Mapping[str, Any],
    decision: AlertDecision,
    *,
    url: str | None = None,
    environ: Mapping[str, str] | None = None,
    client: httpx.Client | None = None,
) -> str:
    """Build and deliver one alert, reading the webhook from the environment."""
    webhook = webhook_from_env(environ)
    if webhook is None:
        raise AlertError(
            f"{ENV_WEBHOOK} is not set. The webhook is read from the environment only - "
            f"there is deliberately no flag and no config key for it - so set it in the "
            f"gitignored .env or as a CI secret, or re-run with --dry-run"
        )
    return post_alert(slack_message(document, decision, url=url), webhook=webhook, client=client)


def record_for(
    document: Mapping[str, Any],
    decision: AlertDecision,
    *,
    at: str | None = None,
    action: str | None = None,
) -> AlertRecord:
    comparison = document.get("comparison") or {}
    return AlertRecord(
        at=at or utc_now_iso(),
        candidate_run_id=str((comparison.get("candidate") or {}).get("run_id", "")),
        baseline_run_id=str((comparison.get("baseline") or {}).get("run_id", "")),
        verdict=decision.verdict,
        action=action or decision.action,
        # What fired is what later runs are deduplicated against, so a held or
        # suppressed evaluation records its fingerprints too: that is what the
        # two-consecutive-runs rule reads to recognise the same finding twice.
        fingerprints=decision.fingerprints,
        reason=decision.reason,
    )


def load_document(path: Path) -> dict[str, Any]:
    """Read a `compare --json-out` document.

    The alerter deliberately re-reads the document rather than recomputing the
    comparison: four renderings and now the alert all read the one document, so
    none of them can disagree with another about what happened.
    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise AlertError(
            f"{path}: no comparison document here - run `regressor compare --json-out {path}` first"
        ) from exc
    except json.JSONDecodeError as exc:
        raise AlertError(f"{path}: not a comparison document: {exc}") from exc
    if not isinstance(payload, dict) or "verdict" not in payload or "comparison" not in payload:
        raise AlertError(
            f"{path}: this is not a comparison document - it has no verdict and no comparison"
        )
    return payload


def decision_payload(decision: AlertDecision) -> dict[str, Any]:
    """The decision as JSON, for a dry run and for a build log."""
    return {
        "action": decision.action,
        "verdict": decision.verdict,
        "reason": decision.reason,
        "would_send": decision.should_send,
        "fingerprints": list(decision.fingerprints),
        "new_fingerprints": list(decision.new_fingerprints),
        "suppressed_by": (
            None
            if decision.suppressed_by is None
            else {
                "at": decision.suppressed_by.at,
                "candidate_run_id": decision.suppressed_by.candidate_run_id,
                "fingerprints": list(decision.suppressed_by.fingerprints),
            }
        ),
        "suppressed_until": decision.suppressed_until,
        "findings": [
            {
                "scope": finding.scope,
                "source": finding.source,
                "tier": finding.tier,
                "direction": finding.direction,
                "effect": finding.effect,
                "effect_unit": finding.effect_unit,
                "measured_noise_floor": finding.floor,
                "magnitude_bucket": finding.bucket,
                "n": finding.n,
                "p_value": finding.p_value,
                "q_value": finding.q_value,
                "fingerprint": finding.fingerprint,
                "eligible_to_fire": finding.eligible,
                "ineligible_reason": finding.ineligible_reason,
            }
            for finding in decision.findings
        ],
    }


def suppression_lines(history: Iterable[AlertRecord]) -> list[str]:
    """Past evaluations that sent nothing, newest first, for `--history`."""
    return [
        f"{record.at}  {record.action:<24} {record.verdict:<5} "
        f"{record.candidate_run_id}  {record.reason}"
        for record in reversed(list(history))
    ]
