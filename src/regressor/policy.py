"""The build decision: PASS, WARN or BLOCK, from thresholds nobody invented.

Everything up to here measures. This is the one module that decides, and it is
separate for that reason: a policy mixed into the code that computes the
statistics is a policy nobody can review, and reviewability is the whole claim
this project makes about thresholds.

Two rules govern it.

**Thresholds are derived from measurement, never chosen.** The defaults come
out of the noise floor in `reports/calibration.json` - see
`derive_thresholds` below for the arithmetic and why it is that arithmetic.
A threshold typed as a round number looks principled and says nothing about
whether this instrument can resolve it.

**A change smaller than the measured noise floor can never BLOCK.** Not by
default, and not when a config file says otherwise: `decide` clamps it. Inside
the floor, the candidate and the baseline are not distinguishable from two
identical runs of the same prompt, so blocking there fails builds for the
instrument's own movement - which destroys trust in the gate faster than
missing a real regression does, because the failures are unreproducible.
"""

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scipy import stats as scipy_stats

from regressor.compare import GRADER_CATEGORY, GRADER_SUMMARY, Comparison
from regressor.slices import SliceAnalysis
from regressor.stats import ALPHA

POLICY_RELPATH = Path("policy.json")
POLICY_SCHEMA_VERSION = 1

# The suppression is for ruff's hardcoded-password rule, which matches the
# literal "PASS". It is a build verdict, not a credential.
VERDICT_PASS = "PASS"  # noqa: S105
VERDICT_WARN = "WARN"
VERDICT_BLOCK = "BLOCK"

# Worst-wins ordering, so combining reasons is a max rather than a cascade of
# conditionals that can disagree about precedence.
VERDICT_RANK = {VERDICT_PASS: 0, VERDICT_WARN: 1, VERDICT_BLOCK: 2}

# Two-sided confidence for the noise band derived below.
NOISE_CONFIDENCE = 0.95

# Caveats that make a comparison hard to interpret, and so warn. None of them
# blocks: each describes a problem with attribution or coverage rather than
# evidence of a quality drop, and a gate that blocked on them would fail builds
# for deliberate acts - swapping a judge, widening the dataset. `dirty_tree`
# and `nothing_changed` are deliberately absent: both are true statements the
# report already prints prominently, and warning on a dirty tree would warn on
# every local run.
WARN_ON_CAVEATS = (
    "rubric_changed",
    "judge_changed",
    "judge_absent",
    "two_variables_changed",
    "dataset_changed",
    "not_an_eval_run",
)


class PolicyError(ValueError):
    """The policy file is unreadable, or describes thresholds that cannot hold."""


def worst(verdicts: Sequence[str]) -> str:
    return max(verdicts, key=lambda verdict: VERDICT_RANK[verdict], default=VERDICT_PASS)


def noise_band(
    sd: float | None, span: float | None, *, confidence: float = NOISE_CONFIDENCE
) -> float | None:
    """The largest drop two identical runs would plausibly show on their own.

    ---------------------------------------------------------------------------
    THE DERIVATION. This is where every default threshold comes from, so it is
    written out rather than left implicit.

    `calibrate noise-floor` re-runs one unchanged config N times with the cache
    off and records, per grader, the standard deviation of the aggregate across
    those repeats and the full observed span. Call the standard deviation
    sigma. It is the run-to-run movement of *one* run.

    A comparison subtracts two runs, and each of them carries that movement
    independently, so the difference of two noise draws has standard deviation
    sigma * sqrt(2) - not sigma. Forgetting the sqrt(2) is the easy mistake
    here and it understates the band by 29%, which would put the block
    threshold inside the noise rather than outside it.

    A two-sided `confidence` bound on a difference produced by noise alone is
    therefore z(1 - (1 - confidence)/2) * sigma * sqrt(2). At 95% that is
    about 2.77 * sigma.

    The band is then the *larger* of that bound and the directly observed
    span, because the two answer the question differently and neither
    dominates. The bound is a model - it assumes the repeat-to-repeat
    distribution is roughly normal, which N = 10 cannot establish. The span is
    an empirical fact about what actually happened, but it is a minimum: ten
    repeats do not reach the tail, and this dataset has already shown that
    directly, since three repeats reported a tier-1 span of 1.0 points where
    ten reported 2.1. Taking the maximum means neither a thin tail nor a
    short-tailed sample can pull the threshold below what has really been
    seen.

    On the measured calibration the two agree, which is a check on both:
    tier 1 has sigma = 0.0073, so the bound is 0.0202, against an observed
    span of 0.0208. Tier 2 has sigma = 0.0378, giving 0.1047 against an
    observed span of 0.1220.

    Returns None when nothing has been measured. None is not zero: with no
    floor there is no band, nothing can be distinguished from the instrument,
    and `decide` refuses to BLOCK at all.
    ---------------------------------------------------------------------------
    """
    if sd is None and span is None:
        return None
    candidates: list[float] = []
    if sd is not None:
        tail = (1.0 - confidence) / 2.0
        z = float(scipy_stats.norm.ppf(1.0 - tail))
        candidates.append(z * sd * math.sqrt(2.0))
    if span is not None:
        candidates.append(span)
    return max(candidates)


@dataclass(frozen=True)
class TierThresholds:
    """One tier's drop thresholds, and where they came from."""

    warn_drop: float | None
    block_drop: float | None
    noise_floor: float | None
    unit: str
    source: str

    @property
    def can_block(self) -> bool:
        return self.block_drop is not None and self.noise_floor is not None


def _noise_inputs(report: Mapping[str, Any], grader: str) -> tuple[float | None, float | None]:
    section = report.get("sections", {}).get("noise_floor")
    if not isinstance(section, Mapping) or section.get("status") != "measured":
        return None, None
    payload = section.get("graders", {}).get(grader)
    if not isinstance(payload, Mapping):
        return None, None

    def number(key: str) -> float | None:
        value = payload.get(key)
        return float(value) if isinstance(value, int | float) else None

    return number("sd"), number("span")


def derive_thresholds(report: Mapping[str, Any], grader: str, *, unit: str) -> TierThresholds:
    """Thresholds for one grader, derived from its measured noise floor.

    Both thresholds are set to the noise band from `noise_band`, and the two
    verdicts are separated by *significance* rather than by a second, larger
    number. That avoids inventing a multiplier: there is no measurement in
    this project that says a regression is serious at two floors and tolerable
    at one and a half. What the measurements do support is the distinction
    between a drop the instrument cannot explain and a drop the test can also
    distinguish from zero, so that is the distinction the two verdicts carry.
    """
    sd, span = _noise_inputs(report, grader)
    band = noise_band(sd, span)
    if band is None:
        return TierThresholds(
            warn_drop=None,
            block_drop=None,
            noise_floor=None,
            unit=unit,
            source=(
                "no measured noise floor: run `regressor calibrate noise-floor`. Until then "
                "nothing can be told from the instrument and this tier cannot block"
            ),
        )
    return TierThresholds(
        warn_drop=band,
        block_drop=band,
        noise_floor=band,
        unit=unit,
        source=(
            f"derived from the measured noise floor: max(observed span, z*sd*sqrt(2)) = {band:.5f}"
        ),
    )


@dataclass(frozen=True)
class PolicyConfig:
    """The thresholds in force, and where each came from."""

    alpha: float
    require_significance_to_block: bool
    tier1: TierThresholds
    tier2: TierThresholds
    slice_max_verdict: str
    warn_on_caveats: tuple[str, ...]
    schema_version: int = POLICY_SCHEMA_VERSION
    path: Path | None = None
    overrides: tuple[str, ...] = ()

    def to_json(self) -> str:
        return json.dumps(policy_payload(self), indent=2, sort_keys=True) + "\n"


def default_policy(report: Mapping[str, Any]) -> PolicyConfig:
    """The policy implied by the calibration alone, with no config file."""
    return PolicyConfig(
        alpha=ALPHA,
        require_significance_to_block=True,
        tier1=derive_thresholds(report, GRADER_CATEGORY, unit="pass-rate proportion"),
        tier2=derive_thresholds(report, GRADER_SUMMARY, unit="rubric points"),
        # A slice test is a screening question over a subset, and on this
        # dataset most slices sit below the size floor. Letting one fail a
        # build would gate on the least reliable number in the report.
        slice_max_verdict=VERDICT_WARN,
        warn_on_caveats=WARN_ON_CAVEATS,
    )


def _tier_overrides(
    base: TierThresholds, payload: Mapping[str, Any], *, label: str
) -> tuple[TierThresholds, list[str]]:
    notes: list[str] = []
    warn = payload.get("warn_drop")
    block = payload.get("block_drop")
    if not isinstance(warn, int | float) and not isinstance(block, int | float):
        return base, notes
    new_warn = float(warn) if isinstance(warn, int | float) else base.warn_drop
    new_block = float(block) if isinstance(block, int | float) else base.block_drop
    for name, value in (("warn_drop", new_warn), ("block_drop", new_block)):
        if value is not None and value < 0:
            raise PolicyError(f"{label}.{name} must not be negative, got {value}")

    # Only a value that actually differs from the derived default is an
    # override. Writing the derived policy down and reading it back would
    # otherwise report three overrides that change nothing, which trains a
    # reader to skip the line that matters when something really is overridden.
    differs = new_warn != base.warn_drop or new_block != base.block_drop
    if not differs:
        return base, notes
    notes.append(
        f"{label}: thresholds set by the policy file "
        f"(warn {new_warn}, block {new_block}); the measured floor is still "
        f"{base.noise_floor} and still cannot be overridden"
    )
    return (
        TierThresholds(
            warn_drop=new_warn,
            block_drop=new_block,
            noise_floor=base.noise_floor,
            unit=base.unit,
            source=(
                f"set by the policy file; measured noise floor remains "
                f"{base.noise_floor} and still bounds BLOCK"
            ),
        ),
        notes,
    )


def load_policy(path: Path | None, report: Mapping[str, Any]) -> PolicyConfig:
    """Read the policy file, falling back to the derived defaults field by field.

    A missing file is the normal state, not an error: the derived defaults are
    the policy until somebody deliberately writes one down. A file that is
    present overrides only the keys it names, so a config written to change
    one tier does not silently reset the other to whatever a past calibration
    implied.
    """
    base = default_policy(report)
    target = path if path is not None else Path.cwd() / POLICY_RELPATH
    if not target.exists():
        return base

    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PolicyError(f"{target}: invalid JSON: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise PolicyError(f"{target}: expected a JSON object, got {type(payload).__name__}")

    overrides: list[str] = []
    alpha = base.alpha
    if isinstance(payload.get("alpha"), int | float):
        alpha = float(payload["alpha"])
        if not 0.0 < alpha < 1.0:
            raise PolicyError(f"{target}: alpha must lie strictly inside (0, 1), got {alpha}")
        if alpha != base.alpha:
            overrides.append(f"alpha set to {alpha} by the policy file")

    require = base.require_significance_to_block
    if isinstance(payload.get("require_significance_to_block"), bool):
        require = bool(payload["require_significance_to_block"])
        if not require:
            overrides.append(
                "require_significance_to_block is off: a drop may block without the test "
                "distinguishing it from zero"
            )

    tier1, notes = _tier_overrides(base.tier1, payload.get("tier1", {}) or {}, label="tier1")
    overrides.extend(notes)
    tier2, notes = _tier_overrides(base.tier2, payload.get("tier2", {}) or {}, label="tier2")
    overrides.extend(notes)

    slice_max = payload.get("slice_max_verdict", base.slice_max_verdict)
    if slice_max not in VERDICT_RANK:
        raise PolicyError(
            f"{target}: slice_max_verdict must be one of {sorted(VERDICT_RANK)}, got {slice_max!r}"
        )
    if slice_max != base.slice_max_verdict:
        overrides.append(f"slice findings may reach {slice_max}")

    caveats = payload.get("warn_on_caveats")
    warn_on = (
        tuple(str(code) for code in caveats) if isinstance(caveats, list) else base.warn_on_caveats
    )

    return PolicyConfig(
        alpha=alpha,
        require_significance_to_block=require,
        tier1=tier1,
        tier2=tier2,
        slice_max_verdict=str(slice_max),
        warn_on_caveats=warn_on,
        path=target,
        overrides=tuple(overrides),
    )


def write_policy(path: Path, policy: PolicyConfig) -> None:
    """Materialise the effective policy, so the derived numbers are reviewable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(policy.to_json(), encoding="utf-8")


def policy_payload(policy: PolicyConfig) -> dict[str, Any]:
    def tier(thresholds: TierThresholds) -> dict[str, Any]:
        return {
            "warn_drop": thresholds.warn_drop,
            "block_drop": thresholds.block_drop,
            "measured_noise_floor": thresholds.noise_floor,
            "unit": thresholds.unit,
            "source": thresholds.source,
        }

    return {
        "schema_version": policy.schema_version,
        "_note": (
            "warn_drop and block_drop are read from this file. "
            "measured_noise_floor is recorded for review only - it is re-read from "
            "reports/calibration.json at decision time, so a re-measured floor takes "
            "effect immediately and a drop at or inside it can never BLOCK however this "
            "file is edited."
        ),
        "alpha": policy.alpha,
        "require_significance_to_block": policy.require_significance_to_block,
        "slice_max_verdict": policy.slice_max_verdict,
        "warn_on_caveats": list(policy.warn_on_caveats),
        "tier1": tier(policy.tier1),
        "tier2": tier(policy.tier2),
    }


@dataclass(frozen=True)
class Reason:
    """One contribution to the verdict, with the verdict it argued for."""

    code: str
    verdict: str
    tier: int | None
    message: str


@dataclass(frozen=True)
class Decision:
    verdict: str
    reasons: tuple[Reason, ...]
    policy: PolicyConfig
    # Every place the noise floor stopped a BLOCK. Surfaced rather than
    # swallowed: "this would have blocked but the drop is inside the
    # instrument's own movement" is the most useful line in the report, and a
    # silent downgrade would look like a policy that does not work.
    clamped: tuple[str, ...]

    @property
    def exit_code(self) -> int:
        """1 only on BLOCK. WARN is information, not a failed build."""
        return 1 if self.verdict == VERDICT_BLOCK else 0

    def of(self, verdict: str) -> tuple[Reason, ...]:
        return tuple(reason for reason in self.reasons if reason.verdict == verdict)


def _judge_tier(
    *,
    tier: int,
    label: str,
    drop: float,
    significant: bool,
    thresholds: TierThresholds,
    policy: PolicyConfig,
    render: str,
) -> tuple[Reason | None, str | None]:
    """One tier's contribution, with the noise clamp applied.

    Returns the reason and, if the floor prevented a BLOCK, a note saying so.
    """
    if drop <= 0.0:
        return None, None

    # No measured floor means no BLOCK, whatever the config file says. The
    # floor is the only thing separating a regression from the instrument, and
    # a gate that fails builds without knowing its own noise is the failure
    # this project exists to argue against. Note that `noise_floor` is
    # deliberately *not* configurable - thresholds are, the measured floor is
    # not - which is what makes the clamp below enforceable at all.
    if thresholds.noise_floor is None or thresholds.warn_drop is None:
        return (
            Reason(
                code=f"tier{tier}_no_threshold",
                verdict=VERDICT_WARN,
                tier=tier,
                message=(
                    f"{label} dropped by {render}, but no noise floor has been measured for "
                    f"it, so the drop cannot be told from the instrument and cannot block. "
                    f"{thresholds.source}"
                ),
            ),
            None,
        )
    if thresholds.block_drop is None:
        return (
            Reason(
                code=f"tier{tier}_drop",
                verdict=VERDICT_WARN,
                tier=tier,
                message=f"{label} dropped by {render}; no block threshold is configured",
            ),
            None,
        )

    # THE INVARIANT. A drop at or inside the measured floor is not
    # distinguishable from two identical runs of the same prompt, so it can
    # never block - whatever the configured block_drop says. Enforced here, at
    # decision time, rather than only in the defaults, because a config file
    # is editable and this guarantee is the reason the gate can be trusted.
    inside_floor = drop <= thresholds.noise_floor
    wants_block = drop >= thresholds.block_drop and (
        significant or not policy.require_significance_to_block
    )

    if wants_block and not inside_floor:
        return (
            Reason(
                code=f"tier{tier}_regression",
                verdict=VERDICT_BLOCK,
                tier=tier,
                message=(
                    f"{label} dropped by {render}, past the block threshold of "
                    f"{thresholds.block_drop:.5f} {thresholds.unit}, and the test "
                    f"distinguishes it from zero"
                ),
            ),
            None,
        )

    clamp: str | None = None
    if wants_block and inside_floor:
        clamp = (
            f"tier {tier}: a drop of {render} met the block threshold but lies at or inside "
            f"the measured noise floor ({thresholds.noise_floor:.5f} {thresholds.unit}), so "
            f"it cannot be distinguished from two identical runs. Downgraded to WARN"
        )

    if drop >= thresholds.warn_drop or significant:
        detail = (
            "inside the measured noise floor"
            if inside_floor
            else "beyond the measured noise floor but not distinguishable from zero"
        )
        return (
            Reason(
                code=f"tier{tier}_drop",
                verdict=VERDICT_WARN,
                tier=tier,
                message=f"{label} dropped by {render}, {detail}",
            ),
            clamp,
        )
    return None, clamp


def decide(
    comparison: Comparison,
    analysis: SliceAnalysis | None = None,
    *,
    policy: PolicyConfig,
) -> Decision:
    """PASS, WARN or BLOCK for one comparison, worst reason winning."""
    reasons: list[Reason] = []
    clamped: list[str] = []

    category = next(
        (item for item in comparison.category if item.grader_name == GRADER_CATEGORY), None
    )
    if category is not None:
        result = category.result
        reason, clamp = _judge_tier(
            tier=1,
            label="category pass rate",
            drop=-result.delta_pass_rate,
            significant=result.p_value < policy.alpha,
            thresholds=policy.tier1,
            policy=policy,
            render=f"{-result.delta_pass_rate * 100:.2f}pp ({-result.delta_cases} case(s))",
        )
        if reason is not None:
            reasons.append(reason)
        if clamp is not None:
            clamped.append(clamp)

    summary = comparison.summary
    if summary is not None and summary.result is not None:
        tier2 = summary.result
        reason, clamp = _judge_tier(
            tier=2,
            label="judged summary score",
            drop=-tier2.mean_difference,
            # The interval is the primary inference for the bootstrap, so that
            # is what "distinguishable from zero" means here.
            significant=tier2.excludes_zero,
            thresholds=policy.tier2,
            policy=policy,
            render=f"{-tier2.mean_difference:.3f} points",
        )
        if reason is not None:
            reasons.append(reason)
        if clamp is not None:
            clamped.append(clamp)

    for caveat in comparison.caveats:
        if caveat.code in policy.warn_on_caveats:
            reasons.append(
                Reason(code=caveat.code, verdict=VERDICT_WARN, tier=None, message=caveat.message)
            )

    if analysis is not None:
        reasons.extend(_slice_reasons(analysis, policy))

    return Decision(
        verdict=worst([reason.verdict for reason in reasons]),
        reasons=tuple(reasons),
        policy=policy,
        clamped=tuple(clamped),
    )


def _slice_reasons(analysis: SliceAnalysis, policy: PolicyConfig) -> list[Reason]:
    """Slices that survived the correction and got worse.

    Capped at `slice_max_verdict`, WARN by default. A slice result is a
    screening question over a subset, and on this dataset most slices sit
    under the size floor - gating a build on one would gate on the least
    reliable number in the report.
    """
    reasons: list[Reason] = []
    for outcome in analysis.outcomes:
        for tier in outcome.tiers:
            if tier.q_value is None or tier.q_value > analysis.fdr_alpha:
                continue
            if tier.effect is None or tier.effect >= 0:
                continue
            caveat = " (UNDERPOWERED: below the size floor)" if tier.underpowered_by_size else ""
            reasons.append(
                Reason(
                    code=f"slice_tier{tier.tier}_regression",
                    verdict=policy.slice_max_verdict,
                    tier=tier.tier,
                    message=(
                        f"{outcome.hypothesis.name} tier {tier.tier}: {tier.effect:+.4f} "
                        f"{tier.effect_unit}, q={tier.q_value:.4f} after correction across "
                        f"slices, n={tier.n}{caveat}"
                    ),
                )
            )
    return reasons
