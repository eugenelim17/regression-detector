"""Paired comparison of a baseline run against a candidate run.

Calibration measures how much a number moves on its own. This module asks
whether a number moved for a reason, and it is deliberately the only place
that compares two runs, so the preconditions for a comparison being meaningful
live in one place instead of being re-decided by each caller.

Three things shape everything here.

**The comparison is paired, on example ids.** The same emails appear on both
sides, so the between-case variance - some emails are simply harder - cancels
instead of being charged to the change under test. That is what makes a
96-case dataset able to see anything at all, and it is also why the pairing
is reported: a comparison that silently intersected two different case sets
would attribute the sample change to the prompt.

**The tiers are never combined.** A category pass rate and a 1-5 rubric mean
are different quantities measured by different tests, and a single
"did quality drop" number over both would hide which tier moved. They are
returned separately, in their own units, with their own p-values.

**An effect always travels with its p-value.** A significant result smaller
than the instrument's own noise floor is not a finding, and a large effect at
p = 0.4 on six discordant cases is not one either. Both failures look like
success if only one of the two numbers is reported, so neither is returned
without the other.

What this module does *not* do is decide that a delta is a regression. It
reports the effect, the uncertainty, and the measured thresholds the effect
should be read against; turning that into a build verdict is a separate
decision with its own policy.
"""

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from regressor.calibration import (
    SECTION_MDE,
    SECTION_NOISE_FLOOR,
    STATUS_MEASURED,
)
from regressor.dataset import SPLIT_HOLDOUT, GoldenExample
from regressor.graders import spec
from regressor.runner import STATUS_COMPLETE
from regressor.stats import (
    ALPHA,
    BOOTSTRAP_RESAMPLES,
    MIN_SAMPLE_FOR_SD,
    POWER,
    McNemarMde,
    McNemarResult,
    PairedBootstrapResult,
    mcnemar,
    mde_mcnemar,
    paired_bootstrap_difference,
)
from regressor.store import KIND_EVAL, ResultRow, RunRecord, Store

# The two graders a comparison tests. Named here rather than discovered from
# the registry because the *test* differs per grader - a pass/fail ratio takes
# McNemar and a 1-5 score takes the bootstrap - so adding a grader is not
# enough on its own to make it comparable.
GRADER_CATEGORY = "category_match"
GRADER_PARSE = "parse_valid"
GRADER_SUMMARY = "summary_quality"

# Tier-1 graders compared by McNemar: gated, deterministic, pass/fail.
MCNEMAR_GRADERS = (GRADER_CATEGORY, GRADER_PARSE)

SEVERITY_BLOCKS = "blocks"
SEVERITY_WARNS = "warns"

SCOPE_BOTH = "both"
SCOPE_TIER1 = "tier1"
SCOPE_TIER2 = "tier2"


class ComparisonError(ValueError):
    """A comparison was asked for that cannot be made to mean anything."""


@dataclass(frozen=True)
class Caveat:
    """Something true about this pair of runs that changes how to read it.

    Carried rather than printed, so that the same assessment can gate a build,
    appear in a report and be stored, without each caller re-deriving which
    differences between two runs matter.
    """

    code: str
    severity: str
    scope: str
    message: str

    @property
    def blocking(self) -> bool:
        return self.severity == SEVERITY_BLOCKS


def assess_comparability(baseline: RunRecord, candidate: RunRecord) -> tuple[Caveat, ...]:
    """Everything about this pair that bears on whether a delta means anything.

    Scope matters as much as severity. A changed judge rubric invalidates the
    tier-2 comparison and leaves tier 1 untouched, so recording it as a
    blanket failure would throw away a usable deterministic result; recording
    it as a warning would let a rubric edit be reported as a quality change.
    """
    caveats: list[Caveat] = []

    for label, record in (("baseline", baseline), ("candidate", candidate)):
        if record.status != STATUS_COMPLETE:
            caveats.append(
                Caveat(
                    code="incomplete_run",
                    severity=SEVERITY_BLOCKS,
                    scope=SCOPE_BOTH,
                    message=(
                        f"the {label} run {record.run_id} is {record.status}, not complete: it "
                        f"graded a subset of the cases, so its aggregates describe a different "
                        f"evaluation"
                    ),
                )
            )
        if record.kind != KIND_EVAL:
            caveats.append(
                Caveat(
                    code="not_an_eval_run",
                    severity=SEVERITY_WARNS,
                    scope=SCOPE_BOTH,
                    message=(
                        f"the {label} run {record.run_id} is kind={record.kind or 'unknown'}, "
                        f"not an eval run - a calibration repeat is a deliberate duplicate, so "
                        f"a delta against it is a draw from the instrument's noise"
                    ),
                )
            )
        if record.git_sha is not None and record.git_sha.endswith("-dirty"):
            caveats.append(
                Caveat(
                    code="dirty_tree",
                    severity=SEVERITY_WARNS,
                    scope=SCOPE_BOTH,
                    message=(
                        f"the {label} run was recorded from a dirty tree ({record.git_sha}), so "
                        f"its sha does not name the code that produced it"
                    ),
                )
            )

    prompt_changed = baseline.prompt_hash != candidate.prompt_hash
    model_changed = baseline.model_snapshot != candidate.model_snapshot

    if not prompt_changed and not model_changed:
        caveats.append(
            Caveat(
                code="nothing_changed",
                severity=SEVERITY_WARNS,
                scope=SCOPE_BOTH,
                message=(
                    "both runs used the same prompt hash and the same model snapshot, so any "
                    "delta here is the instrument's own noise rather than an effect - which is "
                    "what `calibrate noise-floor` measures deliberately"
                ),
            )
        )
    if prompt_changed and model_changed:
        caveats.append(
            Caveat(
                code="two_variables_changed",
                severity=SEVERITY_WARNS,
                scope=SCOPE_BOTH,
                message=(
                    f"the prompt and the model both changed ({baseline.model_snapshot} -> "
                    f"{candidate.model_snapshot}), so a delta cannot be attributed to either"
                ),
            )
        )
    if baseline.dataset_hash != candidate.dataset_hash:
        caveats.append(
            Caveat(
                code="dataset_changed",
                severity=SEVERITY_WARNS,
                scope=SCOPE_BOTH,
                message=(
                    "the two runs covered different case sets, so the pairing below is their "
                    "overlap and the unpaired cases are excluded rather than scored"
                ),
            )
        )

    if baseline.judge_snapshot is None or candidate.judge_snapshot is None:
        caveats.append(
            Caveat(
                code="judge_absent",
                severity=SEVERITY_BLOCKS,
                scope=SCOPE_TIER2,
                message="at least one run was not judged, so there is no tier-2 comparison",
            )
        )
    else:
        if baseline.judge_snapshot != candidate.judge_snapshot:
            caveats.append(
                Caveat(
                    code="judge_changed",
                    severity=SEVERITY_BLOCKS,
                    scope=SCOPE_TIER2,
                    message=(
                        f"the judge snapshot changed ({baseline.judge_snapshot} -> "
                        f"{candidate.judge_snapshot}): per CLAUDE.md that is a tier-2 baseline "
                        f"reset, not a quality change"
                    ),
                )
            )
        if baseline.rubric_hash != candidate.rubric_hash:
            caveats.append(
                Caveat(
                    code="rubric_changed",
                    severity=SEVERITY_BLOCKS,
                    scope=SCOPE_TIER2,
                    message=(
                        "the judge rubric changed, so the two sides were scored against "
                        "different definitions of quality: a tier-2 baseline reset, not a "
                        "quality change"
                    ),
                )
            )

    return tuple(caveats)


@dataclass(frozen=True)
class Pairing:
    """One grader's rows from two runs, matched on example id.

    `baseline_only` and `candidate_only` are part of the result rather than
    discarded. A case that one run scored and the other did not is a fact about
    coverage - a judge call that failed, a reference summary added since - and
    silently intersecting would let coverage loss read as a quality change.
    """

    grader_name: str
    example_ids: tuple[str, ...]
    baseline_scores: tuple[float, ...]
    candidate_scores: tuple[float, ...]
    baseline_passed: tuple[bool, ...]
    candidate_passed: tuple[bool, ...]
    baseline_only: tuple[str, ...]
    candidate_only: tuple[str, ...]

    @property
    def n_pairs(self) -> int:
        return len(self.example_ids)


def _one_row_per_example(
    rows: Iterable[ResultRow], *, label: str, grader: str
) -> dict[str, ResultRow]:
    """Index rows by example id, refusing repeated samples.

    `--samples N` records N measurements of one email. Those are repeated
    observations of a single case, not independent pairs, so feeding them to a
    paired test as separate units would multiply n by N and shrink every
    p-value by roughly sqrt(N) - manufacturing significance out of resampling
    the same email. Collapsing them is defensible but it is a modelling
    decision with more than one right answer, so it is refused here rather
    than made silently.
    """
    indexed: dict[str, ResultRow] = {}
    for row in rows:
        if row.example_id in indexed:
            raise ComparisonError(
                f"the {label} run has more than one sample of {row.example_id} for "
                f"{grader!r}. Repeated samples of one case are not independent pairs: "
                f"treating them as such would inflate n and understate every p-value. "
                f"Compare single-sample runs, or aggregate the samples deliberately first"
            )
        indexed[row.example_id] = row
    return indexed


def pair_grader(
    baseline_rows: Iterable[ResultRow],
    candidate_rows: Iterable[ResultRow],
    *,
    grader_name: str,
) -> Pairing:
    """Match two runs' rows for one grader on example id, in a stable order."""
    first = _one_row_per_example(baseline_rows, label="baseline", grader=grader_name)
    second = _one_row_per_example(candidate_rows, label="candidate", grader=grader_name)

    shared = sorted(set(first) & set(second))
    return Pairing(
        grader_name=grader_name,
        example_ids=tuple(shared),
        baseline_scores=tuple(first[key].score for key in shared),
        candidate_scores=tuple(second[key].score for key in shared),
        baseline_passed=tuple(first[key].passed for key in shared),
        candidate_passed=tuple(second[key].passed for key in shared),
        baseline_only=tuple(sorted(set(first) - set(second))),
        candidate_only=tuple(sorted(set(second) - set(first))),
    )


@dataclass(frozen=True)
class CategoryComparison:
    """A tier-1 grader's paired comparison, with the flipped cases named.

    The ids are the point. A p-value says a change happened; `newly_broken`
    says which emails stopped working, which is the only form in which the
    result can be acted on.
    """

    grader_name: str
    tier: int
    pairing: Pairing
    result: McNemarResult
    newly_broken: tuple[str, ...]
    newly_fixed: tuple[str, ...]
    remeasured_mde: McNemarMde | None


@dataclass(frozen=True)
class SummaryComparison:
    """The tier-2 paired bootstrap, or the reason there isn't one."""

    grader_name: str
    tier: int
    pairing: Pairing | None
    result: PairedBootstrapResult | None
    absent_reason: str | None
    # The cases that got *worse*, worst first, and only those. A mean
    # difference of -0.05 made of forty unchanged cases and one collapse is a
    # different finding from the same mean spread evenly, and only the per-case
    # view separates them. Improvements are deliberately not mixed in: a list
    # that silently fills with gains once the drops run out would read as
    # "here is the damage" while showing the opposite.
    largest_drops: tuple[tuple[str, float], ...]
    # How many cases moved at all, in each direction. The drop list is capped,
    # so without these a reader cannot tell a truncated list from a complete
    # one.
    cases_worse: int
    cases_better: int


def compare_category_tier(
    pairing: Pairing,
    *,
    alpha: float = ALPHA,
    power: float = POWER,
) -> CategoryComparison:
    """McNemar on one tier-1 grader, with the MDE re-derived from this pair.

    The re-derivation is the point of doing it here rather than quoting the
    stored MDE. A stored tier-1 MDE assumes a discordant rate, because the real
    one cannot be known before the change exists; this pair *is* the change, so
    its discordant rate is measurable, and the MDE computed from it is the
    first honest statement of what this comparison could have detected.
    """
    if pairing.n_pairs == 0:
        raise ComparisonError(
            f"no example id appears in both runs for {pairing.grader_name!r}, so there is "
            f"nothing to pair"
        )

    both_pass = newly_broken = newly_fixed = both_fail = 0
    broken: list[str] = []
    fixed: list[str] = []
    for example_id, before, after in zip(
        pairing.example_ids, pairing.baseline_passed, pairing.candidate_passed, strict=True
    ):
        if before and after:
            both_pass += 1
        elif before and not after:
            newly_broken += 1
            broken.append(example_id)
        elif not before and after:
            newly_fixed += 1
            fixed.append(example_id)
        else:
            both_fail += 1

    result = mcnemar(
        both_pass=both_pass,
        newly_broken=newly_broken,
        newly_fixed=newly_fixed,
        both_fail=both_fail,
        alpha=alpha,
    )

    remeasured: McNemarMde | None = None
    if result.discordant_rate > 0.0:
        remeasured = mde_mcnemar(
            pairing.n_pairs,
            pass_rate=result.baseline_pass_rate,
            discordant_rate=result.discordant_rate,
            alpha=alpha,
            power=power,
            source=(
                f"measured from this pair: {result.discordant} of {pairing.n_pairs} case(s) "
                f"changed verdict"
            ),
        )

    return CategoryComparison(
        grader_name=pairing.grader_name,
        tier=spec(pairing.grader_name).tier,
        pairing=pairing,
        result=result,
        newly_broken=tuple(broken),
        newly_fixed=tuple(fixed),
        remeasured_mde=remeasured,
    )


def compare_summary_tier(
    pairing: Pairing,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    confidence: float = 0.95,
    seed: int = 0,
    worst: int = 5,
) -> SummaryComparison:
    """Paired bootstrap on tier-2 score differences.

    Refuses to produce a result below `MIN_SAMPLE_FOR_SD` pairs. A single pair
    has no sampling distribution - every resample is the same point - so the
    interval collapses onto the observed difference and excludes zero
    whenever that difference is non-zero, and the achieved significance level
    comes back as 0 or 1 by construction rather than by evidence. Left
    unguarded, one judged case that moved a point produces a confident
    interval that the decision policy reads as significant, and a build fails
    on one email. The guard lives here, where the statistic is computed,
    rather than in each caller: the slice analysis had its own copy and the
    whole-dataset path did not, which is exactly how one of them stayed
    broken.
    """
    tier = spec(pairing.grader_name).tier
    if pairing.n_pairs == 0:
        return SummaryComparison(
            grader_name=pairing.grader_name,
            tier=tier,
            pairing=pairing,
            result=None,
            absent_reason=(
                "no case carries a judged score in both runs, so there is no tier-2 pair - "
                "a missing reference summary is a property of the dataset, not a quality change"
            ),
            largest_drops=(),
            cases_worse=0,
            cases_better=0,
        )
    if pairing.n_pairs < MIN_SAMPLE_FOR_SD:
        return SummaryComparison(
            grader_name=pairing.grader_name,
            tier=tier,
            pairing=pairing,
            result=None,
            absent_reason=(
                f"{pairing.n_pairs} judged pair(s): a paired bootstrap needs at least "
                f"{MIN_SAMPLE_FOR_SD}, because one pair has no sampling distribution and its "
                f"interval and p-value would be decided by construction rather than by "
                f"evidence"
            ),
            largest_drops=(),
            cases_worse=0,
            cases_better=0,
        )

    result = paired_bootstrap_difference(
        pairing.baseline_scores,
        pairing.candidate_scores,
        resamples=resamples,
        confidence=confidence,
        seed=seed,
    )
    moves = [
        (example_id, after - before)
        for example_id, before, after in zip(
            pairing.example_ids,
            pairing.baseline_scores,
            pairing.candidate_scores,
            strict=True,
        )
        if after != before
    ]
    drops = sorted((move for move in moves if move[1] < 0), key=lambda pair: pair[1])
    return SummaryComparison(
        grader_name=pairing.grader_name,
        tier=tier,
        pairing=pairing,
        result=result,
        absent_reason=None,
        largest_drops=tuple(drops[:worst]),
        cases_worse=len(drops),
        cases_better=sum(1 for move in moves if move[1] > 0),
    )


@dataclass(frozen=True)
class CalibrationThresholds:
    """The measured properties a delta has to be read against.

    Loaded from `reports/calibration.json` rather than written here as
    constants, because a threshold picked as a round number is the thing
    CLAUDE.md forbids: 5% looks principled and says nothing about whether this
    instrument can resolve 5%. Every field is optional, and an absent one is
    recorded in `absent` rather than defaulted - a comparison with no measured
    floor is still worth reporting, but it must not be reported as though the
    floor were zero.
    """

    tier1_noise_span: float | None
    tier1_noise_sd: float | None
    tier1_stored_mde: float | None
    tier1_min_flips: int | None
    tier2_noise_span: float | None
    tier2_judge_run_sd: float | None
    tier2_stored_mde: float | None
    noise_floor_measured_at: str | None
    mde_measured_at: str | None
    absent: tuple[str, ...]


def _measured_section(report: Mapping[str, Any], name: str) -> Mapping[str, Any] | None:
    """A section's payload, but only if it was actually measured.

    An `unmeasured` section carries its reason and the command that would fix
    it, not a number. Reading values out of one would turn "nobody has run
    this yet" into a threshold of zero.
    """
    section = report.get("sections", {}).get(name)
    if not isinstance(section, Mapping):
        return None
    if section.get("status") != STATUS_MEASURED:
        return None
    return section


def thresholds_from_report(report: Mapping[str, Any]) -> CalibrationThresholds:
    """Pull the measured noise floor and MDEs out of a calibration report."""
    absent: list[str] = []
    noise = _measured_section(report, SECTION_NOISE_FLOOR)
    mde = _measured_section(report, SECTION_MDE)

    def noise_for(grader: str, field: str) -> float | None:
        if noise is None:
            return None
        grader_payload = noise.get("graders", {}).get(grader)
        if not isinstance(grader_payload, Mapping):
            return None
        value = grader_payload.get(field)
        return float(value) if isinstance(value, int | float) else None

    def mde_for(tier_key: str, field: str) -> Any:
        if mde is None:
            return None
        tier_payload = mde.get(tier_key)
        if not isinstance(tier_payload, Mapping):
            return None
        return tier_payload.get(field)

    if noise is None:
        absent.append(
            "noise_floor: no measured floor, so no delta can be told from the instrument "
            "- run `regressor calibrate noise-floor`"
        )
    if mde is None:
        absent.append("mde: no stored minimum detectable effect - run `regressor calibrate mde`")

    tier1_mde = mde_for("tier1_category", "mde_pass_rate_points")
    tier2_mde = mde_for("tier2_summary", "mde_rubric_points")
    min_flips = mde_for("tier1_category", "min_flips_for_significance")
    judge_sd = mde_for("tier2_summary", "judge_run_sd")

    return CalibrationThresholds(
        tier1_noise_span=noise_for(GRADER_CATEGORY, "span"),
        tier1_noise_sd=noise_for(GRADER_CATEGORY, "sd"),
        tier1_stored_mde=float(tier1_mde) if isinstance(tier1_mde, int | float) else None,
        tier1_min_flips=int(min_flips) if isinstance(min_flips, int) else None,
        tier2_noise_span=noise_for(GRADER_SUMMARY, "span"),
        tier2_judge_run_sd=float(judge_sd) if isinstance(judge_sd, int | float) else None,
        tier2_stored_mde=float(tier2_mde) if isinstance(tier2_mde, int | float) else None,
        noise_floor_measured_at=(
            str(noise.get("measured_at")) if noise and noise.get("measured_at") else None
        ),
        mde_measured_at=(str(mde.get("measured_at")) if mde and mde.get("measured_at") else None),
        absent=tuple(absent),
    )


@dataclass(frozen=True)
class Comparison:
    """Everything one paired comparison produced.

    Deliberately inert: it holds the effects, the uncertainty and the measured
    thresholds, and decides nothing. Whether a delta fails a build depends on
    policy - which tiers gate, what a warning costs, whether a blocked tier is
    fatal or merely unreported - and burying that policy in the thing that
    computes the statistics is how a threshold ends up unreviewable.
    """

    baseline: RunRecord
    candidate: RunRecord
    caveats: tuple[Caveat, ...]
    category: tuple[CategoryComparison, ...]
    summary: SummaryComparison | None
    thresholds: CalibrationThresholds
    alpha: float
    power: float

    def blocking(self, scope: str) -> tuple[Caveat, ...]:
        """Blocking caveats that apply to `scope`, including whole-run ones."""
        return tuple(
            caveat
            for caveat in self.caveats
            if caveat.blocking and caveat.scope in (SCOPE_BOTH, scope)
        )

    def exceeds_tier1_noise(self) -> bool | None:
        """Whether the tier-1 effect is larger than the measured floor's span.

        None when no floor has been measured, which is not the same as False.
        An effect inside the span is indistinguishable from two identical runs
        disagreeing with each other, however small its p-value.
        """
        span = self.thresholds.tier1_noise_span
        if span is None:
            return None
        category = next(
            (item for item in self.category if item.grader_name == GRADER_CATEGORY), None
        )
        if category is None:
            return None
        return abs(category.result.delta_pass_rate) > span

    def exceeds_tier2_noise(self) -> bool | None:
        """Whether the tier-2 effect is larger than the judge's own drift."""
        span = self.thresholds.tier2_noise_span
        if span is None or self.summary is None or self.summary.result is None:
            return None
        return abs(self.summary.result.mean_difference) > span


def compare_runs(
    store: Store,
    *,
    baseline_id: str,
    candidate_id: str,
    report: Mapping[str, Any] | None = None,
    alpha: float = ALPHA,
    power: float = POWER,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 0,
) -> Comparison:
    """Compare two recorded runs, tier by tier.

    Tier 2 is attempted only when nothing blocks it. A changed rubric or judge
    snapshot means the two sides were scored against different definitions of
    quality, and running the bootstrap anyway would produce a confident
    interval around an artefact.
    """
    baseline = store.fetch_run(baseline_id)
    if baseline is None:
        raise ComparisonError(f"no run recorded with id {baseline_id!r}")
    candidate = store.fetch_run(candidate_id)
    if candidate is None:
        raise ComparisonError(f"no run recorded with id {candidate_id!r}")
    if baseline_id == candidate_id:
        raise ComparisonError(
            f"{baseline_id} cannot be compared with itself: every pair would be concordant "
            f"by construction and the result would read as proof of no regression"
        )

    caveats = assess_comparability(baseline, candidate)
    blocking_both = tuple(
        caveat for caveat in caveats if caveat.blocking and caveat.scope == SCOPE_BOTH
    )
    if blocking_both:
        raise ComparisonError(
            "these runs cannot be compared: "
            + "; ".join(caveat.message for caveat in blocking_both)
        )

    category: list[CategoryComparison] = []
    for grader_name in MCNEMAR_GRADERS:
        pairing = pair_grader(
            store.fetch_results(baseline_id, grader_name),
            store.fetch_results(candidate_id, grader_name),
            grader_name=grader_name,
        )
        if pairing.n_pairs == 0:
            continue
        category.append(compare_category_tier(pairing, alpha=alpha, power=power))

    summary: SummaryComparison | None = None
    tier2_blocked = tuple(
        caveat for caveat in caveats if caveat.blocking and caveat.scope == SCOPE_TIER2
    )
    if tier2_blocked:
        summary = SummaryComparison(
            grader_name=GRADER_SUMMARY,
            tier=spec(GRADER_SUMMARY).tier,
            pairing=None,
            result=None,
            absent_reason="; ".join(caveat.message for caveat in tier2_blocked),
            largest_drops=(),
            cases_worse=0,
            cases_better=0,
        )
    else:
        summary = compare_summary_tier(
            pair_grader(
                store.fetch_results(baseline_id, GRADER_SUMMARY),
                store.fetch_results(candidate_id, GRADER_SUMMARY),
                grader_name=GRADER_SUMMARY,
            ),
            resamples=resamples,
            seed=seed,
        )

    return Comparison(
        baseline=baseline,
        candidate=candidate,
        caveats=caveats,
        category=tuple(category),
        summary=summary,
        thresholds=thresholds_from_report(report or {}),
        alpha=alpha,
        power=power,
    )


# --- per-case diff ----------------------------------------------------------
#
# A verdict says whether to look; this says where. Every row above is an
# aggregate, and an aggregate cannot be acted on: "tier 1 fell 8.3pp" tells a
# reviewer nothing about whether the prompt broke refund emails or started
# answering in the wrong language. The outputs themselves do.

CHANGE_BROKEN = "tier1_broken"
CHANGE_FIXED = "tier1_fixed"
CHANGE_SCORE_DROP = "tier2_drop"
CHANGE_SCORE_GAIN = "tier2_gain"

# Order a reviewer wants: what broke, then what got worse, then what improved.
_CHANGE_ORDER = {
    CHANGE_BROKEN: 0,
    CHANGE_SCORE_DROP: 1,
    CHANGE_FIXED: 2,
    CHANGE_SCORE_GAIN: 3,
}


@dataclass(frozen=True)
class OutputDiff:
    """One case's two outputs, with the label they were scored against.

    The expected category travels with the pair because a category flip is
    only legible beside it: `billing -> general` is a break when the label is
    billing and a *fix* when the label is general, and the two look identical
    without it. `acceptable_categories` comes too, since a case with a
    defensible second routing was never scored wrong for taking it.
    """

    example_id: str
    change: str
    expected_category: str | None
    acceptable_categories: tuple[str, ...]
    # The first words of the email, so a reader can tell what kind of case this
    # is without opening the dataset. Bounded rather than whole: the document
    # this ends up in is uploaded as a build artifact and posted to Slack, and
    # an unbounded copy would put the authored dataset in both on every run.
    input_excerpt: str | None
    before_category: str | None
    after_category: str | None
    before_summary: str | None
    after_summary: str | None
    before_score: float | None
    after_score: float | None
    before_reason: str | None
    after_reason: str | None
    in_holdout: bool

    @property
    def category_changed(self) -> bool:
        return self.before_category != self.after_category

    @property
    def summary_changed(self) -> bool:
        return self.before_summary != self.after_summary


def _parse_output(raw: str | None) -> tuple[str | None, str | None]:
    """Pull the category and summary out of a stored response body.

    A row whose body is absent or unparsable is a real state - the run records
    failures rather than dropping them - so it returns None rather than
    raising. A diff that refused to render because one side failed to parse
    would hide the most interesting case in the comparison.
    """
    if not raw:
        return None, None
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None, None
    if not isinstance(payload, Mapping):
        return None, None
    category = payload.get("category")
    summary = payload.get("summary")
    return (
        str(category) if isinstance(category, str) else None,
        str(summary) if isinstance(summary, str) else None,
    )


def _by_example(rows: Iterable[ResultRow]) -> dict[str, ResultRow]:
    return {row.example_id: row for row in rows}


# Enough of the email to recognise the case, and no more. See `input_excerpt`.
INPUT_EXCERPT_CHARS = 400


def _excerpt(example: GoldenExample | None) -> str | None:
    if example is None:
        return None
    subject = f"{example.email_subject}: " if example.email_subject else ""
    collapsed = " ".join(f"{subject}{example.email_body}".split())
    if len(collapsed) <= INPUT_EXCERPT_CHARS:
        return collapsed
    return collapsed[: INPUT_EXCERPT_CHARS - 1].rstrip() + "…"


def flipped_outputs(
    store: Store,
    comparison: Comparison,
    *,
    examples: Sequence[GoldenExample] = (),
    limit: int | None = None,
) -> tuple[OutputDiff, ...]:
    """Before-and-after outputs for every case whose verdict or score moved.

    Deliberately includes the fixes as well as the breaks. A prompt edit that
    repairs six cases and breaks six has a flat pass rate and is not a neutral
    change: it swapped which inputs work, and only the per-case view shows
    that. Reporting the breaks alone would present it as nothing happening.
    """
    labels = {example.id: example for example in examples}

    category_before = _by_example(store.fetch_results(comparison.baseline.run_id, GRADER_CATEGORY))
    category_after = _by_example(store.fetch_results(comparison.candidate.run_id, GRADER_CATEGORY))
    summary_before = _by_example(store.fetch_results(comparison.baseline.run_id, GRADER_SUMMARY))
    summary_after = _by_example(store.fetch_results(comparison.candidate.run_id, GRADER_SUMMARY))

    changes: dict[str, str] = {}
    for item in comparison.category:
        if item.grader_name != GRADER_CATEGORY:
            continue
        for example_id in item.newly_broken:
            changes[example_id] = CHANGE_BROKEN
        for example_id in item.newly_fixed:
            changes[example_id] = CHANGE_FIXED

    summary_comparison = comparison.summary
    if summary_comparison is not None and summary_comparison.pairing is not None:
        pairing = summary_comparison.pairing
        for example_id, before, after in zip(
            pairing.example_ids, pairing.baseline_scores, pairing.candidate_scores, strict=True
        ):
            if after == before:
                continue
            # A category flip is the louder fact about the same case, so it
            # wins the label rather than being overwritten by a score move.
            changes.setdefault(
                example_id, CHANGE_SCORE_DROP if after < before else CHANGE_SCORE_GAIN
            )

    diffs: list[OutputDiff] = []
    for example_id, change in changes.items():
        before_row = category_before.get(example_id) or summary_before.get(example_id)
        after_row = category_after.get(example_id) or summary_after.get(example_id)
        before_category, before_summary = _parse_output(
            before_row.raw_output if before_row else None
        )
        after_category, after_summary = _parse_output(after_row.raw_output if after_row else None)
        judged_before = summary_before.get(example_id)
        judged_after = summary_after.get(example_id)
        example = labels.get(example_id)
        diffs.append(
            OutputDiff(
                example_id=example_id,
                change=change,
                expected_category=example.expected_category if example else None,
                acceptable_categories=tuple(example.acceptable_categories) if example else (),
                input_excerpt=_excerpt(example),
                before_category=before_category,
                after_category=after_category,
                before_summary=before_summary,
                after_summary=after_summary,
                before_score=judged_before.score if judged_before else None,
                after_score=judged_after.score if judged_after else None,
                before_reason=judged_before.reason if judged_before else None,
                after_reason=judged_after.reason if judged_after else None,
                in_holdout=bool(example and example.split == SPLIT_HOLDOUT),
            )
        )

    diffs.sort(key=lambda diff: (_CHANGE_ORDER[diff.change], diff.example_id))
    return tuple(diffs[:limit]) if limit is not None else tuple(diffs)


def _identity_payload(record: RunRecord) -> dict[str, Any]:
    return {
        "run_id": record.run_id,
        "prompt_id": record.prompt_id,
        "prompt_hash": record.prompt_hash,
        "model_snapshot": record.model_snapshot,
        "judge_snapshot": record.judge_snapshot,
        "rubric_hash": record.rubric_hash,
        "dataset_hash": record.dataset_hash,
        "git_sha": record.git_sha,
        "started_at": record.started_at,
    }


def comparison_payload(comparison: Comparison, diffs: Sequence[OutputDiff] = ()) -> dict[str, Any]:
    """Report-shaped view of one comparison, tiers kept separate."""
    return {
        # Identity, both sides, every field a delta could be attributed to.
        # `dataset_hash` and `rubric_hash` are here because a report that
        # named the prompt and the two model snapshots but not the case set or
        # the rubric would let two of the four things that invalidate a
        # comparison change invisibly.
        "baseline": _identity_payload(comparison.baseline),
        "candidate": _identity_payload(comparison.candidate),
        "alpha": comparison.alpha,
        "power": comparison.power,
        "caveats": [
            {
                "code": caveat.code,
                "severity": caveat.severity,
                "scope": caveat.scope,
                "message": caveat.message,
            }
            for caveat in comparison.caveats
        ],
        "tier1": [
            {
                "grader": item.grader_name,
                "tier": item.tier,
                "n_pairs": item.result.n_pairs,
                "test": item.result.test,
                "both_pass": item.result.both_pass,
                "newly_broken": item.result.newly_broken,
                "newly_fixed": item.result.newly_fixed,
                "both_fail": item.result.both_fail,
                "baseline_pass_rate": item.result.baseline_pass_rate,
                "candidate_pass_rate": item.result.candidate_pass_rate,
                "delta_pass_rate": item.result.delta_pass_rate,
                "delta_cases": item.result.delta_cases,
                "p_value": item.result.p_value,
                "discordant_rate": item.result.discordant_rate,
                "odds_ratio": item.result.odds_ratio,
                "underpowered": item.result.underpowered,
                "min_flips_for_significance": item.result.min_flips_for_significance,
                "newly_broken_ids": list(item.newly_broken),
                "newly_fixed_ids": list(item.newly_fixed),
                "remeasured_mde": (
                    None
                    if item.remeasured_mde is None
                    else {
                        "effect_pass_rate_points": item.remeasured_mde.effect_pass_rate_points,
                        "discordant_rate": item.remeasured_mde.discordant_rate,
                        "discordant_rate_source": item.remeasured_mde.discordant_rate_source,
                        "note": item.remeasured_mde.note,
                    }
                ),
                "exceeds_measured_noise_floor": (
                    comparison.exceeds_tier1_noise()
                    if item.grader_name == GRADER_CATEGORY
                    else None
                ),
            }
            for item in comparison.category
        ],
        "tier2": _tier2_payload(comparison),
        "thresholds": {
            "tier1_noise_span": comparison.thresholds.tier1_noise_span,
            "tier1_stored_mde": comparison.thresholds.tier1_stored_mde,
            "tier2_noise_span": comparison.thresholds.tier2_noise_span,
            "tier2_stored_mde": comparison.thresholds.tier2_stored_mde,
            "absent": list(comparison.thresholds.absent),
        },
        "flipped": [
            {
                "example_id": diff.example_id,
                "change": diff.change,
                "expected_category": diff.expected_category,
                "acceptable_categories": list(diff.acceptable_categories),
                "input_excerpt": diff.input_excerpt,
                "before": {
                    "category": diff.before_category,
                    "summary": diff.before_summary,
                    "judged_score": diff.before_score,
                    "judge_reason": diff.before_reason,
                },
                "after": {
                    "category": diff.after_category,
                    "summary": diff.after_summary,
                    "judged_score": diff.after_score,
                    "judge_reason": diff.after_reason,
                },
                "in_holdout": diff.in_holdout,
            }
            for diff in diffs
        ],
    }


def _tier2_payload(comparison: Comparison) -> dict[str, Any] | None:
    summary = comparison.summary
    if summary is None:
        return None
    if summary.result is None:
        return {
            "grader": summary.grader_name,
            "tier": summary.tier,
            "absent_reason": summary.absent_reason,
        }
    result = summary.result
    return {
        "grader": summary.grader_name,
        "tier": summary.tier,
        "n": result.n,
        "test": "paired bootstrap",
        "resamples": result.resamples,
        "baseline_mean": result.baseline_mean,
        "candidate_mean": result.candidate_mean,
        "mean_difference": result.mean_difference,
        "ci_low": result.ci_low,
        "ci_high": result.ci_high,
        "confidence": result.confidence,
        "p_value": result.p_value,
        "standardised_effect": result.standardised_effect,
        "excludes_zero": result.excludes_zero,
        "cases_worse": summary.cases_worse,
        "cases_better": summary.cases_better,
        "largest_drops": [
            {"example_id": name, "delta": delta} for name, delta in summary.largest_drops
        ],
        "exceeds_measured_noise_floor": comparison.exceeds_tier2_noise(),
    }
