"""Per-slice comparison, corrected for testing more than one thing.

A whole-dataset delta can be flat while a specific kind of input has fallen
apart, so the same two tests are run again inside each pre-registered slice.
That multiplies the number of questions asked, and asking fourteen questions
at alpha = 0.05 finds something about half the time on data where nothing
changed - so the slice p-values are corrected for multiplicity with
Benjamini-Hochberg and reported as q-values.

**Pre-registered means derived from the dataset, never from the scores.**
`pre_registered_slices` is a function of the cases alone: the registered slice
vocabulary, the four categories, the three difficulty levels, in a fixed
order. Nothing here looks at a result before deciding what to test, because a
slice chosen after seeing where the delta landed is not a hypothesis - it is
the delta, restated, and its p-value means nothing.

Three properties of this particular dataset shape the implementation, and all
three are documented in the README as things a slice analysis must not get
wrong.

**Identical slices are one hypothesis.** `difficulty: hard` was defined as "a
second category is defensible", which is the definition of the `ambiguous`
tag, so the two select the same rows - 22 of the 96 dev cases. Putting both
through one correction would count a single question twice, inflating the
family size and letting one finding appear as two. They are collapsed, and the
collapse is reported.

**Empty slices are excluded, not tested.** `typos` and `sarcastic` are
registered tags with no cases. A test over zero rows is not a null result.

**Small slices are reported, never concluded from.** `uninformative_subject`
has nine dev cases and `mixed_language` two. The tests still run, because an
effect visible at n = 9 is worth seeing, but anything under `MIN_SLICE_N` is
flagged loudly enough that it cannot be quoted as a finding by accident.

The two tiers are corrected separately. A pass-rate change in percentage
points and a rubric-score change in points out of five are different
quantities measured by different tests, and pooling them into one family would
let the number of judged slices change the significance of a category result.
The whole-dataset comparison is not in either family: it is the primary
analysis, and penalising it for the exploratory questions asked beside it
would be backwards.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from regressor.compare import (
    GRADER_CATEGORY,
    GRADER_SUMMARY,
    SCOPE_TIER2,
    CategoryComparison,
    Caveat,
    ComparisonError,
    SummaryComparison,
    assess_comparability,
    compare_category_tier,
    compare_summary_tier,
    pair_grader,
)
from regressor.contracts import CATEGORIES
from regressor.dataset import DIFFICULTIES, SLICES, GoldenExample
from regressor.stats import (
    ALPHA,
    BOOTSTRAP_RESAMPLES,
    FDR_ALPHA,
    MIN_SAMPLE_FOR_SD,
    MIN_SLICE_N,
    POWER,
    FdrCorrection,
    benjamini_hochberg,
)
from regressor.store import ResultRow, Store

FAMILY_SLICE = "slice"
FAMILY_CATEGORY = "category"
FAMILY_DIFFICULTY = "difficulty"

# The suppression below is for ruff's hardcoded-password rule, which matches
# the word "pass" in this unit label. It is a unit, not a credential.
UNIT_PASS_RATE_POINTS = "percentage points of pass rate"  # noqa: S105
UNIT_RUBRIC_POINTS = "rubric points out of five"


@dataclass(frozen=True)
class SliceDefinition:
    """One pre-registered grouping of cases, and the ids in it."""

    name: str
    family: str
    label: str
    example_ids: frozenset[str]

    @property
    def size(self) -> int:
        return len(self.example_ids)


def pre_registered_slices(examples: Sequence[GoldenExample]) -> tuple[SliceDefinition, ...]:
    """Every slice to test, in a fixed order, from the cases alone.

    The order is the registered vocabularies' own order rather than anything
    derived from the data, so the same dataset always produces the same list
    and a reviewer can check it against the README without running anything.
    """
    definitions: list[SliceDefinition] = []
    for tag in SLICES:
        definitions.append(
            SliceDefinition(
                name=f"{FAMILY_SLICE}:{tag}",
                family=FAMILY_SLICE,
                label=tag,
                example_ids=frozenset(
                    example.id for example in examples if tag in (example.slices or ())
                ),
            )
        )
    for category in CATEGORIES:
        definitions.append(
            SliceDefinition(
                name=f"{FAMILY_CATEGORY}:{category}",
                family=FAMILY_CATEGORY,
                label=category,
                example_ids=frozenset(
                    example.id for example in examples if example.expected_category == category
                ),
            )
        )
    for difficulty in DIFFICULTIES:
        definitions.append(
            SliceDefinition(
                name=f"{FAMILY_DIFFICULTY}:{difficulty}",
                family=FAMILY_DIFFICULTY,
                label=difficulty,
                example_ids=frozenset(
                    example.id for example in examples if example.difficulty == difficulty
                ),
            )
        )
    return tuple(definitions)


@dataclass(frozen=True)
class SliceHypothesis:
    """A distinct set of rows to test, with every name that selects it.

    More than one name means two pre-registered slices turned out to be the
    same rows. They are one question, and the extra names are kept so the
    report can say which definitions coincided rather than silently dropping
    one.
    """

    names: tuple[str, ...]
    example_ids: frozenset[str]

    @property
    def name(self) -> str:
        return self.names[0]

    @property
    def aliases(self) -> tuple[str, ...]:
        return self.names[1:]

    @property
    def size(self) -> int:
        return len(self.example_ids)


def collapse_identical(
    definitions: Iterable[SliceDefinition],
) -> tuple[tuple[SliceHypothesis, ...], tuple[tuple[str, str], ...]]:
    """Group definitions by membership, and report what was excluded.

    Returns the distinct hypotheses and the slices left out, each with its
    reason. An empty slice is left out because a test over zero rows is not a
    null result - counting it would enlarge the correction family while
    contributing no information, making every real slice harder to detect.
    """
    by_members: dict[frozenset[str], list[str]] = {}
    excluded: list[tuple[str, str]] = []
    for definition in definitions:
        if not definition.example_ids:
            excluded.append(
                (
                    definition.name,
                    "no cases carry this tag, so there is nothing to test - it is a "
                    "registered label with no members, not a null result",
                )
            )
            continue
        by_members.setdefault(definition.example_ids, []).append(definition.name)
    hypotheses = tuple(
        SliceHypothesis(names=tuple(names), example_ids=members)
        for members, names in by_members.items()
    )
    return hypotheses, tuple(excluded)


@dataclass(frozen=True)
class SliceTierResult:
    """One tier's test inside one slice, with its corrected q-value."""

    tier: int
    grader_name: str
    n: int
    p_value: float | None
    q_value: float | None
    effect: float | None
    effect_unit: str
    absent_reason: str | None
    # Two separate kinds of "do not conclude from this". Size is the blanket
    # rule; discordant count is the harder floor that a slice can fail even
    # with plenty of cases, because McNemar turns on how many cases *flip*.
    underpowered_by_size: bool
    underpowered_by_flips: bool | None
    detail: CategoryComparison | SummaryComparison | None

    @property
    def tested(self) -> bool:
        return self.p_value is not None


@dataclass(frozen=True)
class SliceOutcome:
    hypothesis: SliceHypothesis
    tiers: tuple[SliceTierResult, ...]

    def tier(self, number: int) -> SliceTierResult | None:
        return next((item for item in self.tiers if item.tier == number), None)


@dataclass(frozen=True)
class SliceAnalysis:
    """Every slice result, corrected, with what was left out and why."""

    outcomes: tuple[SliceOutcome, ...]
    excluded: tuple[tuple[str, str], ...]
    collapsed: tuple[tuple[str, tuple[str, ...]], ...]
    tier1_correction: FdrCorrection
    tier2_correction: FdrCorrection
    caveats: tuple[Caveat, ...]
    min_n: int
    fdr_alpha: float

    @property
    def underpowered(self) -> tuple[tuple[str, int, int], ...]:
        """(slice name, tier, n) for every result below the size floor."""
        return tuple(
            (outcome.hypothesis.name, tier.tier, tier.n)
            for outcome in self.outcomes
            for tier in outcome.tiers
            if tier.tested and tier.underpowered_by_size
        )

    @property
    def significant(self) -> tuple[tuple[str, int, float], ...]:
        """(slice name, tier, q) for results surviving the correction."""
        return tuple(
            (outcome.hypothesis.name, tier.tier, tier.q_value)
            for outcome in self.outcomes
            for tier in outcome.tiers
            if tier.q_value is not None and tier.q_value <= self.fdr_alpha
        )

    def warnings(self) -> tuple[str, ...]:
        """Everything a reader must see before quoting any number above."""
        messages: list[str] = []
        if self.underpowered:
            worst = sorted(self.underpowered, key=lambda item: item[2])
            listed = ", ".join(f"{name} (tier {tier}, n={n})" for name, tier, n in worst)
            messages.append(
                f"{len(self.underpowered)} slice result(s) have fewer than {self.min_n} "
                f"paired cases and are UNDERPOWERED - reported, not to be concluded from: "
                f"{listed}"
            )
        for primary, aliases in self.collapsed:
            messages.append(
                f"{primary} and {', '.join(aliases)} select identical rows and were tested "
                f"once: they are one hypothesis, and correcting across both would count it "
                f"twice"
            )
        for name, reason in self.excluded:
            messages.append(f"{name} was not tested: {reason}")
        return tuple(messages)


def _rows_in(rows: Iterable[ResultRow], members: frozenset[str]) -> list[ResultRow]:
    return [row for row in rows if row.example_id in members]


def _tier1_for(
    hypothesis: SliceHypothesis,
    baseline_rows: Sequence[ResultRow],
    candidate_rows: Sequence[ResultRow],
    *,
    alpha: float,
    power: float,
    min_n: int,
) -> SliceTierResult:
    pairing = pair_grader(
        _rows_in(baseline_rows, hypothesis.example_ids),
        _rows_in(candidate_rows, hypothesis.example_ids),
        grader_name=GRADER_CATEGORY,
    )
    if pairing.n_pairs == 0:
        return SliceTierResult(
            tier=1,
            grader_name=GRADER_CATEGORY,
            n=0,
            p_value=None,
            q_value=None,
            effect=None,
            effect_unit=UNIT_PASS_RATE_POINTS,
            absent_reason="no case in this slice was scored in both runs",
            underpowered_by_size=True,
            underpowered_by_flips=None,
            detail=None,
        )
    comparison = compare_category_tier(pairing, alpha=alpha, power=power)
    return SliceTierResult(
        tier=1,
        grader_name=GRADER_CATEGORY,
        n=pairing.n_pairs,
        p_value=comparison.result.p_value,
        q_value=None,
        effect=comparison.result.delta_pass_rate,
        effect_unit=UNIT_PASS_RATE_POINTS,
        absent_reason=None,
        underpowered_by_size=pairing.n_pairs < min_n,
        underpowered_by_flips=comparison.result.underpowered,
        detail=comparison,
    )


def _tier2_for(
    hypothesis: SliceHypothesis,
    baseline_rows: Sequence[ResultRow],
    candidate_rows: Sequence[ResultRow],
    *,
    resamples: int,
    seed: int,
    min_n: int,
    blocked: str | None,
) -> SliceTierResult:
    if blocked is not None:
        return SliceTierResult(
            tier=2,
            grader_name=GRADER_SUMMARY,
            n=0,
            p_value=None,
            q_value=None,
            effect=None,
            effect_unit=UNIT_RUBRIC_POINTS,
            absent_reason=blocked,
            underpowered_by_size=True,
            underpowered_by_flips=None,
            detail=None,
        )
    pairing = pair_grader(
        _rows_in(baseline_rows, hypothesis.example_ids),
        _rows_in(candidate_rows, hypothesis.example_ids),
        grader_name=GRADER_SUMMARY,
    )
    comparison = compare_summary_tier(pairing, resamples=resamples, seed=seed)
    if comparison.result is not None and comparison.result.n < MIN_SAMPLE_FOR_SD:
        # One pair has no sampling distribution: every resample is the same
        # point, so the achieved significance level is 0 or 1 by construction
        # rather than by evidence. A slice with a single judged case that moved
        # would otherwise come back at p = 0.0, survive the correction, and be
        # reported as a finding off one email. This is undefined rather than
        # merely underpowered, so it is kept out of the family entirely.
        return SliceTierResult(
            tier=2,
            grader_name=GRADER_SUMMARY,
            n=comparison.result.n,
            p_value=None,
            q_value=None,
            effect=comparison.result.mean_difference,
            effect_unit=UNIT_RUBRIC_POINTS,
            absent_reason=(
                f"{comparison.result.n} judged pair(s): a paired bootstrap needs at least "
                f"{MIN_SAMPLE_FOR_SD}, because one pair has no sampling distribution and "
                f"its p-value would be 0 or 1 by construction"
            ),
            underpowered_by_size=True,
            underpowered_by_flips=None,
            detail=comparison,
        )
    if comparison.result is None:
        return SliceTierResult(
            tier=2,
            grader_name=GRADER_SUMMARY,
            n=0,
            p_value=None,
            q_value=None,
            effect=None,
            effect_unit=UNIT_RUBRIC_POINTS,
            absent_reason=comparison.absent_reason,
            underpowered_by_size=True,
            underpowered_by_flips=None,
            detail=comparison,
        )
    return SliceTierResult(
        tier=2,
        grader_name=GRADER_SUMMARY,
        n=comparison.result.n,
        p_value=comparison.result.p_value,
        q_value=None,
        effect=comparison.result.mean_difference,
        effect_unit=UNIT_RUBRIC_POINTS,
        absent_reason=None,
        underpowered_by_size=comparison.result.n < min_n,
        underpowered_by_flips=None,
        detail=comparison,
    )


def _apply_correction(
    outcomes: Sequence[SliceOutcome], *, tier: int, fdr_alpha: float
) -> tuple[tuple[SliceOutcome, ...], FdrCorrection]:
    """Correct one tier's p-values across slices, leaving the other alone.

    Only slices that were actually tested enter the family. An untested slice
    contributing a placeholder p of 1.0 would enlarge `m` and make every real
    slice harder to detect, which is the quiet way a correction turns into a
    way of finding nothing.
    """
    indices = [
        (position, item)
        for position, outcome in enumerate(outcomes)
        if (item := outcome.tier(tier)) is not None and item.tested
    ]
    p_values = [item.p_value for _, item in indices if item.p_value is not None]
    correction = benjamini_hochberg(p_values, alpha=fdr_alpha)

    updated = list(outcomes)
    for (position, item), q_value in zip(indices, correction.q_values, strict=True):
        outcome = updated[position]
        updated[position] = replace(
            outcome,
            tiers=tuple(
                replace(existing, q_value=q_value) if existing is item else existing
                for existing in outcome.tiers
            ),
        )
    return tuple(updated), correction


def analyse_slices(
    store: Store,
    *,
    baseline_id: str,
    candidate_id: str,
    examples: Sequence[GoldenExample],
    alpha: float = ALPHA,
    power: float = POWER,
    fdr_alpha: float = FDR_ALPHA,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 0,
    min_n: int = MIN_SLICE_N,
) -> SliceAnalysis:
    """Run both tiers inside every pre-registered slice, corrected per tier."""
    baseline = store.fetch_run(baseline_id)
    candidate = store.fetch_run(candidate_id)
    if baseline is None or candidate is None:
        missing = baseline_id if baseline is None else candidate_id
        raise ComparisonError(f"no run recorded with id {missing!r}")

    caveats = assess_comparability(baseline, candidate)
    tier2_blocked = "; ".join(
        caveat.message for caveat in caveats if caveat.blocking and caveat.scope == SCOPE_TIER2
    )

    definitions = pre_registered_slices(examples)
    hypotheses, excluded = collapse_identical(definitions)
    collapsed = tuple(
        (hypothesis.name, hypothesis.aliases) for hypothesis in hypotheses if hypothesis.aliases
    )

    base_category = store.fetch_results(baseline_id, GRADER_CATEGORY)
    cand_category = store.fetch_results(candidate_id, GRADER_CATEGORY)
    base_summary = store.fetch_results(baseline_id, GRADER_SUMMARY)
    cand_summary = store.fetch_results(candidate_id, GRADER_SUMMARY)

    outcomes: list[SliceOutcome] = []
    for hypothesis in sorted(hypotheses, key=lambda item: item.name):
        outcomes.append(
            SliceOutcome(
                hypothesis=hypothesis,
                tiers=(
                    _tier1_for(
                        hypothesis,
                        base_category,
                        cand_category,
                        alpha=alpha,
                        power=power,
                        min_n=min_n,
                    ),
                    _tier2_for(
                        hypothesis,
                        base_summary,
                        cand_summary,
                        resamples=resamples,
                        seed=seed,
                        min_n=min_n,
                        blocked=tier2_blocked or None,
                    ),
                ),
            )
        )

    corrected, tier1_correction = _apply_correction(outcomes, tier=1, fdr_alpha=fdr_alpha)
    corrected, tier2_correction = _apply_correction(corrected, tier=2, fdr_alpha=fdr_alpha)

    return SliceAnalysis(
        outcomes=corrected,
        excluded=excluded,
        collapsed=collapsed,
        tier1_correction=tier1_correction,
        tier2_correction=tier2_correction,
        caveats=caveats,
        min_n=min_n,
        fdr_alpha=fdr_alpha,
    )


def slice_payload(analysis: SliceAnalysis) -> dict[str, Any]:
    """Report-shaped view, for embedding in a run report later."""
    return {
        "fdr_alpha": analysis.fdr_alpha,
        "min_slice_n": analysis.min_n,
        "family_sizes": {
            "tier1": analysis.tier1_correction.m,
            "tier2": analysis.tier2_correction.m,
        },
        "collapsed": [
            {"tested_as": primary, "identical_to": list(aliases)}
            for primary, aliases in analysis.collapsed
        ],
        "excluded": [{"slice": name, "reason": reason} for name, reason in analysis.excluded],
        "warnings": list(analysis.warnings()),
        "slices": [
            {
                "name": outcome.hypothesis.name,
                "identical_to": list(outcome.hypothesis.aliases),
                "cases": outcome.hypothesis.size,
                "tiers": [
                    {
                        "tier": tier.tier,
                        "grader": tier.grader_name,
                        "n": tier.n,
                        "effect": tier.effect,
                        "effect_unit": tier.effect_unit,
                        "p_value": tier.p_value,
                        "q_value": tier.q_value,
                        "underpowered_by_size": tier.underpowered_by_size,
                        "underpowered_by_flips": tier.underpowered_by_flips,
                        "absent_reason": tier.absent_reason,
                    }
                    for tier in outcome.tiers
                ],
            }
            for outcome in analysis.outcomes
        ],
    }
