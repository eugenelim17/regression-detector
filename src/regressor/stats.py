"""The statistics behind calibration. No I/O, no model calls, no state.

This module exists separately because it is the part that is easiest to get
quietly wrong. A kappa that is off by a factor, or a power calculation that
forgets the test is paired, produces a number that looks authoritative and
sends every later threshold decision in the wrong direction. Everything here is
a pure function of its arguments so that it can be checked against worked
examples.

Three honesty rules are built into the return types.

**A statistic that is undefined says so.** `cohen_kappa` returns `None` for the
coefficient when expected disagreement is zero - two raters who both answered
"5" to everything have perfect raw agreement and an undefined kappa, and
reporting 0.0 or 1.0 there would both be lies. Tier-2 scores on a good prompt
skew hard to 5, so this is the common case, not a corner case.

**Every assumption travels with its result.** The MDE dataclasses carry the
discordant rate, the correlation assumption and the power target that produced
them, because an MDE quoted without those is not interpretable.

**Interpretation bands are labelled as convention.** Landis and Koch's
"substantial agreement" is a 1977 rule of thumb, not a law of nature, and
nothing in this module treats crossing a band boundary as a decision.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy import stats

Weighting = Literal["unweighted", "quadratic"]

ALPHA = 0.05
POWER = 0.80

# A sample standard deviation needs two observations to exist at all.
MIN_SAMPLE_FOR_SD = 2

# Above this share of undefined bootstrap draws, the coefficient is not worth
# reading as a number and the raw agreement plus confusion matrix are.
UNSTABLE_UNDEFINED_FRACTION = 0.10

# Landis & Koch (1977). A convention for talking about a coefficient, not a
# threshold for a decision - which is why nothing here compares against it
# except to produce a word for a human to read.
# Upper bound of each band, exclusive. Landis & Koch's "poor" band is kappa
# below zero, which `interpret_kappa` words as "worse than chance" before it
# reaches this table.
KAPPA_BANDS: tuple[tuple[float, str], ...] = (
    (0.21, "slight"),
    (0.41, "fair"),
    (0.61, "moderate"),
    (0.81, "substantial"),
    (1.01, "almost perfect"),
)


def interpret_kappa(kappa: float | None) -> str:
    """A word for a coefficient, flagged as the convention it is."""
    if kappa is None:
        return "undefined - see the reason recorded alongside it"
    if kappa < 0:
        return "worse than chance"
    for upper, label in KAPPA_BANDS:
        if kappa < upper:
            return label
    return "almost perfect"


# --- agreement --------------------------------------------------------------


@dataclass(frozen=True)
class KappaResult:
    """Agreement between two raters over one set of items.

    `confusion` is kept because the coefficient alone cannot tell you *how*
    two raters disagree, and the shape of the disagreement is the actionable
    part: a judge that is systematically one point generous is a rubric
    problem, while a judge that scatters symmetrically is a noise problem, and
    both can produce the same kappa.
    """

    n: int
    kappa: float | None
    weighting: Weighting
    raw_agreement: float
    within_one: float | None
    categories: tuple[str, ...]
    confusion: tuple[tuple[int, ...], ...]
    observed_disagreement: float
    expected_disagreement: float
    undefined_reason: str | None = None

    @property
    def interpretation(self) -> str:
        return interpret_kappa(self.kappa)


def _weight_matrix(size: int, weighting: Weighting) -> np.ndarray:
    """Disagreement weights. 0 on the diagonal, 1 at the far corners."""
    if weighting == "unweighted":
        return 1.0 - np.eye(size)
    # Quadratic: being one point out costs far less than being four points out,
    # which is the whole reason to use it on an ordinal 1-5 scale. An unweighted
    # kappa there would treat 4-vs-5 and 1-vs-5 as the same mistake.
    index = np.arange(size, dtype=float)
    denominator = (size - 1) ** 2 if size > 1 else 1.0
    return (index[:, None] - index[None, :]) ** 2 / denominator


def cohen_kappa(
    first: Sequence[object],
    second: Sequence[object],
    categories: Sequence[object],
    *,
    weighting: Weighting = "unweighted",
) -> KappaResult:
    """Cohen's kappa between two raters, with the confusion matrix that made it.

    `categories` is passed in rather than inferred from the data, for two
    reasons that are easy to mix up.

    For the *weighted* coefficient it changes the answer: the quadratic weights
    are scaled by (k-1)^2, so a 1-5 scale where nobody happened to say "1"
    would silently be scored as a four-point scale and every disagreement would
    be re-weighted. For the *unweighted* coefficient it does not change the
    answer at all - a category with zero marginal contributes nothing to either
    observed or expected agreement - but it does fix the shape of the confusion
    matrix, so two reports over different samples stay comparable and a
    category that never appears is visible as a row of zeros rather than
    missing.
    """
    if len(first) != len(second):
        raise ValueError(f"rater lengths differ: {len(first)} vs {len(second)}")

    labels = tuple(str(category) for category in categories)
    position = {category: index for index, category in enumerate(categories)}
    size = len(labels)
    counts = np.zeros((size, size), dtype=int)

    for left, right in zip(first, second, strict=True):
        if left not in position or right not in position:
            raise ValueError(
                f"rating pair ({left!r}, {right!r}) is outside the registered categories "
                f"{list(labels)!r}"
            )
        counts[position[left], position[right]] += 1

    total = int(counts.sum())
    if total == 0:
        return KappaResult(
            n=0,
            kappa=None,
            weighting=weighting,
            raw_agreement=0.0,
            within_one=None,
            categories=labels,
            confusion=tuple(tuple(int(value) for value in row) for row in counts),
            observed_disagreement=0.0,
            expected_disagreement=0.0,
            undefined_reason="no overlapping items to compare",
        )

    observed = counts / total
    row_marginal = observed.sum(axis=1)
    column_marginal = observed.sum(axis=0)
    expected = np.outer(row_marginal, column_marginal)

    weights = _weight_matrix(size, weighting)
    observed_disagreement = float((weights * observed).sum())
    expected_disagreement = float((weights * expected).sum())

    kappa: float | None
    reason: str | None = None
    if expected_disagreement == 0.0:
        # Both raters used a single category, so chance agreement is already
        # total. Perfect raw agreement and no information about skill.
        kappa = None
        reason = (
            "expected disagreement is zero: both raters used a single category, so chance "
            "agreement is already perfect and kappa carries no information"
        )
    else:
        kappa = 1.0 - observed_disagreement / expected_disagreement

    diagonal = int(np.trace(counts))
    within_one: float | None = None
    if weighting == "quadratic" and size > 1:
        # Only meaningful on an ordinal scale, where "off by one" is a
        # different claim from "disagrees".
        near = sum(int(counts[i, j]) for i in range(size) for j in range(size) if abs(i - j) <= 1)
        within_one = near / total

    return KappaResult(
        n=total,
        kappa=kappa,
        weighting=weighting,
        raw_agreement=diagonal / total,
        within_one=within_one,
        categories=labels,
        confusion=tuple(tuple(int(value) for value in row) for row in counts),
        observed_disagreement=observed_disagreement,
        expected_disagreement=expected_disagreement,
        undefined_reason=reason,
    )


@dataclass(frozen=True)
class KappaInterval:
    """A bootstrap confidence interval for a kappa coefficient.

    A point estimate alone cannot support a go/no-go decision at the sample
    sizes this project works with. Forty-odd items whose scores cluster on two
    adjacent values leave little disagreement for the coefficient to explain,
    so the estimate is both small and jumpy: 0.55 and 0.70 from such a sample
    are not meaningfully different, and a rule like "revise the rubric below
    0.6" applied to the point estimate is closer to a coin flip than a
    judgement.

    `undefined_fraction` is reported rather than hidden. Resampling a
    concentrated sample sometimes draws items that are all one category, where
    kappa does not exist; those draws are excluded from the percentiles, and a
    large fraction of them is itself the finding - it says the sample is too
    concentrated for the coefficient to be stable at all.
    """

    n: int
    point: float | None
    low: float | None
    high: float | None
    confidence: float
    resamples: int
    undefined_fraction: float
    note: str | None = None

    def spans(self, threshold: float) -> bool:
        """Whether the interval straddles a decision point, making it unsettled."""
        if self.low is None or self.high is None:
            return True
        return self.low <= threshold <= self.high


def bootstrap_kappa_interval(
    first: Sequence[object],
    second: Sequence[object],
    categories: Sequence[object],
    *,
    weighting: Weighting = "unweighted",
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> KappaInterval:
    """Percentile bootstrap interval for Cohen's kappa, resampling the items.

    Items are resampled as pairs, which is the unit that was actually sampled:
    the labeller and the judge both scored the same summaries, so a draw must
    keep those two scores together or it would estimate the variance of two
    unrelated raters.

    Seeded, because an interval that moves every time it is recomputed is not
    a reportable figure.
    """
    paired = list(zip(first, second, strict=True))
    point = cohen_kappa(first, second, categories, weighting=weighting).kappa

    if len(paired) < MIN_SAMPLE_FOR_SD:
        return KappaInterval(
            n=len(paired),
            point=point,
            low=None,
            high=None,
            confidence=confidence,
            resamples=0,
            undefined_fraction=0.0,
            note="too few items to resample",
        )

    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(paired), size=(resamples, len(paired)))
    estimates: list[float] = []
    undefined = 0
    for draw in indices:
        sample = [paired[position] for position in draw]
        result = cohen_kappa(
            [pair[0] for pair in sample],
            [pair[1] for pair in sample],
            categories,
            weighting=weighting,
        )
        if result.kappa is None:
            undefined += 1
        else:
            estimates.append(result.kappa)

    undefined_fraction = undefined / resamples
    if not estimates:
        return KappaInterval(
            n=len(paired),
            point=point,
            low=None,
            high=None,
            confidence=confidence,
            resamples=resamples,
            undefined_fraction=undefined_fraction,
            note=(
                "every resample was too concentrated for kappa to exist, so no interval "
                "can be given - the ratings are effectively a single category"
            ),
        )

    tail = (1.0 - confidence) / 2.0
    note: str | None = None
    if undefined_fraction > UNSTABLE_UNDEFINED_FRACTION:
        note = (
            f"{undefined_fraction:.0%} of resamples had no defined kappa, so the ratings "
            f"are concentrated enough that the coefficient is unstable; read the raw "
            f"agreement and the confusion matrix rather than the coefficient"
        )
    return KappaInterval(
        n=len(paired),
        point=point,
        low=nearest_rank_percentile(estimates, tail),
        high=nearest_rank_percentile(estimates, 1.0 - tail),
        confidence=confidence,
        resamples=resamples,
        undefined_fraction=undefined_fraction,
        note=note,
    )


# --- McNemar ----------------------------------------------------------------


def mcnemar_p_value(newly_broken: int, newly_fixed: int) -> float:
    """Exact two-sided McNemar p-value from the two discordant counts.

    Exact rather than the chi-square approximation on purpose. The whole
    question this project asks is whether a handful of flipped cases means
    anything, and the approximation is unreliable exactly there - at the small
    discordant counts a 96-case dataset produces.

    Concordant pairs are not arguments: a case that both runs got right, or
    both got wrong, carries no information about which run is better. That is
    what makes the test paired, and it is also why a dataset's power depends on
    how many cases *flip*, not on how many cases it has.
    """
    discordant = newly_broken + newly_fixed
    if discordant == 0:
        return 1.0
    result = stats.binomtest(min(newly_broken, newly_fixed), n=discordant, p=0.5)
    return float(min(1.0, result.pvalue))


def min_flips_for_significance(alpha: float = ALPHA, limit: int = 1000) -> int:
    """Fewest one-directional flips that can reach significance at all.

    With every discordant pair pointing the same way - the most favourable
    case a real change can present - the exact p-value is 2 x 0.5^m. Below the
    count this returns, no result of any kind is significant at `alpha`, which
    is the floor of what a paired dataset can see however large it is.
    """
    for flips in range(1, limit + 1):
        if mcnemar_p_value(flips, 0) < alpha:
            return flips
    raise ValueError(f"no flip count below {limit} reaches alpha={alpha}")


@dataclass(frozen=True)
class McNemarMde:
    """Minimum detectable effect for the paired category test.

    `effect_pass_rate_points` is the smallest change in pass rate that would
    be caught with `power` probability at `alpha`. It is reported next to the
    assumptions that produced it because it is meaningless without them - the
    same dataset has a very different MDE depending on how correlated the two
    runs are.
    """

    n: int
    alpha: float
    power: float
    discordant_rate: float
    discordant_rate_source: str
    effect_pass_rate_points: float | None
    effect_cases: float | None
    min_flips_for_significance: int
    note: str | None = None


def independence_discordant_rate(pass_rate: float) -> float:
    """Discordant rate two runs would show if their errors were unrelated.

    2p(1-p), used as the default when no real discordant rate has been
    measured. It is a stand-in, not a conservative bound, and the direction of
    its error is not simple:

    - Where the true rate is moderate, assuming independence inflates it, and a
      higher rate means a larger MDE - so the quoted figure is pessimistic.
    - Where the true rate is very low - two revisions of one prompt failing on
      almost exactly the same cases - the effect itself is capped by the rate,
      and a dataset this size may not be able to resolve anything at all. There
      the independence figure is *optimistic*: it reports a detectable effect
      where the honest answer is "none".

    So an MDE from this default says what the dataset could do against an
    unrelated system, not against the next revision of this prompt. Measuring
    the rate from two real runs is the fix, and `mde_mcnemar` takes it.
    """
    return 2.0 * pass_rate * (1.0 - pass_rate)


def mde_mcnemar(
    n: int,
    *,
    pass_rate: float,
    discordant_rate: float | None = None,
    alpha: float = ALPHA,
    power: float = POWER,
    source: str | None = None,
) -> McNemarMde:
    """Smallest pass-rate change the paired category test would catch.

    Solves the standard paired-proportions sample-size relation

        n = [z(1-a/2)*sqrt(psi) + z(power)*sqrt(psi - d^2)]^2 / d^2

    for the effect `d`, where `psi` is the proportion of cases that flip in
    either direction. `d` is exactly the change in pass rate, because for
    paired binary data the pass-rate difference *is* the difference between the
    two discordant proportions - the concordant cases cancel.

    Returns None for the effect when even a wholly one-directional change
    (`d = psi`) would not reach the target power at this `n`: that is a real
    answer about the dataset, and rounding it to some large number would read
    as a measurement.

    The result is only as good as `psi`. See `independence_discordant_rate` for
    why the default is a stand-in rather than a safe bound, and prefer a rate
    measured from two real runs once there are two to compare.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if not 0.0 <= pass_rate <= 1.0:
        raise ValueError(f"pass_rate must be a proportion, got {pass_rate}")

    floor_flips = min_flips_for_significance(alpha)

    if discordant_rate is None:
        derived = independence_discordant_rate(pass_rate)
        source = (
            "assumed 2p(1-p): what an unrelated system would show, not what the next "
            "revision of this prompt would - measure it from two runs instead"
        )
        if derived <= 0.0:
            # p is 0 or 1, so 2p(1-p) is 0 and the assumption has nothing to
            # say. Raising here would turn a legitimate state - a tiny or
            # perfectly-scored sample - into a crash, and substituting some
            # other rate would be inventing the input the caller did not give.
            return McNemarMde(
                n=n,
                alpha=alpha,
                power=power,
                discordant_rate=0.0,
                discordant_rate_source=source,
                effect_pass_rate_points=None,
                effect_cases=None,
                min_flips_for_significance=floor_flips,
                note=(
                    f"a pass rate of {pass_rate:.0%} gives an assumed discordant rate of "
                    f"zero, so no effect size can be derived. Supply a rate measured from "
                    f"two real runs with --discordant-rate"
                ),
            )
        discordant_rate = derived
    else:
        # `source` lets a caller say where the rate came from. A rate measured
        # from the two runs being compared and one typed on the command line
        # support very different claims, and the result is quoted without its
        # provenance otherwise.
        source = source or "supplied"
        if not 0.0 < discordant_rate <= 1.0:
            raise ValueError(f"discordant_rate must be in (0, 1], got {discordant_rate}")

    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_power = float(stats.norm.ppf(power))

    def required_n(effect: float) -> float:
        inner = discordant_rate - effect**2
        inner = max(inner, 0.0)
        return (z_alpha * math.sqrt(discordant_rate) + z_power * math.sqrt(inner)) ** 2 / effect**2

    # Monotone in the effect, so bisect. The upper bound is psi itself: every
    # discordant pair pointing one way is the largest effect this psi admits.
    if required_n(discordant_rate) > n:
        return McNemarMde(
            n=n,
            alpha=alpha,
            power=power,
            discordant_rate=discordant_rate,
            discordant_rate_source=source,
            effect_pass_rate_points=None,
            effect_cases=None,
            min_flips_for_significance=floor_flips,
            note=(
                f"no effect is detectable at {power:.0%} power with n={n} under this "
                f"discordant rate: even a wholly one-directional change would need about "
                f"{required_n(discordant_rate):.0f} cases"
            ),
        )

    low, high = 1e-6, discordant_rate
    for _ in range(200):
        middle = (low + high) / 2.0
        if required_n(middle) > n:
            low = middle
        else:
            high = middle
    effect = high

    return McNemarMde(
        n=n,
        alpha=alpha,
        power=power,
        discordant_rate=discordant_rate,
        discordant_rate_source=source,
        effect_pass_rate_points=effect,
        effect_cases=effect * n,
        min_flips_for_significance=floor_flips,
    )


# --- paired bootstrap -------------------------------------------------------


@dataclass(frozen=True)
class BootstrapMde:
    """Minimum detectable effect for the judged tier, in rubric points.

    Two sources of variation are kept apart, because they have different
    remedies. Case-sampling noise shrinks only by authoring more judged cases;
    judge noise shrinks by averaging repeats, tightening the rubric, or moving
    a check down to tier 1. An MDE that pooled them would hide which lever to
    pull.
    """

    n: int
    alpha: float
    power: float
    case_sd: float | None
    case_se: float | None
    judge_run_sd: float | None
    paired_se: float | None
    effect_points: float | None
    correlation_assumption: str
    note: str | None = None


def bootstrap_se_of_mean(
    values: Sequence[float],
    *,
    resamples: int = 5000,
    seed: int = 0,
) -> float:
    """Standard error of the mean by resampling the cases.

    Seeded, because a calibration number that moves every time it is recomputed
    is not a calibration number. The seed is an argument rather than a global so
    that a caller can show the figure is stable across several of them.
    """
    if not values:
        raise ValueError("cannot bootstrap an empty sample")
    generator = np.random.default_rng(seed)
    sample = np.asarray(values, dtype=float)
    draws = generator.choice(sample, size=(resamples, sample.size), replace=True)
    return float(draws.mean(axis=1).std(ddof=1))


def mde_paired_bootstrap(
    n: int,
    *,
    case_scores: Sequence[float] | None = None,
    judge_run_sd: float | None = None,
    alpha: float = ALPHA,
    power: float = POWER,
    resamples: int = 5000,
    seed: int = 0,
) -> BootstrapMde:
    """Smallest judged-score change the paired bootstrap would catch.

    `(z(1-a/2) + z(power)) * SE` of the paired difference. The difference's
    standard error combines two measured pieces:

    - **case sampling**, bootstrapped from the per-case scores of one run. The
      paired design cancels most of this - the same cases appear on both sides -
      so including it in full is deliberately conservative.
    - **judge nondeterminism**, the run-to-run standard deviation measured by
      `calibrate noise-floor`. Two runs contribute it independently, hence the
      sqrt(2).

    Either piece may be absent. What is never done is substituting a guess for
    a missing one: the result records which pieces it had, and the caller is
    expected to say so.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")

    case_sd: float | None = None
    case_se: float | None = None
    # Two scores minimum: a sample standard deviation with ddof=1 over a single
    # observation divides by zero and yields nan, which would then propagate
    # into the MDE and be printed as a number.
    if case_scores is not None and len(case_scores) >= MIN_SAMPLE_FOR_SD:
        case_sd = float(np.asarray(case_scores, dtype=float).std(ddof=1))
        case_se = bootstrap_se_of_mean(case_scores, resamples=resamples, seed=seed)

    judge_component = math.sqrt(2.0) * judge_run_sd if judge_run_sd is not None else None

    pieces = [value for value in (case_se, judge_component) if value is not None]
    if not pieces:
        return BootstrapMde(
            n=n,
            alpha=alpha,
            power=power,
            case_sd=None,
            case_se=None,
            judge_run_sd=judge_run_sd,
            paired_se=None,
            effect_points=None,
            correlation_assumption="none available",
            note=(
                "no variance estimate available: supply at least two per-case scores "
                "from a run, a measured noise floor, or both"
            ),
        )

    paired_se = math.sqrt(sum(value**2 for value in pieces))
    multiplier = float(stats.norm.ppf(1.0 - alpha / 2.0)) + float(stats.norm.ppf(power))

    if case_se is not None and judge_component is not None:
        assumption = (
            "case sampling and judge noise added in quadrature, and the paired design's "
            "cancellation of case variance ignored - both choices make the MDE larger "
            "rather than smaller"
        )
    elif judge_component is None:
        assumption = "case sampling only: no measured noise floor, so judge drift is not counted"
    else:
        assumption = "judge noise only: no per-case scores, so case sampling is not counted"

    return BootstrapMde(
        n=n,
        alpha=alpha,
        power=power,
        case_sd=case_sd,
        case_se=case_se,
        judge_run_sd=judge_run_sd,
        paired_se=paired_se,
        effect_points=multiplier * paired_se,
        correlation_assumption=assumption,
        note=None if (case_se is not None and judge_component is not None) else assumption,
    )


# --- repeat summaries -------------------------------------------------------


@dataclass(frozen=True)
class RepeatSummary:
    """Spread of one aggregate across repeated runs of an unchanged config.

    This is the empirical noise floor: the amount a score moves when nothing
    about the prompt, the model or the dataset changed. Any threshold inside
    this band cannot distinguish a real regression from the instrument.
    """

    n: int
    values: tuple[float, ...] = field(default_factory=tuple)
    mean: float = 0.0
    sd: float = 0.0
    p5: float = 0.0
    p95: float = 0.0
    minimum: float = 0.0
    maximum: float = 0.0

    @property
    def span(self) -> float:
        return self.maximum - self.minimum


def nearest_rank_percentile(values: Sequence[float], fraction: float) -> float:
    """Percentile without interpolation, so the result is a real observation."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


def summarise_repeats(values: Sequence[float]) -> RepeatSummary:
    """Mean, spread and 5th-95th band of repeated measurements of one aggregate."""
    if not values:
        return RepeatSummary(n=0)
    sample = np.asarray(values, dtype=float)
    return RepeatSummary(
        n=sample.size,
        values=tuple(float(value) for value in sample),
        mean=float(sample.mean()),
        # ddof=1: these repeats are a sample of the runs that could have
        # happened, not the population of them.
        sd=float(sample.std(ddof=1)) if sample.size > 1 else 0.0,
        p5=nearest_rank_percentile(values, 0.05),
        p95=nearest_rank_percentile(values, 0.95),
        minimum=float(sample.min()),
        maximum=float(sample.max()),
    )


# --- paired comparison of two runs ------------------------------------------
#
# Calibration above asks how much a number moves on its own. These ask whether
# a number moved for a reason. The two halves share the same discipline: an
# effect travels with its p-value, because a significant result that is smaller
# than the instrument's own noise is not a finding, and a large effect with a
# p-value of 0.4 on six cases is not one either.

# Below this many discordant pairs the chi-square approximation is unreliable,
# so the exact binomial is used instead. 25 is the conventional cut and it is
# also where this dataset lives: 96 dev cases produce single-digit discordant
# counts for anything short of a category-wide break.
EXACT_MCNEMAR_MAX_DISCORDANT = 25

# 10,000 rather than the 5,000 used for calibration standard errors. A
# percentile interval reads two order statistics off the tail of the resample
# distribution, and the tail is where resampling noise concentrates.
BOOTSTRAP_RESAMPLES = 10_000

MCNEMAR_EXACT = "exact binomial"
MCNEMAR_CHI2 = "chi-square with continuity correction"


def mcnemar_chi2_p_value(newly_broken: int, newly_fixed: int) -> float:
    """Continuity-corrected chi-square McNemar p-value, for large counts.

    `(|b - c| - 1)^2 / (b + c)` against chi-square with one degree of freedom.
    Edwards' correction is subtracted from the absolute difference rather than
    added, so a difference of one or less yields a statistic of zero and a
    p-value of one: with b and c that close there is nothing to detect.
    """
    discordant = newly_broken + newly_fixed
    if discordant == 0:
        return 1.0
    corrected = max(0.0, abs(newly_broken - newly_fixed) - 1.0)
    statistic = corrected**2 / discordant
    return float(stats.chi2.sf(statistic, df=1))


@dataclass(frozen=True)
class McNemarResult:
    """A paired category-tier comparison, with its discordant counts exposed.

    `newly_broken` and `newly_fixed` are reported rather than folded into the
    p-value because they answer different questions. 6 broken and 0 fixed and
    30 broken and 24 fixed give almost the same p-value and describe completely
    different changes - the first is a narrow regression, the second is a
    rewrite that churned half the dataset and landed in the same place. A
    reviewer needs to see which one happened.
    """

    n_pairs: int
    both_pass: int
    newly_broken: int
    newly_fixed: int
    both_fail: int
    p_value: float
    test: str
    alpha: float
    # Effect size, in the units a reviewer thinks in. Positive favours the
    # candidate: `newly_fixed` minus `newly_broken`.
    delta_cases: int
    delta_pass_rate: float
    baseline_pass_rate: float
    candidate_pass_rate: float
    # Measured, never assumed. CLAUDE.md requires a comparison to take this
    # from the pair of runs in front of it: assuming 2p(1-p) describes two
    # unrelated systems, and two revisions of one prompt fail on mostly the
    # same cases.
    discordant_rate: float
    odds_ratio: float | None
    odds_ratio_note: str | None
    # Below `min_flips_for_significance` no arrangement of these counts can
    # reach alpha, so a non-significant result says nothing about the change.
    min_flips_for_significance: int

    @property
    def discordant(self) -> int:
        return self.newly_broken + self.newly_fixed

    @property
    def significant(self) -> bool:
        return self.p_value < self.alpha

    @property
    def underpowered(self) -> bool:
        """Whether the discordant count is too small for any verdict.

        A separate question from significance. With four flips the test cannot
        reach alpha however they are arranged, so "not significant" is a
        statement about the dataset rather than about the change.
        """
        return self.discordant < self.min_flips_for_significance


def mcnemar(
    *,
    both_pass: int,
    newly_broken: int,
    newly_fixed: int,
    both_fail: int,
    alpha: float = ALPHA,
) -> McNemarResult:
    """Paired test on a 2x2 table of two runs' pass/fail verdicts.

    `newly_broken` is the count the baseline passed and the candidate failed;
    `newly_fixed` is the reverse. Only those two enter the test - a case both
    runs got right carries no information about which is better - but all four
    cells are required so that nothing on the result can contradict anything
    else on it: the pair count and both pass rates are derived from the table
    rather than passed in alongside it.
    """
    cells = (both_pass, newly_broken, newly_fixed, both_fail)
    if any(cell < 0 for cell in cells):
        raise ValueError("a 2x2 cell count cannot be negative")
    n_pairs = sum(cells)
    if n_pairs == 0:
        raise ValueError("cannot test zero pairs")

    discordant = newly_broken + newly_fixed
    exact = discordant < EXACT_MCNEMAR_MAX_DISCORDANT
    p_value = (
        mcnemar_p_value(newly_broken, newly_fixed)
        if exact
        else mcnemar_chi2_p_value(newly_broken, newly_fixed)
    )

    if newly_broken == 0 or newly_fixed == 0:
        odds_ratio: float | None = None
        note: str | None = (
            "undefined: every discordant pair points the same way, which is the "
            "clearest possible result rather than a missing one"
            if discordant
            else "undefined: no case changed verdict"
        )
    else:
        odds_ratio = newly_fixed / newly_broken
        note = None

    return McNemarResult(
        n_pairs=n_pairs,
        both_pass=both_pass,
        newly_broken=newly_broken,
        newly_fixed=newly_fixed,
        both_fail=both_fail,
        p_value=p_value,
        test=MCNEMAR_EXACT if exact else MCNEMAR_CHI2,
        alpha=alpha,
        delta_cases=newly_fixed - newly_broken,
        delta_pass_rate=(newly_fixed - newly_broken) / n_pairs,
        baseline_pass_rate=(both_pass + newly_broken) / n_pairs,
        candidate_pass_rate=(both_pass + newly_fixed) / n_pairs,
        discordant_rate=discordant / n_pairs,
        odds_ratio=odds_ratio,
        odds_ratio_note=note,
        min_flips_for_significance=min_flips_for_significance(alpha),
    )


@dataclass(frozen=True)
class PairedBootstrapResult:
    """A paired bootstrap on per-example score differences.

    The confidence interval is the primary result and the p-value is reported
    beside it, not instead of it. An interval says how large the change might
    be, which is the question a threshold needs answered; a p-value only says
    whether zero is implausible, and on 41 judged cases zero is implausible for
    effects far smaller than the judge's own run-to-run drift.
    """

    n: int
    baseline_mean: float
    candidate_mean: float
    mean_difference: float
    ci_low: float
    ci_high: float
    confidence: float
    resamples: int
    seed: int
    sd_of_differences: float | None
    # Cohen's d_z: the mean difference in units of its own standard deviation.
    # Undefined when every pair moved by the same amount, which includes the
    # common case of no pair moving at all.
    standardised_effect: float | None
    p_value: float
    note: str | None = None

    @property
    def excludes_zero(self) -> bool:
        """Whether the interval rules out "no change" at this confidence."""
        return not (self.ci_low <= 0.0 <= self.ci_high)


def paired_bootstrap_difference(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    confidence: float = 0.95,
    seed: int = 0,
) -> PairedBootstrapResult:
    """Percentile bootstrap on the mean of per-example differences.

    Both sequences are taken rather than their differences, for the same reason
    `mcnemar` takes all four cells: it makes it impossible for the reported
    means to disagree with the reported difference between them. They must
    already be aligned - element i of each is the same example - which is the
    caller's job, because only the caller knows which ids paired.

    **Pairs are resampled, not values.** Drawing baseline and candidate scores
    independently would discard the pairing and inflate the interval by the
    between-case variance the paired design exists to cancel: the same hard
    email is hard in both runs, and that shared difficulty is not uncertainty
    about the change.

    Seeded, because an interval that moves every time it is recomputed cannot
    be quoted in a report. The seed is an argument so a caller can show the
    interval is stable across several of them.
    """
    if len(baseline) != len(candidate):
        raise ValueError(
            f"paired samples must be the same length, got {len(baseline)} and {len(candidate)}"
        )
    if not baseline:
        raise ValueError("cannot bootstrap an empty sample")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must lie strictly inside (0, 1), got {confidence}")

    first = np.asarray(baseline, dtype=float)
    second = np.asarray(candidate, dtype=float)
    differences = second - first
    observed = float(differences.mean())

    generator = np.random.default_rng(seed)
    # Resample case indices once per draw and apply them to both arrays, so
    # every resample keeps each example's two scores together.
    indices = generator.integers(0, differences.size, size=(resamples, differences.size))
    means = differences[indices].mean(axis=1)

    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [tail, 1.0 - tail])

    sd: float | None = None
    standardised: float | None = None
    note: str | None = None
    if differences.size >= MIN_SAMPLE_FOR_SD:
        sd = float(differences.std(ddof=1))
        if sd > 0.0:
            standardised = observed / sd
        else:
            note = (
                "every pair moved by the same amount, so the standardised effect is "
                "undefined - with no spread there is nothing to standardise by"
            )
    else:
        note = f"{differences.size} pair(s): a standard deviation needs at least two"

    # Achieved significance level from the resample distribution: how much of
    # it falls on the far side of zero, doubled for a two-sided question. This
    # inherits the percentile method's weaknesses and is reported as a
    # companion to the interval rather than as the result.
    below = float(np.mean(means <= 0.0))
    above = float(np.mean(means >= 0.0))
    p_value = float(min(1.0, 2.0 * min(below, above)))

    return PairedBootstrapResult(
        n=differences.size,
        baseline_mean=float(first.mean()),
        candidate_mean=float(second.mean()),
        mean_difference=observed,
        ci_low=float(low),
        ci_high=float(high),
        confidence=confidence,
        resamples=resamples,
        seed=seed,
        sd_of_differences=sd,
        standardised_effect=standardised,
        p_value=p_value,
        note=note,
    )


# --- multiple comparisons ---------------------------------------------------

# Slice-level questions are screening questions: the point is to find where to
# look next, so controlling the *proportion* of false leads is the right trade
# rather than controlling the chance of any single one. Bonferroni would hold
# the family-wise error rate instead and, across a dozen slices on 96 cases,
# would leave nothing detectable at all.
FDR_ALPHA = 0.05

# Below this many cases a slice result is reported but not concluded from.
# It is a floor on interpretation, not on arithmetic - the tests still run,
# because an effect that is visible at n = 9 is worth seeing even when it
# cannot be trusted, as long as nothing downstream treats it as a finding.
MIN_SLICE_N = 20


@dataclass(frozen=True)
class FdrCorrection:
    """Benjamini-Hochberg adjusted p-values, in the input's own order.

    `q_values` are adjusted p-values: the smallest FDR at which each
    hypothesis would be called significant. They are monotone in the raw
    p-values by construction - a step-up procedure that produced a larger q
    for a smaller p would be reporting an ordering the data does not support.
    """

    p_values: tuple[float, ...]
    q_values: tuple[float, ...]
    alpha: float

    @property
    def m(self) -> int:
        """How many hypotheses were corrected across."""
        return len(self.p_values)

    @property
    def rejected(self) -> tuple[bool, ...]:
        return tuple(q <= self.alpha for q in self.q_values)

    @property
    def any_rejected(self) -> bool:
        return any(self.rejected)


def benjamini_hochberg(p_values: Sequence[float], *, alpha: float = FDR_ALPHA) -> FdrCorrection:
    """Benjamini-Hochberg step-up adjusted p-values.

    Each raw p is scaled by `m / rank`, then made monotone by taking a running
    minimum from the largest p downwards, then clipped at 1. The running
    minimum is the part that is easy to omit and wrong to: without it a
    hypothesis can receive a larger adjusted value than one with a bigger raw
    p, which inverts the ordering the procedure exists to respect.

    The caller decides what goes into one family, and that decision matters
    more than this arithmetic. Two hypotheses over the same rows are one
    hypothesis counted twice; the two tiers are different quantities on
    different scales and do not belong in one family at all.
    """
    if not p_values:
        return FdrCorrection(p_values=(), q_values=(), alpha=alpha)
    if any(not 0.0 <= p <= 1.0 for p in p_values):
        raise ValueError(f"p-values must lie in [0, 1], got {tuple(p_values)}")

    raw = np.asarray(p_values, dtype=float)
    count = raw.size
    order = np.argsort(raw, kind="stable")
    ranked = raw[order]

    scaled = ranked * count / np.arange(1, count + 1)
    # Running minimum from the largest p downwards, then back again.
    monotone = np.minimum.accumulate(scaled[::-1])[::-1]
    adjusted = np.clip(monotone, 0.0, 1.0)

    restored = np.empty_like(adjusted)
    restored[order] = adjusted
    return FdrCorrection(
        p_values=tuple(float(value) for value in raw),
        q_values=tuple(float(value) for value in restored),
        alpha=alpha,
    )
