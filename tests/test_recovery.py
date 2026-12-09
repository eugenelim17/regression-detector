"""Statistics validated against synthetic data with a known true answer.

Every other test of `stats.py` checks one input at a time: feed `mcnemar` a
table and assert it returns the hand-computed p-value. That proves the formula
was transcribed correctly and nothing more. It cannot catch a test that is
correctly implemented and wrong for the job - one whose false-positive rate is
really 20%, or whose stated minimum detectable effect is off by a factor of
two. Those failures are invisible one input at a time and obvious in
aggregate.

So these tests plant a truth and check it comes back. Data is generated from a
model whose parameters are known, the real pipeline runs over it, and the
assertion is about the property the test claims to have: its size under the
null, its power at a stated effect, the coverage of its interval, the false
discovery proportion of the correction.

**Every simulation is seeded**, so each number below is deterministic rather
than a sample. The bands are therefore not confidence intervals - they are
there to catch a change in behaviour, and each is tight enough that a real
error moves the result outside it. Half the minimum detectable effect, for
instance, is detected 20% of the time rather than 80%, so a formula wrong by a
factor of two could not pass.

Replicate counts are kept modest for the same reason the noise floor uses ten
repeats rather than a thousand: the suite has to stay fast enough to run on
every change. The whole file is a few seconds.
"""

import numpy as np
import pytest

from regressor.stats import (
    ALPHA,
    FDR_ALPHA,
    benjamini_hochberg,
    cohen_kappa,
    mcnemar,
    mde_mcnemar,
    paired_bootstrap_difference,
)

CASES = 96
BASELINE_PASS_RATE = 0.875

# The discordant rate the MDE assumes when nothing has been measured: 2p(1-p),
# what two unrelated systems would show.
ASSUMED_DISCORDANT = 0.21875
# What two identical runs of this prompt actually showed, measured in session 5.
# Two orders of magnitude smaller, which is the whole point of measuring it.
MEASURED_DISCORDANT = 0.0069


def simulate_null(psi: float, *, sims: int, seed: int) -> float:
    """Rejection rate when the two runs differ only by noise.

    `psi` is the proportion of cases that flip at all; each flip is equally
    likely in either direction, so there is no true effect by construction.
    This is the model the system has to survive: a candidate that is genuinely
    identical to the baseline must not be reported as a regression.
    """
    generator = np.random.default_rng(seed)
    rejected = 0
    for _ in range(sims):
        discordant = generator.random(CASES) < psi
        broke = generator.random(CASES) < 0.5
        newly_broken = int(np.sum(discordant & broke))
        newly_fixed = int(np.sum(discordant & ~broke))
        result = mcnemar(
            both_pass=CASES - newly_broken - newly_fixed,
            newly_broken=newly_broken,
            newly_fixed=newly_fixed,
            both_fail=0,
        )
        rejected += result.p_value < ALPHA
    return rejected / sims


def simulate_effect(psi: float, drop: float, *, sims: int, seed: int) -> float:
    """Detection rate when a pass-rate drop of exactly `drop` is planted.

    The planted effect is split into the two discordant cells the way the MDE
    formula defines them: a total flip rate of `psi` with an excess of breaks
    over fixes equal to `drop`.
    """
    broken_rate = (psi + drop) / 2
    fixed_rate = (psi - drop) / 2
    generator = np.random.default_rng(seed)
    detected = 0
    for _ in range(sims):
        draw = generator.random(CASES)
        newly_broken = int(np.sum(draw < broken_rate))
        newly_fixed = int(np.sum((draw >= broken_rate) & (draw < broken_rate + fixed_rate)))
        result = mcnemar(
            both_pass=CASES - newly_broken - newly_fixed,
            newly_broken=newly_broken,
            newly_fixed=newly_fixed,
            both_fail=0,
        )
        detected += result.p_value < ALPHA
    return detected / sims


# --- the category test recovers what is planted -----------------------------


def test_the_category_test_recovers_a_planted_effect_exactly() -> None:
    """With the flips fixed rather than drawn, every figure is known."""
    for broken in (1, 5, 8, 20):
        result = mcnemar(
            both_pass=CASES - broken,
            newly_broken=broken,
            newly_fixed=0,
            both_fail=0,
        )
        assert result.newly_broken == broken
        assert result.delta_cases == -broken
        assert result.delta_pass_rate == pytest.approx(-broken / CASES)
        assert result.baseline_pass_rate == pytest.approx(1.0)
        assert result.candidate_pass_rate == pytest.approx((CASES - broken) / CASES)
        assert result.discordant_rate == pytest.approx(broken / CASES)


def test_the_category_test_does_not_cry_wolf_under_the_null() -> None:
    """Size under the null, with the discordant rate the MDE assumes.

    The exact test is conservative on discrete data, so the measured 3.2% sits
    below the nominal 5% rather than at it. What would fail this is a test
    whose real size is 20% - which is what using the chi-square approximation
    at these counts would produce.
    """
    rate = simulate_null(ASSUMED_DISCORDANT, sims=800, seed=0)
    assert rate == pytest.approx(0.032, abs=0.02)
    assert rate <= ALPHA + 0.02


def test_real_measured_noise_never_reaches_significance() -> None:
    """The central claim of the project, simulated.

    At the discordant rate two identical runs of this prompt actually showed -
    0.0069, not the 0.219 the independence assumption predicts - fewer than
    one case flips, and six one-directional flips are needed to reach
    significance at any n. So a candidate identical to the baseline is never
    reported as a regression. Not rarely: never, in 800 simulated comparisons.
    """
    assert simulate_null(MEASURED_DISCORDANT, sims=800, seed=1) == 0.0


# --- the minimum detectable effect means what it says -----------------------


def test_power_at_the_stated_mde_is_close_to_the_target() -> None:
    """Does the MDE formula describe this test's actual power?

    Nothing until now checked that. `mde_mcnemar` says 13.2 points is the
    smallest drop detectable at 80% power on 96 cases; planting exactly that
    drop and running the real test detects it 75.8% of the time.

    The shortfall is expected and worth recording rather than hiding: the
    formula solves a normal-approximation relation, while the test it is
    quoted alongside is the exact binomial, which is conservative on discrete
    data. The stated MDE is therefore mildly optimistic - a change exactly at
    it is caught about three times in four, not four times in five. A larger
    error could not hide here, because half the MDE comes back at 20%.
    """
    mde = mde_mcnemar(CASES, pass_rate=BASELINE_PASS_RATE, discordant_rate=ASSUMED_DISCORDANT)
    assert mde.effect_pass_rate_points is not None
    assert mde.effect_pass_rate_points == pytest.approx(0.1321, abs=0.0005)

    power = simulate_effect(ASSUMED_DISCORDANT, mde.effect_pass_rate_points, sims=800, seed=2)
    assert 0.70 <= power <= 0.82, f"power at the stated MDE came back as {power}"


def test_half_the_mde_is_detected_far_less_often() -> None:
    """The guard that makes the power test above mean something.

    A test band wide enough to accept any plausible number would pass whatever
    the formula said. Halving the planted effect has to collapse the detection
    rate, and it does: 80% to 20%.
    """
    mde = mde_mcnemar(CASES, pass_rate=BASELINE_PASS_RATE, discordant_rate=ASSUMED_DISCORDANT)
    assert mde.effect_pass_rate_points is not None
    power = simulate_effect(ASSUMED_DISCORDANT, mde.effect_pass_rate_points / 2, sims=800, seed=3)
    assert power == pytest.approx(0.20, abs=0.07)


# --- the bootstrap interval covers the truth --------------------------------


def test_the_paired_bootstrap_interval_covers_the_true_difference() -> None:
    """A 95% interval has to contain the truth about 95% of the time.

    Differences are drawn from a normal with a known mean of -0.3 points, the
    interval is computed by the real function, and coverage comes back at
    94.7%. An interval that was really 70% - the result of resampling the two
    arrays independently, or of a percentile taken off the wrong tail - could
    not pass this.

    The baseline scores vary rather than being a constant. That matters: with
    a flat baseline, resampling the two arrays independently instead of as
    pairs changes nothing, and the first version of this test passed with the
    pairing deliberately broken. Real baselines spread across the rubric, and
    that spread is exactly what the paired design cancels.
    """
    true_difference = -0.3
    judged_cases = 41
    generator = np.random.default_rng(4)
    covered = 0
    sims = 200
    for index in range(sims):
        # Judged scores really do sit between 3 and 5, so the between-case
        # spread here is about the size the paired design has to absorb.
        baseline = generator.uniform(3.0, 5.0, judged_cases)
        candidate = baseline + generator.normal(true_difference, 0.6, judged_cases)
        result = paired_bootstrap_difference(
            baseline.tolist(),
            candidate.tolist(),
            resamples=1500,
            seed=index,
        )
        covered += result.ci_low <= true_difference <= result.ci_high
    coverage = covered / sims
    assert 0.90 <= coverage <= 0.99, f"coverage came back as {coverage}"


def test_the_paired_bootstrap_recovers_a_planted_mean_difference() -> None:
    """The point estimate is the mean of the differences, exactly."""
    before = [5.0, 4.0, 5.0, 3.0, 4.0, 5.0, 4.0, 4.0, 5.0, 3.0]
    after = [4.0, 4.0, 4.0, 3.0, 3.0, 5.0, 3.0, 4.0, 4.0, 3.0]
    planted = sum(after) / len(after) - sum(before) / len(before)
    result = paired_bootstrap_difference(before, after)
    assert result.mean_difference == pytest.approx(planted)
    assert result.ci_low <= planted <= result.ci_high


# --- the correction controls what it claims to -----------------------------


def test_benjamini_hochberg_controls_the_false_discovery_proportion() -> None:
    """Nine true nulls and three real effects, repeatedly.

    The realised false discovery proportion averages 4.4%, at or under the 5%
    the procedure promises. A correction applied in the wrong direction -
    scaling by rank/m instead of m/rank - would let the proportion run well
    past it.
    """
    true_nulls, true_effects = 9, 3
    generator = np.random.default_rng(5)
    proportions: list[float] = []
    for _ in range(500):
        nulls = generator.random(true_nulls)
        effects = generator.beta(0.15, 6.0, true_effects)
        correction = benjamini_hochberg(np.concatenate([nulls, effects]).tolist(), alpha=FDR_ALPHA)
        rejected = np.array(correction.rejected)
        discoveries = int(rejected.sum())
        false_discoveries = int(rejected[:true_nulls].sum())
        proportions.append(false_discoveries / discoveries if discoveries else 0.0)
    realised = float(np.mean(proportions))
    assert realised == pytest.approx(0.044, abs=0.02)
    assert realised <= FDR_ALPHA + 0.01


def test_the_correction_still_finds_the_real_effects() -> None:
    """Controlling the error rate by rejecting nothing would also pass above."""
    correction = benjamini_hochberg([0.0001, 0.0002, 0.0003, 0.4, 0.5, 0.6, 0.7, 0.8])
    assert sum(correction.rejected) == 3
    assert correction.rejected[:3] == (True, True, True)


# --- kappa recovers known agreement ----------------------------------------


def test_kappa_recovers_perfect_agreement_and_chance_agreement() -> None:
    """The two ends of the scale, from data whose true answer is known.

    Identical raters must give exactly 1.0. Two raters drawing independently
    from the same distribution agree only by chance, which is what kappa is
    defined to report as zero - and it returns +0.039 on 600 cases, where raw
    agreement is about 26%.
    """
    categories = ["billing", "technical", "account", "general"]
    generator = np.random.default_rng(6)
    first = generator.choice(categories, 600, p=[0.3, 0.3, 0.2, 0.2]).tolist()

    identical = cohen_kappa(first, first, categories)
    assert identical.kappa == pytest.approx(1.0)
    assert identical.raw_agreement == pytest.approx(1.0)

    independent = generator.choice(categories, 600, p=[0.3, 0.3, 0.2, 0.2]).tolist()
    at_chance = cohen_kappa(first, independent, categories)
    assert at_chance.kappa is not None
    assert at_chance.kappa == pytest.approx(0.0, abs=0.08)
    # Raw agreement is far from zero even at chance, which is the reason kappa
    # exists and the reason it is reported instead.
    assert at_chance.raw_agreement > 0.2


def test_quadratic_weighting_recovers_a_planted_one_point_bias() -> None:
    """A judge consistently one point generous is a known, recoverable shape.

    Quadratic weights have to see this as a near miss rather than a complete
    disagreement, so the coefficient stays high while being clearly under 1.
    """
    scores = [1, 2, 3, 4, 5]
    human = [1, 2, 3, 4, 5] * 20
    generous = [min(5, value + 1) for value in human]
    weighted = cohen_kappa(human, generous, scores, weighting="quadratic")
    unweighted = cohen_kappa(human, generous, scores, weighting="unweighted")
    assert weighted.kappa is not None
    assert unweighted.kappa is not None
    assert weighted.kappa > unweighted.kappa
    assert 0.6 < weighted.kappa < 1.0
