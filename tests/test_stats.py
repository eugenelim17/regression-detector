"""Tests for the calibration statistics.

Checked against values computed by hand rather than against the
implementation's own output. A statistics module that is only tested for
self-consistency will happily agree with its own mistake, and this is the one
module in the project where a wrong number would look most authoritative.
"""

import pytest

from regressor.stats import (
    BOOTSTRAP_RESAMPLES,
    EXACT_MCNEMAR_MAX_DISCORDANT,
    MCNEMAR_CHI2,
    MCNEMAR_EXACT,
    benjamini_hochberg,
    bootstrap_kappa_interval,
    bootstrap_se_of_mean,
    cohen_kappa,
    independence_discordant_rate,
    interpret_kappa,
    mcnemar,
    mcnemar_p_value,
    mde_mcnemar,
    mde_paired_bootstrap,
    min_flips_for_significance,
    nearest_rank_percentile,
    paired_bootstrap_difference,
    summarise_repeats,
)

SCORES = (1, 2, 3, 4, 5)
CATEGORIES = ("billing", "technical", "account", "general")


# --- Cohen's kappa ----------------------------------------------------------


def test_unweighted_kappa_matches_a_hand_computed_example() -> None:
    """Counts [[20, 5], [10, 15]]: po = 0.70, pe = 0.50, kappa = 0.40."""
    first = ["yes"] * 25 + ["no"] * 25
    second = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15

    result = cohen_kappa(first, second, ("yes", "no"))

    assert result.n == 50
    assert result.raw_agreement == pytest.approx(0.70)
    assert result.kappa == pytest.approx(0.40)


def test_quadratic_kappa_matches_a_hand_computed_example() -> None:
    """Pairs (1,1), (1,2), (3,3), (3,1) over categories 1-3.

    Observed weighted disagreement 0.3125, expected 0.4375, so kappa is
    1 - 0.3125/0.4375 = 0.2857...
    """
    human = [1, 1, 3, 3]
    judge = [1, 2, 3, 1]

    result = cohen_kappa(human, judge, (1, 2, 3), weighting="quadratic")

    assert result.observed_disagreement == pytest.approx(0.3125)
    assert result.expected_disagreement == pytest.approx(0.4375)
    assert result.kappa == pytest.approx(0.2857142857, abs=1e-9)


def test_quadratic_weighting_forgives_being_one_point_out() -> None:
    """The reason to use it on an ordinal scale: 4-vs-5 is not 1-vs-5.

    One item disagrees in both cases; only the distance differs.
    """
    human = [1, 2, 3, 4, 5, 5]
    near = cohen_kappa(human, [1, 2, 3, 4, 5, 4], SCORES, weighting="quadratic")
    far = cohen_kappa(human, [1, 2, 3, 4, 5, 1], SCORES, weighting="quadratic")

    assert near.kappa is not None
    assert far.kappa is not None
    assert near.kappa > far.kappa
    assert near.observed_disagreement < far.observed_disagreement


def test_perfect_agreement_is_one() -> None:
    result = cohen_kappa([1, 3, 5, 2], [1, 3, 5, 2], SCORES, weighting="quadratic")
    assert result.kappa == pytest.approx(1.0)
    assert result.raw_agreement == 1.0
    assert result.within_one == 1.0


def test_kappa_is_undefined_when_both_raters_used_one_category() -> None:
    """Perfect raw agreement, no information. Reporting 1.0 would be a lie.

    This is the common case on a good prompt, where judged scores pile up on 5.
    """
    result = cohen_kappa([5, 5, 5], [5, 5, 5], SCORES, weighting="quadratic")

    assert result.kappa is None
    assert result.raw_agreement == 1.0
    assert result.undefined_reason is not None
    assert "single category" in result.undefined_reason
    assert result.interpretation.startswith("undefined")


def test_chance_level_agreement_is_about_zero() -> None:
    first = ["yes", "yes", "no", "no"]
    second = ["yes", "no", "yes", "no"]
    result = cohen_kappa(first, second, ("yes", "no"))
    assert result.kappa == pytest.approx(0.0)


def test_systematic_disagreement_is_negative() -> None:
    result = cohen_kappa(["yes", "no", "yes", "no"], ["no", "yes", "no", "yes"], ("yes", "no"))
    assert result.kappa is not None
    assert result.kappa < 0
    assert result.interpretation == "worse than chance"


def test_an_unused_category_does_not_move_an_unweighted_kappa() -> None:
    """A category with no marginal contributes to neither observed nor expected.

    Worth pinning down, because it is the opposite of what "declaring the
    categories changes the chance baseline" would suggest: for the unweighted
    coefficient it does not. What declaring them buys is a confusion matrix of
    fixed shape, so an unused category shows up as a row of zeros instead of
    disappearing.
    """
    human = ["billing", "billing", "technical"]
    judge = ["billing", "technical", "technical"]

    declared = cohen_kappa(human, judge, CATEGORIES)
    narrow = cohen_kappa(human, judge, ("billing", "technical"))

    assert declared.kappa == pytest.approx(0.4)
    assert declared.kappa == narrow.kappa
    assert declared.categories == CATEGORIES
    assert len(declared.confusion) == 4
    assert declared.confusion[2] == (0, 0, 0, 0)


def test_the_declared_scale_size_does_move_a_weighted_kappa() -> None:
    """Quadratic weights are scaled by (k-1)^2, so the scale length matters."""
    five = cohen_kappa([1, 2, 3], [1, 3, 3], SCORES, weighting="quadratic")
    three = cohen_kappa([1, 2, 3], [1, 3, 3], (1, 2, 3), weighting="quadratic")

    assert five.observed_disagreement != three.observed_disagreement


def test_the_confusion_matrix_records_the_shape_of_the_disagreement() -> None:
    """The coefficient cannot distinguish a biased rater from a noisy one."""
    result = cohen_kappa([3, 3, 3, 3], [4, 4, 4, 4], SCORES, weighting="quadratic")

    # Row 3 (index 2), column 4 (index 3) holds all four items.
    assert result.confusion[2][3] == 4
    assert result.within_one == 1.0


def test_no_overlap_is_undefined_rather_than_an_error() -> None:
    result = cohen_kappa([], [], SCORES)
    assert result.n == 0
    assert result.kappa is None
    assert result.undefined_reason == "no overlapping items to compare"


def test_mismatched_rater_lengths_are_refused() -> None:
    with pytest.raises(ValueError, match="lengths differ"):
        cohen_kappa([1, 2], [1], SCORES)


def test_a_rating_outside_the_registered_categories_is_refused() -> None:
    with pytest.raises(ValueError, match="outside the registered categories"):
        cohen_kappa([9], [1], SCORES)


@pytest.mark.parametrize(
    ("kappa", "expected"),
    [
        (None, "undefined - see the reason recorded alongside it"),
        (-0.1, "worse than chance"),
        (0.10, "slight"),
        (0.30, "fair"),
        (0.50, "moderate"),
        (0.70, "substantial"),
        (0.90, "almost perfect"),
        (1.00, "almost perfect"),
    ],
)
def test_interpretation_bands(kappa: float | None, expected: str) -> None:
    assert interpret_kappa(kappa) == expected


# --- McNemar ----------------------------------------------------------------


def test_six_one_directional_flips_is_the_significance_floor() -> None:
    """2 x 0.5^6 = 0.03125, and five flips give 0.0625."""
    assert mcnemar_p_value(6, 0) == pytest.approx(0.03125)
    assert mcnemar_p_value(5, 0) == pytest.approx(0.0625)
    assert min_flips_for_significance() == 6


def test_no_discordant_pairs_means_no_evidence() -> None:
    assert mcnemar_p_value(0, 0) == 1.0


def test_balanced_discordance_means_no_evidence() -> None:
    assert mcnemar_p_value(5, 5) == 1.0


def test_the_test_is_symmetric_in_direction() -> None:
    assert mcnemar_p_value(8, 2) == mcnemar_p_value(2, 8)


def test_significance_turns_over_sharply_at_small_discordant_counts() -> None:
    """2x(1+8)/256 = 0.070 against 2x(1+9)/512 = 0.039.

    One extra flipped case decides it, which is why the exact test is used
    rather than the chi-square approximation at these counts.
    """
    assert mcnemar_p_value(7, 1) == pytest.approx(0.0703125)
    assert mcnemar_p_value(8, 1) == pytest.approx(0.0390625)
    assert mcnemar_p_value(7, 1) > 0.05 > mcnemar_p_value(8, 1)


# --- minimum detectable effect, tier 1 --------------------------------------


def test_independence_discordant_rate_is_two_p_q() -> None:
    assert independence_discordant_rate(0.875) == pytest.approx(0.21875)


def test_a_bigger_dataset_detects_a_smaller_change() -> None:
    small = mde_mcnemar(96, pass_rate=0.875)
    large = mde_mcnemar(960, pass_rate=0.875)

    assert small.effect_pass_rate_points is not None
    assert large.effect_pass_rate_points is not None
    assert large.effect_pass_rate_points < small.effect_pass_rate_points


def test_the_mde_carries_the_assumption_that_produced_it() -> None:
    assumed = mde_mcnemar(96, pass_rate=0.875)
    supplied = mde_mcnemar(96, pass_rate=0.875, discordant_rate=0.10)

    assert "unrelated" in assumed.discordant_rate_source
    assert supplied.discordant_rate_source == "supplied"
    assert assumed.discordant_rate == pytest.approx(0.21875)


def test_the_assumed_discordant_rate_is_not_a_safe_bound_in_either_direction() -> None:
    """More noise means a larger MDE - but too little means none at all.

    At a moderate rate, assuming independence inflates the rate and so
    overstates the effect you need. At a very low rate the effect is capped by
    the rate itself and this n cannot resolve anything, so the same assumption
    understates the difficulty instead. Neither direction is uniformly safe,
    which is why the rate should be measured rather than assumed.
    """
    very_low = mde_mcnemar(96, pass_rate=0.875, discordant_rate=0.05)
    moderate = mde_mcnemar(96, pass_rate=0.875, discordant_rate=0.10)
    assumed = mde_mcnemar(96, pass_rate=0.875)

    assert very_low.effect_pass_rate_points is None
    assert moderate.effect_pass_rate_points is not None
    assert assumed.effect_pass_rate_points is not None
    assert moderate.effect_pass_rate_points < assumed.effect_pass_rate_points


def test_the_effect_never_exceeds_the_discordant_rate() -> None:
    """Every discordant pair pointing one way is the largest effect possible."""
    result = mde_mcnemar(96, pass_rate=0.875, discordant_rate=0.10)
    assert result.effect_pass_rate_points is not None
    assert result.effect_pass_rate_points <= 0.10


def test_an_underpowered_dataset_says_so_instead_of_guessing() -> None:
    result = mde_mcnemar(5, pass_rate=0.875, discordant_rate=0.02)
    assert result.effect_pass_rate_points is None
    assert result.note is not None
    assert "no effect is detectable" in result.note


def test_the_significance_floor_travels_with_the_mde() -> None:
    assert mde_mcnemar(96, pass_rate=0.875).min_flips_for_significance == 6


def test_the_effect_is_also_reported_in_cases() -> None:
    result = mde_mcnemar(96, pass_rate=0.875)
    assert result.effect_pass_rate_points is not None
    assert result.effect_cases == pytest.approx(result.effect_pass_rate_points * 96)


@pytest.mark.parametrize(("n", "rate"), [(0, 0.2), (-1, 0.2)])
def test_a_meaningless_n_is_refused(n: int, rate: float) -> None:
    with pytest.raises(ValueError, match="n must be positive"):
        mde_mcnemar(n, pass_rate=0.875, discordant_rate=rate)


def test_a_meaningless_discordant_rate_is_refused() -> None:
    with pytest.raises(ValueError, match="discordant_rate"):
        mde_mcnemar(96, pass_rate=0.875, discordant_rate=0.0)


# --- minimum detectable effect, tier 2 --------------------------------------


def test_the_bootstrap_se_is_about_the_analytic_one() -> None:
    values = [4.0, 5.0, 3.0, 5.0, 4.0, 5.0, 4.0, 2.0, 5.0, 4.0]
    analytic = (sum((value - 4.1) ** 2 for value in values) / 9) ** 0.5 / len(values) ** 0.5

    assert bootstrap_se_of_mean(values, resamples=4000, seed=1) == pytest.approx(analytic, rel=0.15)


def test_the_bootstrap_is_seeded_so_the_figure_does_not_move() -> None:
    values = [4.0, 5.0, 3.0, 5.0]
    assert bootstrap_se_of_mean(values, seed=7) == bootstrap_se_of_mean(values, seed=7)


def test_an_empty_sample_cannot_be_bootstrapped() -> None:
    with pytest.raises(ValueError, match="empty sample"):
        bootstrap_se_of_mean([])


def test_counting_judge_noise_widens_the_detectable_effect() -> None:
    scores = [5.0, 4.0, 5.0, 3.0, 5.0, 4.0, 5.0, 5.0]
    cases_only = mde_paired_bootstrap(len(scores), case_scores=scores)
    with_judge = mde_paired_bootstrap(len(scores), case_scores=scores, judge_run_sd=0.05)

    assert cases_only.effect_points is not None
    assert with_judge.effect_points is not None
    assert with_judge.effect_points > cases_only.effect_points
    assert "no measured noise floor" in cases_only.correlation_assumption


def test_the_judge_component_counts_both_runs() -> None:
    """Two runs each contribute the run-to-run sd, hence the sqrt(2)."""
    result = mde_paired_bootstrap(40, judge_run_sd=0.1)
    assert result.paired_se == pytest.approx(0.1 * 2**0.5)


def test_a_missing_variance_estimate_is_reported_not_invented() -> None:
    result = mde_paired_bootstrap(40)
    assert result.effect_points is None
    assert result.note is not None
    assert "no variance estimate available" in result.note


def test_the_multiplier_is_the_standard_two_sided_eighty_percent_power_one() -> None:
    result = mde_paired_bootstrap(40, judge_run_sd=0.1)
    assert result.effect_points is not None
    assert result.paired_se is not None
    # z(0.975) + z(0.80) = 1.95996 + 0.84162
    assert result.effect_points / result.paired_se == pytest.approx(2.80158, abs=1e-4)


# --- repeat summaries -------------------------------------------------------


def test_summarise_repeats_reports_the_spread() -> None:
    summary = summarise_repeats([0.875, 0.885, 0.865, 0.875])

    assert summary.n == 4
    assert summary.mean == pytest.approx(0.875)
    assert summary.sd == pytest.approx(0.0081649658, abs=1e-9)
    assert summary.minimum == 0.865
    assert summary.maximum == 0.885
    assert summary.span == pytest.approx(0.02)


def test_one_repeat_has_no_spread_rather_than_an_undefined_one() -> None:
    summary = summarise_repeats([0.9])
    assert summary.n == 1
    assert summary.sd == 0.0
    assert summary.span == 0.0


def test_no_repeats_summarises_to_empty() -> None:
    assert summarise_repeats([]).n == 0


def test_percentiles_are_real_observations() -> None:
    values = [0.1, 0.2, 0.3, 0.4, 0.9]
    assert nearest_rank_percentile(values, 0.5) == 0.3
    assert nearest_rank_percentile(values, 0.95) == 0.9
    assert nearest_rank_percentile(values, 0.0) == 0.1


def test_a_perfect_pass_rate_cannot_imply_a_discordant_rate() -> None:
    """2p(1-p) is zero at p=1, which is a reason to say so, not to crash.

    A tiny or perfectly-scored sample is a legitimate state - the first smoke
    run of a new prompt lands there.
    """
    result = mde_mcnemar(1, pass_rate=1.0)

    assert result.discordant_rate == 0.0
    assert result.effect_pass_rate_points is None
    assert result.note is not None
    assert "--discordant-rate" in result.note


def test_a_supplied_discordant_rate_is_still_validated() -> None:
    with pytest.raises(ValueError, match="discordant_rate"):
        mde_mcnemar(96, pass_rate=1.0, discordant_rate=0.0)


def test_one_judged_case_has_no_case_variance_rather_than_nan() -> None:
    """std(ddof=1) over one observation is a division by zero.

    Left unguarded it produces nan, and nan printed to four decimal places
    looks exactly like a measurement.
    """
    result = mde_paired_bootstrap(1, case_scores=[5.0])

    assert result.case_sd is None
    assert result.case_se is None
    assert result.effect_points is None
    assert result.note is not None
    assert "at least two" in result.note


def test_one_judged_case_with_a_noise_floor_still_reports_the_judge_component() -> None:
    result = mde_paired_bootstrap(1, case_scores=[5.0], judge_run_sd=0.05)

    assert result.case_se is None
    assert result.effect_points is not None
    assert "judge noise only" in result.correlation_assumption


# --- bootstrap interval for kappa -------------------------------------------


def test_the_interval_brackets_the_point_estimate() -> None:
    human = [5, 4, 5, 3, 4, 5, 5, 4, 3, 5, 4, 5, 4, 4, 5, 3, 5, 4, 5, 5]
    judge = [5, 5, 5, 3, 4, 4, 5, 4, 4, 5, 3, 5, 4, 5, 5, 3, 4, 4, 5, 5]

    interval = bootstrap_kappa_interval(human, judge, SCORES, weighting="quadratic")

    assert interval.point is not None
    assert interval.low is not None
    assert interval.high is not None
    assert interval.low <= interval.point <= interval.high
    assert interval.n == 20


def test_a_small_sample_gives_a_wide_interval() -> None:
    """Which is the whole reason to report it at these sample sizes."""
    human = [5, 4, 5, 3, 4, 5, 5, 4]
    judge = [5, 5, 5, 3, 4, 4, 5, 4]
    small = bootstrap_kappa_interval(human, judge, SCORES, weighting="quadratic")
    large = bootstrap_kappa_interval(human * 12, judge * 12, SCORES, weighting="quadratic")

    assert small.low is not None
    assert small.high is not None
    assert large.low is not None
    assert large.high is not None
    assert (small.high - small.low) > (large.high - large.low)


def test_a_point_estimate_above_the_bar_can_still_be_unsettled() -> None:
    """The case that matters: kappa 0.75 whose interval runs from 0.41 to 0.94.

    Twenty items with mostly-agreeing ordinal scores - the realistic shape of
    judge calibration data - put the point estimate comfortably above the
    conventional 0.6 while the interval straddles it. Acting on the point
    estimate here would be acting on a coin flip.
    """
    human = [5, 5, 4, 5, 4, 3, 5, 4, 5, 5, 4, 4, 5, 3, 5, 4, 5, 5, 4, 5]
    judge = [5, 4, 4, 5, 5, 3, 5, 4, 5, 5, 5, 4, 5, 4, 5, 4, 5, 5, 4, 5]

    interval = bootstrap_kappa_interval(human, judge, SCORES, weighting="quadratic")

    assert interval.point is not None
    assert interval.point > 0.6
    assert interval.spans(0.6) is True


def test_a_decisively_good_sample_does_not_straddle_the_bar() -> None:
    perfect = bootstrap_kappa_interval([1, 2, 3, 4, 5] * 8, [1, 2, 3, 4, 5] * 8, SCORES)
    assert perfect.spans(0.6) is False
    assert perfect.low is not None
    assert perfect.low > 0.6


def test_a_decisively_bad_sample_lands_wholly_below_the_bar() -> None:
    """Which is a real answer: the disagreement is not a small-sample artifact."""
    interval = bootstrap_kappa_interval(
        [5, 4, 3, 5, 4, 3, 5, 4], [4, 3, 5, 4, 5, 3, 4, 5], SCORES, weighting="quadratic"
    )

    assert interval.high is not None
    assert interval.high < 0.6
    assert interval.spans(0.6) is False


def test_concentrated_ratings_report_their_undefined_resamples() -> None:
    """Resampling a near-constant sample draws all-one-category sets.

    Kappa does not exist for those, and the share of them is itself the
    finding: it says the coefficient is not stable enough to read as a number.
    """
    human = [5] * 18 + [4]
    judge = [5] * 18 + [4]

    interval = bootstrap_kappa_interval(human, judge, SCORES, weighting="quadratic", resamples=500)

    assert interval.undefined_fraction > 0
    assert interval.note is not None


def test_an_entirely_constant_sample_has_no_interval_at_all() -> None:
    interval = bootstrap_kappa_interval([5] * 10, [5] * 10, SCORES, weighting="quadratic")

    assert interval.point is None
    assert interval.low is None
    assert interval.note is not None
    assert "single category" in interval.note or "concentrated" in interval.note
    # An absent interval must not read as "settled".
    assert interval.spans(0.6) is True


def test_the_interval_is_seeded() -> None:
    human = [5, 4, 3, 5, 4, 3, 5, 4]
    judge = [4, 3, 5, 4, 5, 3, 4, 5]
    first = bootstrap_kappa_interval(human, judge, SCORES, seed=3)
    second = bootstrap_kappa_interval(human, judge, SCORES, seed=3)
    assert (first.low, first.high) == (second.low, second.high)


def test_one_item_cannot_be_resampled() -> None:
    interval = bootstrap_kappa_interval([4], [5], SCORES, weighting="quadratic")
    assert interval.low is None
    assert interval.note == "too few items to resample"


# --- paired comparison ------------------------------------------------------
#
# The exact/approximate switch is tested from both sides of the boundary,
# because a comparison that silently used the chi-square approximation at six
# discordant pairs would report a p-value the data cannot support - and that is
# precisely the count a 96-case dataset produces.


def test_mcnemar_exact_p_value_matches_hand_computation() -> None:
    """Six flips all one way is 2 x 0.5^6 exactly."""
    result = mcnemar(both_pass=78, newly_broken=6, newly_fixed=0, both_fail=12)
    assert result.test == MCNEMAR_EXACT
    assert result.p_value == pytest.approx(2 * 0.5**6)
    assert result.p_value == pytest.approx(0.03125)


def test_mcnemar_uses_the_exact_test_up_to_the_boundary() -> None:
    """24 discordant pairs is still exact; the switch is at 25."""
    result = mcnemar(both_pass=70, newly_broken=24, newly_fixed=0, both_fail=2)
    assert result.discordant == EXACT_MCNEMAR_MAX_DISCORDANT - 1
    assert result.test == MCNEMAR_EXACT
    assert result.p_value == pytest.approx(2 * 0.5**24)


def test_mcnemar_switches_to_chi_square_at_twenty_five_discordant_pairs() -> None:
    """At the boundary the approximation takes over, and it disagrees.

    The two tests must not be interchangeable here, or the switch would be
    cosmetic: the exact p-value for 25 one-directional flips is about 26 times
    smaller than the approximation's.
    """
    result = mcnemar(both_pass=69, newly_broken=25, newly_fixed=0, both_fail=2)
    assert result.discordant == EXACT_MCNEMAR_MAX_DISCORDANT
    assert result.test == MCNEMAR_CHI2
    exact = 2 * 0.5**25
    assert result.p_value != pytest.approx(exact)
    assert result.p_value > exact


def test_mcnemar_continuity_correction_neutralises_a_difference_of_one() -> None:
    """(|b - c| - 1)^2 is zero when b and c differ by one, so p is exactly 1.

    Edwards' correction is subtracted, not added. Getting that sign backwards
    would make near-ties look significant, which is the direction that matters.
    """
    result = mcnemar(both_pass=60, newly_broken=13, newly_fixed=12, both_fail=11)
    assert result.test == MCNEMAR_CHI2
    assert result.p_value == 1.0


def test_mcnemar_derives_the_pass_rates_from_the_table() -> None:
    """Both pass rates and the pair count come from the four cells.

    Passing them in alongside the table is what lets a report state a delta
    that its own 2x2 contradicts.
    """
    result = mcnemar(both_pass=80, newly_broken=4, newly_fixed=1, both_fail=11)
    assert result.n_pairs == 96
    assert result.baseline_pass_rate == pytest.approx(84 / 96)
    assert result.candidate_pass_rate == pytest.approx(81 / 96)
    assert result.delta_cases == -3
    assert result.delta_pass_rate == pytest.approx(-3 / 96)
    assert result.discordant_rate == pytest.approx(5 / 96)


def test_mcnemar_reports_an_undefined_odds_ratio_when_every_flip_agrees() -> None:
    """b/c with a zero is undefined, and that is the clearest result, not a gap."""
    result = mcnemar(both_pass=78, newly_broken=6, newly_fixed=0, both_fail=12)
    assert result.odds_ratio is None
    assert result.odds_ratio_note is not None
    assert "same way" in result.odds_ratio_note

    unchanged = mcnemar(both_pass=84, newly_broken=0, newly_fixed=0, both_fail=12)
    assert unchanged.odds_ratio is None
    assert unchanged.odds_ratio_note is not None
    assert "no case changed verdict" in unchanged.odds_ratio_note


def test_mcnemar_odds_ratio_is_fixed_over_broken() -> None:
    result = mcnemar(both_pass=70, newly_broken=4, newly_fixed=8, both_fail=14)
    assert result.odds_ratio == pytest.approx(2.0)
    assert result.odds_ratio_note is None


def test_mcnemar_flags_a_discordant_count_below_the_significance_floor() -> None:
    """Fewer than six flips cannot reach alpha however they are arranged.

    "Not significant" then describes the dataset, not the change, and a report
    that did not separate the two would let an invisible regression read as a
    measured absence of one.
    """
    result = mcnemar(both_pass=84, newly_broken=4, newly_fixed=0, both_fail=8)
    assert result.underpowered is True
    assert result.significant is False
    assert result.min_flips_for_significance == 6

    detectable = mcnemar(both_pass=82, newly_broken=6, newly_fixed=0, both_fail=8)
    assert detectable.underpowered is False
    assert detectable.significant is True


def test_mcnemar_rejects_an_impossible_table() -> None:
    with pytest.raises(ValueError, match="negative"):
        mcnemar(both_pass=10, newly_broken=-1, newly_fixed=0, both_fail=0)
    with pytest.raises(ValueError, match="zero pairs"):
        mcnemar(both_pass=0, newly_broken=0, newly_fixed=0, both_fail=0)


def test_paired_bootstrap_resamples_pairs_rather_than_values() -> None:
    """A constant difference must give a zero-width interval.

    This is the test that pins the pairing. Every case moved by exactly +1, so
    there is no uncertainty about the mean difference at all. Resampling the
    two arrays independently would reintroduce the between-case spread - these
    scores range over four points - and report a wide interval around a
    quantity that is known exactly.
    """
    baseline = [1.0, 2.0, 3.0, 4.0, 5.0]
    candidate = [2.0, 3.0, 4.0, 5.0, 6.0]
    result = paired_bootstrap_difference(baseline, candidate)
    assert result.mean_difference == pytest.approx(1.0)
    assert result.ci_low == pytest.approx(1.0)
    assert result.ci_high == pytest.approx(1.0)
    assert result.excludes_zero is True


def test_paired_bootstrap_defaults_to_ten_thousand_resamples() -> None:
    result = paired_bootstrap_difference([4.0, 5.0, 3.0], [5.0, 5.0, 4.0])
    assert result.resamples == BOOTSTRAP_RESAMPLES
    assert result.resamples == 10_000
    assert result.confidence == 0.95


def test_paired_bootstrap_is_reproducible_for_a_seed() -> None:
    """An interval that moves when recomputed cannot be quoted in a report."""
    baseline = [4.0, 5.0, 5.0, 4.0, 3.0, 5.0, 4.0, 5.0]
    candidate = [4.0, 4.0, 5.0, 5.0, 3.0, 4.0, 4.0, 5.0]
    first = paired_bootstrap_difference(baseline, candidate, seed=7)
    again = paired_bootstrap_difference(baseline, candidate, seed=7)
    assert (first.ci_low, first.ci_high) == (again.ci_low, again.ci_high)


def test_paired_bootstrap_reports_an_effect_beside_its_p_value() -> None:
    """Both numbers, always. Either alone can describe the wrong conclusion.

    The differences have to vary for a standardised effect to exist at all -
    a uniform shift has no spread to divide by - so this sample degrades some
    cases and leaves others alone, which is also what a real prompt edit does.
    """
    baseline = [5.0, 5.0, 5.0, 4.0, 4.0, 4.0, 5.0, 5.0, 4.0, 5.0]
    candidate = [4.0, 5.0, 3.0, 4.0, 3.0, 4.0, 4.0, 5.0, 4.0, 4.0]
    result = paired_bootstrap_difference(baseline, candidate)
    assert result.baseline_mean == pytest.approx(4.6)
    assert result.candidate_mean == pytest.approx(4.0)
    assert result.mean_difference == pytest.approx(-0.6)
    assert result.standardised_effect is not None
    assert result.standardised_effect < 0
    assert result.p_value < 0.05
    assert result.excludes_zero is True


def test_paired_bootstrap_standardised_effect_is_undefined_without_spread() -> None:
    """d_z divides by the spread of the differences, and there isn't one."""
    result = paired_bootstrap_difference([4.0, 4.0, 4.0], [4.0, 4.0, 4.0])
    assert result.mean_difference == 0.0
    assert result.sd_of_differences == 0.0
    assert result.standardised_effect is None
    assert result.note is not None
    assert result.excludes_zero is False


def test_paired_bootstrap_refuses_an_unaligned_pair() -> None:
    with pytest.raises(ValueError, match="same length"):
        paired_bootstrap_difference([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="empty"):
        paired_bootstrap_difference([], [])


# --- multiple comparisons ---------------------------------------------------


def test_benjamini_hochberg_matches_a_hand_worked_example() -> None:
    """Six p-values, worked through by hand.

    Scaling each p by m/rank gives 0.006, 0.024, 0.078, 0.0615, 0.0504, 0.06.
    The step-up procedure then takes a running minimum from the largest p
    downwards, which pulls the third, fourth and fifth all down to 0.0504.
    Omitting that step leaves 0.078 above 0.0615 - a larger adjusted value for
    a smaller raw p, which inverts the ordering the method exists to respect.
    """
    correction = benjamini_hochberg([0.001, 0.008, 0.039, 0.041, 0.042, 0.06])
    assert correction.q_values == pytest.approx((0.006, 0.024, 0.0504, 0.0504, 0.0504, 0.06))
    assert correction.m == 6
    assert correction.rejected == (True, True, False, False, False, False)


def test_benjamini_hochberg_q_values_never_decrease_as_p_increases() -> None:
    """The monotonicity the running minimum exists to guarantee.

    Tested as a property over an awkward spread rather than one example,
    because this is the step that is easy to drop and whose absence leaves
    every other assertion about the correction still passing.
    """
    p_values = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.2, 0.35, 0.9, 0.95]
    correction = benjamini_hochberg(p_values)
    ordered = [q for _, q in sorted(zip(p_values, correction.q_values, strict=True))]
    assert ordered == sorted(ordered)


def test_benjamini_hochberg_is_uniform_when_every_p_sits_on_the_line() -> None:
    """p_i = i*alpha/m is the boundary case: every q equals alpha exactly."""
    correction = benjamini_hochberg([0.01, 0.02, 0.03, 0.04, 0.05])
    assert correction.q_values == pytest.approx((0.05,) * 5)


def test_benjamini_hochberg_preserves_input_order() -> None:
    """Callers zip q-values back against their own hypotheses."""
    correction = benjamini_hochberg([0.6, 0.001, 0.3])
    assert correction.q_values[1] < correction.q_values[2] < correction.q_values[0]
    assert correction.q_values[0] == pytest.approx(0.6)


def test_benjamini_hochberg_clips_at_one_and_handles_nothing() -> None:
    assert all(q <= 1.0 for q in benjamini_hochberg([0.9, 0.95, 0.99]).q_values)
    empty = benjamini_hochberg([])
    assert empty.q_values == ()
    assert empty.m == 0
    assert empty.any_rejected is False
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        benjamini_hochberg([0.5, 1.5])
