"""Tests for the eval runner.

Every test drives a stub provider. The behaviours under test are the ones that
would be expensive or dangerous to get wrong in a real run: what gets retried
and what deliberately does not, what the cache key separates, that the
concurrency bound is a real bound, and that a spend ceiling stops the run
instead of being discovered afterwards on an invoice.
"""

from collections.abc import Sequence
from pathlib import Path

import pytest

from regressor.contracts import ClassificationOutput, ClassificationResult, EmailInput
from regressor.dataset import GoldenExample
from regressor.judge import JudgeConfig
from regressor.pricing import PricingError
from regressor.runner import (
    STATUS_ABORTED,
    STATUS_COMPLETE,
    BudgetGuard,
    RetryPolicy,
    RunnerConfig,
    RunnerError,
    RunSummary,
    backoff_delay,
    cache_key,
    classify_with_retry,
    estimate_run_cost_usd,
    input_hash,
    is_provider_failure,
    is_retryable,
    run_eval,
    with_samples,
)
from regressor.store import KIND_CALIBRATION, KIND_EVAL, Store, connect
from tests.factories import MODEL, UNPRICED_MODEL, golden, prompt_config
from tests.stubs import (
    StubProvider,
    classification,
    malformed,
    rate_limited,
    server_error,
    timed_out,
    verdict,
)

REFERENCE = "Customer reports the export button returning a 500."


@pytest.fixture
def store() -> Store:
    return connect(Path(":memory:"))


async def no_sleep(_delay: float) -> None:
    """Collapse backoff so the suite does not wait out a retry schedule."""
    return None


def fixed_random() -> float:
    return 0.5


async def evaluate(
    store: Store,
    provider: StubProvider,
    examples: Sequence[GoldenExample],
    *,
    settings: RunnerConfig | None = None,
) -> RunSummary:
    return await run_eval(
        examples,
        prompt_config(),
        store=store,
        settings=settings if settings is not None else RunnerConfig(judge=None),
        client=provider.client,
        sleep=no_sleep,
        random_fraction=fixed_random,
    )


def many(count: int, **overrides: object) -> list[GoldenExample]:
    """`count` cases with distinct bodies.

    Distinct text matters: the cache is keyed on the rendered email, so cases
    that share wording legitimately share one cached response and a test built
    from identical bodies would measure the cache rather than the runner.
    """
    return [
        golden(
            f"gold_{index:04d}",
            body=f"Problem number {index}: the export button returns a 500.",
            **overrides,  # type: ignore[arg-type]
        )
        for index in range(1, count + 1)
    ]


def failure(
    *,
    error_type: str | None = None,
    status_code: int | None = None,
    parse_ok: bool = False,
) -> ClassificationResult:
    return ClassificationResult(
        email_id="gold_0001",
        output=(ClassificationOutput(category="technical", summary="ok") if parse_ok else None),
        raw_text="",
        parse_ok=parse_ok,
        latency_ms=10.0,
        prompt_tokens=0,
        completion_tokens=0,
        model_snapshot=MODEL,
        content_hash="c" * 64,
        error="boom" if not parse_ok else None,
        error_type=error_type,
        status_code=status_code,
    )


# --- what gets retried ------------------------------------------------------


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504, 408])
def test_transient_statuses_are_retryable(status: int) -> None:
    assert is_retryable(failure(error_type="APIStatusError", status_code=status)) is True


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_client_errors_are_not_retryable(status: int) -> None:
    """A rejected key or a malformed request fails identically forever."""
    assert is_retryable(failure(error_type="APIStatusError", status_code=status)) is False


def test_transport_failures_without_a_status_are_retryable() -> None:
    assert is_retryable(failure(error_type="APITimeoutError")) is True
    assert is_retryable(failure(error_type="APIConnectionError")) is True


def test_a_schema_failure_is_never_retried() -> None:
    """It is a data point about the model, not a transport fault.

    Asking again until the model complies is exactly the repair that would hide
    the regression this system exists to detect.
    """
    assert is_retryable(failure(error_type="ValidationError")) is False


def test_a_successful_call_is_not_retried() -> None:
    assert is_retryable(failure(parse_ok=True)) is False


def test_backoff_grows_and_is_capped() -> None:
    policy = RetryPolicy(base_delay_s=1.0, max_delay_s=4.0, jitter=False)
    assert [backoff_delay(policy, attempt, 1.0) for attempt in (1, 2, 3, 4)] == [
        1.0,
        2.0,
        4.0,
        4.0,
    ]


def test_jitter_scales_the_delay_so_retries_do_not_resynchronise() -> None:
    policy = RetryPolicy(base_delay_s=1.0, jitter=True)
    assert backoff_delay(policy, 2, 0.25) == pytest.approx(0.5)


async def test_a_rate_limited_call_is_retried_until_it_succeeds() -> None:
    provider = StubProvider(feature=[rate_limited(), server_error(), classification()])
    delays: list[float] = []

    async def record(delay: float) -> None:
        delays.append(delay)

    result, retries = await classify_with_retry(
        EmailInput(id="gold_0001", body="broken"),
        prompt_config(),
        client=provider.client,
        policy=RetryPolicy(max_attempts=3, base_delay_s=1.0, jitter=False),
        sleep=record,
        random_fraction=fixed_random,
    )

    assert result.parse_ok is True
    assert retries == 2
    assert provider.feature_calls == 3
    assert delays == [1.0, 2.0]


async def test_retries_stop_at_max_attempts_and_the_failure_is_recorded() -> None:
    provider = StubProvider(feature=[timed_out()])

    result, retries = await classify_with_retry(
        EmailInput(id="gold_0001", body="broken"),
        prompt_config(),
        client=provider.client,
        policy=RetryPolicy(max_attempts=3),
        sleep=no_sleep,
        random_fraction=fixed_random,
    )

    assert result.parse_ok is False
    assert result.error_type == "APITimeoutError"
    assert retries == 2
    assert provider.feature_calls == 3


async def test_a_malformed_response_is_not_asked_again() -> None:
    provider = StubProvider(feature=[malformed(), classification()])

    result, retries = await classify_with_retry(
        EmailInput(id="gold_0001", body="broken"),
        prompt_config(),
        client=provider.client,
        policy=RetryPolicy(max_attempts=3),
        sleep=no_sleep,
        random_fraction=fixed_random,
    )

    assert result.parse_ok is False
    assert retries == 0
    assert provider.feature_calls == 1


# --- the cache key ----------------------------------------------------------


def base_key(**overrides: object) -> str:
    arguments: dict[str, object] = {
        "prompt_hash": "a" * 64,
        "model_snapshot": MODEL,
        "input_hash_hex": input_hash("Export broken", "The export button 500s."),
        "sample_index": 0,
        "temperature": 0.0,
    }
    arguments.update(overrides)
    return cache_key(**arguments)  # type: ignore[arg-type]


def test_the_cache_key_is_stable_for_an_unchanged_call() -> None:
    assert base_key() == base_key()


@pytest.mark.parametrize(
    "override",
    [
        {"prompt_hash": "b" * 64},
        {"model_snapshot": "gpt-4o-2024-08-06"},
        {"sample_index": 1},
        {"input_hash_hex": input_hash(None, "something else")},
    ],
)
def test_every_identity_component_separates_the_key(override: dict[str, object]) -> None:
    assert base_key(**override) != base_key()


def test_temperature_separates_the_key() -> None:
    """Without this, a sampled run would be served cached greedy answers.

    Every sample would then come back identical and the run would report zero
    run-to-run variance - the one number a sampled run exists to measure.
    """
    assert base_key(temperature=0.7) != base_key()


def test_the_input_hash_follows_the_text_not_the_case_id() -> None:
    assert input_hash("s", "body") == input_hash("s", "body")
    assert input_hash("s", "body") != input_hash("s", "body edited")


# --- a whole run ------------------------------------------------------------


async def test_a_run_records_a_row_for_every_grader_and_case(store: Store) -> None:
    provider = StubProvider(feature=[classification()])
    examples = [golden("gold_0001"), golden("gold_0002", expected="billing")]

    summary = await evaluate(store, provider, examples)

    assert summary.status == STATUS_COMPLETE
    assert summary.units_completed == 2
    assert provider.feature_calls == 2
    # Tier 1 plus the two measurements; tier 2 is off in this run.
    assert {entry.grader_name for entry in store.aggregate(summary.run_id)} == {
        "category_match",
        "parse_valid",
        "latency_ms",
        "cost_usd",
    }
    assert store.aggregate_grader(summary.run_id, "category_match").n == 2


async def test_the_run_row_records_what_produced_the_scores(store: Store) -> None:
    provider = StubProvider(feature=[classification()], judge=[verdict()])
    settings = RunnerConfig(judge=JudgeConfig())

    summary = await evaluate(
        store, provider, [golden("gold_0001", reference_summary=REFERENCE)], settings=settings
    )

    record = store.fetch_run(summary.run_id)
    assert record is not None
    assert record.status == STATUS_COMPLETE
    assert record.prompt_hash == prompt_config().content_hash
    assert record.model_snapshot == MODEL
    assert record.judge_snapshot == JudgeConfig().model_snapshot
    assert len(record.dataset_hash) == 64


async def test_a_failed_call_is_recorded_rather_than_raised(store: Store) -> None:
    provider = StubProvider(feature=[malformed()])

    summary = await evaluate(store, provider, [golden("gold_0001")])

    assert summary.status == STATUS_COMPLETE
    assert store.aggregate_grader(summary.run_id, "parse_valid").pass_rate == 0.0
    assert store.aggregate_grader(summary.run_id, "category_match").pass_rate == 0.0


async def test_an_empty_selection_is_refused(store: Store) -> None:
    """A run over zero cases would record a passing run that measured nothing."""
    with pytest.raises(RunnerError, match="nothing to evaluate"):
        await evaluate(store, StubProvider(feature=[classification()]), [])


async def test_results_carry_the_reason_a_grader_gave(store: Store) -> None:
    provider = StubProvider(feature=[classification(category="billing")])

    summary = await evaluate(store, provider, [golden("gold_0001", expected="technical")])

    rows = store.fetch_results(summary.run_id, "category_match")
    assert rows[0].reason is not None
    assert "billing" in rows[0].reason


# --- caching ----------------------------------------------------------------


async def test_a_second_identical_run_calls_nothing(store: Store) -> None:
    examples = [golden("gold_0001"), golden("gold_0002")]
    first = StubProvider(feature=[classification()])
    await evaluate(store, first, examples)

    second = StubProvider(feature=[classification()])
    summary = await evaluate(store, second, examples)

    assert second.feature_calls == 0
    assert summary.cache_hits == 2
    assert store.totals(summary.run_id).cache_hit_rate == 1.0


async def test_no_cache_calls_the_provider_again(store: Store) -> None:
    examples = [golden("gold_0001")]
    await evaluate(store, StubProvider(feature=[classification()]), examples)

    provider = StubProvider(feature=[classification()])
    summary = await evaluate(
        store, provider, examples, settings=RunnerConfig(judge=None, use_cache=False)
    )

    assert provider.feature_calls == 1
    assert summary.cache_hits == 0


async def test_editing_a_case_invalidates_only_that_cached_response(store: Store) -> None:
    examples = [golden("gold_0001"), golden("gold_0002")]
    await evaluate(store, StubProvider(feature=[classification()]), examples)

    edited = [examples[0], golden("gold_0002", body="A different problem entirely.")]
    provider = StubProvider(feature=[classification()])
    summary = await evaluate(store, provider, edited)

    assert provider.feature_calls == 1
    assert summary.cache_hits == 1


async def test_a_recorded_failure_is_cached_too(store: Store) -> None:
    """Re-asking on the next run would make a flaky provider look like a flaky prompt."""
    examples = [golden("gold_0001")]
    await evaluate(store, StubProvider(feature=[malformed()]), examples)

    provider = StubProvider(feature=[classification()])
    summary = await evaluate(store, provider, examples)

    assert provider.feature_calls == 0
    assert store.aggregate_grader(summary.run_id, "parse_valid").pass_rate == 0.0


# --- samples ----------------------------------------------------------------


async def test_samples_run_each_case_more_than_once(store: Store) -> None:
    provider = StubProvider(feature=[classification()])

    summary = await evaluate(
        store,
        provider,
        [golden("gold_0001")],
        settings=with_samples(RunnerConfig(judge=None), 3),
    )

    assert provider.feature_calls == 3
    assert summary.units_planned == 3
    assert store.aggregate_grader(summary.run_id, "category_match").n == 3
    assert {row.sample_index for row in store.fetch_results(summary.run_id)} == {0, 1, 2}


async def test_samples_are_not_served_from_one_cached_answer(store: Store) -> None:
    """Each repeat is a real call, which is what makes variance measurable."""
    provider = StubProvider(feature=[classification()])

    await evaluate(
        store,
        provider,
        [golden("gold_0001")],
        settings=with_samples(RunnerConfig(judge=None), 4),
    )

    assert provider.feature_calls == 4
    assert store.cache_size() == 4


# --- concurrency ------------------------------------------------------------


async def test_concurrency_is_bounded(store: Store) -> None:
    provider = StubProvider(feature=[classification()])

    await evaluate(store, provider, many(20), settings=RunnerConfig(judge=None, concurrency=4))

    assert provider.feature_calls == 20
    assert provider.max_in_flight <= 4


async def test_a_judged_run_does_not_double_the_bound(store: Store) -> None:
    """One permit covers the unit, so tier 2 cannot silently double the load."""
    provider = StubProvider(feature=[classification()], judge=[verdict()])

    await evaluate(
        store,
        provider,
        many(12, reference_summary=REFERENCE),
        settings=RunnerConfig(judge=JudgeConfig(), concurrency=3),
    )

    assert provider.max_in_flight <= 3


@pytest.mark.parametrize("value", [0, -1])
def test_a_meaningless_concurrency_is_refused(value: int) -> None:
    with pytest.raises(RunnerError, match="concurrency"):
        RunnerConfig(concurrency=value)


def test_a_meaningless_sample_count_is_refused() -> None:
    with pytest.raises(RunnerError, match="samples"):
        RunnerConfig(samples=0)


# --- tier 2 -----------------------------------------------------------------


async def test_tier_two_is_skipped_entirely_without_a_judge(store: Store) -> None:
    provider = StubProvider(feature=[classification()], judge=[verdict()])

    summary = await evaluate(store, provider, [golden("gold_0001", reference_summary=REFERENCE)])

    assert provider.judge_calls == 0
    assert "summary_quality" not in store.grader_names(summary.run_id)


async def test_the_judge_only_sees_cases_that_have_a_reference(store: Store) -> None:
    provider = StubProvider(feature=[classification()], judge=[verdict()])
    examples = [
        golden("gold_0001", reference_summary=REFERENCE),
        golden("gold_0002", reference_summary=None),
    ]

    summary = await evaluate(store, provider, examples, settings=RunnerConfig(judge=JudgeConfig()))

    assert provider.judge_calls == 1
    assert store.aggregate_grader(summary.run_id, "summary_quality").n == 1
    assert store.aggregate_grader(summary.run_id, "category_match").n == 2


async def test_a_judge_failure_lowers_coverage_and_is_reported(store: Store) -> None:
    provider = StubProvider(feature=[classification()], judge=[server_error()])

    summary = await evaluate(
        store,
        provider,
        [golden("gold_0001", reference_summary=REFERENCE)],
        settings=RunnerConfig(judge=JudgeConfig()),
    )

    assert summary.judge_calls == 1
    assert summary.judge_failures == 1
    assert "summary_quality" not in store.grader_names(summary.run_id)
    assert store.aggregate_grader(summary.run_id, "category_match").n == 1


async def test_a_judged_score_is_recorded_with_its_reason(store: Store) -> None:
    provider = StubProvider(
        feature=[classification()], judge=[verdict(score=5, reason="Keeps the error code.")]
    )

    summary = await evaluate(
        store,
        provider,
        [golden("gold_0001", reference_summary=REFERENCE)],
        settings=RunnerConfig(judge=JudgeConfig()),
    )

    rows = store.fetch_results(summary.run_id, "summary_quality")
    assert rows[0].score == 5.0
    assert rows[0].reason == "Keeps the error code."


# --- spend ------------------------------------------------------------------


def test_the_guard_allows_everything_without_a_limit() -> None:
    guard = BudgetGuard(None)
    assert guard.reserve(1_000.0) is True
    assert guard.aborted is False


def test_the_guard_refuses_a_call_that_would_pass_the_ceiling() -> None:
    guard = BudgetGuard(0.01)
    assert guard.reserve(0.008) is True
    guard.settle(0.008, 0.008)
    assert guard.reserve(0.008) is False
    assert guard.aborted is True
    assert guard.aborted_reason is not None
    assert "budget" in guard.aborted_reason


def test_in_flight_reservations_count_against_the_ceiling() -> None:
    """Eight concurrent calls must not each see the same low total and proceed."""
    guard = BudgetGuard(0.01)
    assert guard.reserve(0.006) is True
    assert guard.reserve(0.006) is False


def test_the_guard_reconciles_an_estimate_against_the_real_cost() -> None:
    guard = BudgetGuard(1.0)
    guard.reserve(0.5)
    guard.settle(0.5, 0.1)
    assert guard.spent_usd == pytest.approx(0.1)
    assert guard.reserve(0.5) is True


def test_judge_spend_is_reserved_separately_from_the_classification_call() -> None:
    """A unit can replay one call and pay for the other, so they reserve apart."""
    guard = BudgetGuard(0.01)
    assert guard.reserve(0.004) is True
    guard.settle(0.004, 0.004)
    assert guard.reserve(0.004) is True
    guard.settle(0.004, 0.004)
    assert guard.reserve(0.004) is False
    assert guard.aborted is True


async def test_a_tiny_budget_aborts_the_run_and_keeps_what_it_graded(store: Store) -> None:
    provider = StubProvider(feature=[classification()])

    summary = await evaluate(
        store,
        provider,
        many(10),
        settings=RunnerConfig(judge=None, concurrency=1, budget_usd=0.0002),
    )

    assert summary.status == STATUS_ABORTED
    assert summary.aborted_reason is not None
    assert summary.units_skipped > 0
    assert summary.units_completed + summary.units_skipped == 10
    assert provider.feature_calls == summary.units_completed
    # The expensive part - the rows already paid for - survives the abort.
    assert store.aggregate_grader(summary.run_id, "category_match").n == summary.units_completed
    record = store.fetch_run(summary.run_id)
    assert record is not None
    assert record.status == STATUS_ABORTED


async def test_an_aborted_run_is_never_recorded_as_complete(store: Store) -> None:
    provider = StubProvider(feature=[classification()])

    summary = await evaluate(
        store,
        provider,
        many(5),
        settings=RunnerConfig(judge=None, concurrency=1, budget_usd=0.00005),
    )

    assert store.latest_complete_run(prompt_config().content_hash, MODEL) is None
    assert summary.ok is False


async def test_a_budget_on_an_unpriced_model_refuses_before_calling_anything(
    store: Store,
) -> None:
    """A ceiling that cannot be measured is not a ceiling."""
    provider = StubProvider(feature=[classification()])

    with pytest.raises(PricingError, match="no price on file"):
        await run_eval(
            [golden("gold_0001")],
            prompt_config(model_snapshot=UNPRICED_MODEL),
            store=store,
            settings=RunnerConfig(judge=None, budget_usd=1.0),
            client=provider.client,
            sleep=no_sleep,
        )

    assert provider.feature_calls == 0


async def test_cached_rows_do_not_spend_the_budget_again(store: Store) -> None:
    examples = many(5)
    await evaluate(store, StubProvider(feature=[classification()]), examples)

    provider = StubProvider(feature=[classification()])
    summary = await evaluate(
        store,
        provider,
        examples,
        settings=RunnerConfig(judge=None, budget_usd=0.0000001),
    )

    assert summary.status == STATUS_COMPLETE
    assert summary.cache_hits == 5
    assert summary.spent_usd == 0.0


def test_a_budget_of_zero_or_less_is_refused() -> None:
    with pytest.raises(RunnerError, match="budget"):
        RunnerConfig(budget_usd=0.0)


# --- estimates --------------------------------------------------------------


def test_the_run_estimate_scales_with_cases_and_samples() -> None:
    examples = [golden("gold_0001"), golden("gold_0002")]
    one = estimate_run_cost_usd(examples, prompt_config())
    three = estimate_run_cost_usd(examples, prompt_config(), samples=3)

    assert one is not None
    assert three is not None
    assert three == pytest.approx(one * 3)


def test_the_estimate_includes_the_judge_only_for_judged_cases() -> None:
    plain = [golden("gold_0001")]
    judged = [golden("gold_0001", reference_summary=REFERENCE)]

    without = estimate_run_cost_usd(judged, prompt_config())
    with_judge_unjudged = estimate_run_cost_usd(plain, prompt_config(), judge=JudgeConfig())
    with_judge = estimate_run_cost_usd(judged, prompt_config(), judge=JudgeConfig())

    assert without == pytest.approx(with_judge_unjudged)
    assert with_judge is not None
    assert without is not None
    assert with_judge > without


def test_an_unpriced_model_estimates_to_nothing_rather_than_zero() -> None:
    """Showing $0.00 for an unknown price is a lie a reader would act on."""
    assert (
        estimate_run_cost_usd([golden("gold_0001")], prompt_config(model_snapshot=UNPRICED_MODEL))
        is None
    )


# --- progress ---------------------------------------------------------------


async def test_progress_is_reported_for_every_unit(store: Store) -> None:
    provider = StubProvider(feature=[classification()])
    seen: list[tuple[int, int]] = []

    await run_eval(
        many(5),
        prompt_config(),
        store=store,
        settings=RunnerConfig(judge=None),
        client=provider.client,
        sleep=no_sleep,
        on_progress=lambda done, total: seen.append((done, total)),
    )

    assert len(seen) == 5
    assert seen[-1] == (5, 5)


# --- the judge cache --------------------------------------------------------
#
# Tier 2 is the expensive half of a run, so replaying only tier 1 would leave
# most of the cost of a re-run in place - and, before this was cached, let a
# judged re-run report spending nothing while the judge was called again.


async def test_a_second_judged_run_replays_the_verdicts(store: Store) -> None:
    examples = many(3, reference_summary=REFERENCE)
    settings = RunnerConfig(judge=JudgeConfig())
    first = StubProvider(feature=[classification()], judge=[verdict()])
    await evaluate(store, first, examples, settings=settings)
    assert first.judge_calls == 3

    second = StubProvider(feature=[classification()], judge=[verdict()])
    summary = await evaluate(store, second, examples, settings=settings)

    assert second.feature_calls == 0
    assert second.judge_calls == 0
    assert summary.cache_hits == 3
    assert summary.judge_cache_hits == 3
    assert summary.spent_usd == 0.0
    # The scores are still recorded in full, from the replayed verdicts.
    assert store.aggregate_grader(summary.run_id, "summary_quality").n == 3


async def test_a_replayed_run_reports_no_spend_and_a_fresh_one_does(store: Store) -> None:
    examples = many(2, reference_summary=REFERENCE)
    settings = RunnerConfig(judge=JudgeConfig())
    provider = StubProvider(feature=[classification()], judge=[verdict()])

    fresh = await evaluate(store, provider, examples, settings=settings)
    replay = await evaluate(
        store,
        StubProvider(feature=[classification()], judge=[verdict()]),
        examples,
        settings=settings,
    )

    assert fresh.spent_usd > 0.0
    assert replay.spent_usd == 0.0


async def test_no_cache_asks_the_judge_again(store: Store) -> None:
    examples = many(2, reference_summary=REFERENCE)
    await evaluate(
        store,
        StubProvider(feature=[classification()], judge=[verdict()]),
        examples,
        settings=RunnerConfig(judge=JudgeConfig()),
    )

    provider = StubProvider(feature=[classification()], judge=[verdict()])
    summary = await evaluate(
        store,
        provider,
        examples,
        settings=RunnerConfig(judge=JudgeConfig(), use_cache=False),
    )

    assert provider.judge_calls == 2
    assert summary.judge_cache_hits == 0


async def test_editing_the_rubric_invalidates_stored_verdicts(store: Store) -> None:
    """A rubric edit changes what the score means, so old verdicts cannot stand."""
    examples = many(2, reference_summary=REFERENCE)
    await evaluate(
        store,
        StubProvider(feature=[classification()], judge=[verdict()]),
        examples,
        settings=RunnerConfig(judge=JudgeConfig()),
    )

    provider = StubProvider(feature=[classification()], judge=[verdict()])
    summary = await evaluate(
        store,
        provider,
        examples,
        settings=RunnerConfig(judge=JudgeConfig(rubric_version="v2")),
    )

    assert provider.judge_calls == 2
    assert summary.judge_cache_hits == 0


async def test_a_different_summary_is_judged_afresh(store: Store) -> None:
    """The verdict is keyed on the candidate, so a changed answer is re-judged."""
    examples = many(1, reference_summary=REFERENCE)
    settings = RunnerConfig(judge=JudgeConfig(), use_cache=True)
    await evaluate(
        store,
        StubProvider(feature=[classification(summary="First wording.")], judge=[verdict()]),
        examples,
        settings=settings,
    )

    provider = StubProvider(
        feature=[classification(summary="Different wording entirely.")], judge=[verdict()]
    )
    summary = await evaluate(
        store,
        provider,
        examples,
        settings=RunnerConfig(judge=JudgeConfig(), use_cache=False),
    )

    assert provider.judge_calls == 1
    assert summary.judge_cache_hits == 0


async def test_a_failed_verdict_is_not_cached(store: Store) -> None:
    """A judge outage is infrastructure noise, not a property of the case."""
    examples = many(1, reference_summary=REFERENCE)
    settings = RunnerConfig(judge=JudgeConfig())
    await evaluate(
        store,
        StubProvider(feature=[classification()], judge=[server_error()]),
        examples,
        settings=settings,
    )
    assert store.judge_cache_size() == 0

    provider = StubProvider(feature=[classification()], judge=[verdict()])
    summary = await evaluate(store, provider, examples, settings=settings)

    assert provider.judge_calls == 1
    assert store.aggregate_grader(summary.run_id, "summary_quality").n == 1


async def test_a_unit_that_paid_for_a_judge_call_is_not_recorded_as_cached(
    store: Store,
) -> None:
    """Calling it a cache hit is how a run under-reports what it spent."""
    examples = many(1, reference_summary=REFERENCE)
    await evaluate(
        store,
        StubProvider(feature=[classification()], judge=[verdict()]),
        examples,
        settings=RunnerConfig(judge=None),
    )

    provider = StubProvider(feature=[classification()], judge=[verdict()])
    summary = await evaluate(store, provider, examples, settings=RunnerConfig(judge=JudgeConfig()))

    assert provider.feature_calls == 0
    assert provider.judge_calls == 1
    assert summary.spent_usd > 0.0
    assert {row.cached for row in store.fetch_results(summary.run_id)} == {False}
    assert store.totals(summary.run_id).cache_hits == 0


async def test_a_judge_refusal_keeps_the_tier_one_result_already_paid_for(
    store: Store,
) -> None:
    """Dropping the whole unit would discard data the run has already bought.

    By the time grading starts the classification call has been made and paid
    for, and the deterministic graders cost nothing to run.
    """
    examples = many(4, reference_summary=REFERENCE)
    provider = StubProvider(feature=[classification()], judge=[verdict()])

    summary = await evaluate(
        store,
        provider,
        examples,
        settings=RunnerConfig(judge=JudgeConfig(), concurrency=1, budget_usd=0.0025),
    )

    assert summary.status == STATUS_ABORTED
    assert summary.tier2_skipped_for_budget > 0
    tier1 = store.aggregate_grader(summary.run_id, "category_match")
    tier2 = store.aggregate_grader(summary.run_id, "summary_quality")
    # Every case that reached the grader kept its tier-1 row; at least one of
    # them has no tier-2 row because the ceiling stopped the judge.
    assert tier1.n > tier2.n
    assert tier1.n >= provider.feature_calls


async def test_a_ceiling_stops_a_judge_only_spend(store: Store) -> None:
    """The hole this closes: a cache-warm judged run used to spend unchecked."""
    examples = many(6, reference_summary=REFERENCE)
    await evaluate(
        store,
        StubProvider(feature=[classification()], judge=[verdict()]),
        examples,
        settings=RunnerConfig(judge=None),
    )

    provider = StubProvider(feature=[classification()], judge=[verdict()])
    summary = await evaluate(
        store,
        provider,
        examples,
        settings=RunnerConfig(judge=JudgeConfig(), concurrency=1, budget_usd=0.004),
    )

    assert summary.status == STATUS_ABORTED
    assert provider.feature_calls == 0
    assert provider.judge_calls < 6
    assert summary.units_skipped > 0


async def test_an_eval_run_is_recorded_as_a_baseline_candidate(store: Store) -> None:
    summary = await evaluate(store, StubProvider(feature=[classification()]), [golden()])

    record = store.fetch_run(summary.run_id)
    assert record is not None
    assert record.kind == KIND_EVAL
    assert (
        store.latest_complete_run(
            prompt_config().content_hash, MODEL, dataset_hash=record.dataset_hash
        )
        is not None
    )


async def test_a_calibration_repeat_does_not_overwrite_the_response_cache(
    store: Store,
) -> None:
    """Otherwise one arbitrary repeat defines what every later cached eval sees.

    Measured for real: a noise-floor run ended on the unlucky answer for one
    case, and the next cached baseline read a percentage point lower as a
    result.
    """
    examples = [golden("gold_0001")]
    await evaluate(
        store,
        StubProvider(feature=[classification(category="billing")]),
        examples,
        settings=RunnerConfig(judge=None),
    )

    await run_eval(
        examples,
        prompt_config(),
        store=store,
        settings=RunnerConfig(judge=None, use_cache=False, kind=KIND_CALIBRATION),
        client=StubProvider(feature=[classification(category="general")]).client,
        sleep=no_sleep,
    )

    replay = StubProvider(feature=[classification(category="technical")])
    summary = await evaluate(store, replay, examples)

    assert replay.feature_calls == 0
    rows = store.fetch_results(summary.run_id, "category_match")
    assert '"category":"billing"' in rows[0].raw_output.replace(" ", "")


async def test_a_calibration_repeat_does_not_replay_judge_verdicts(store: Store) -> None:
    """Replaying them would make the judge look perfectly deterministic.

    Which is the quantity the noise floor exists to measure.
    """
    examples = [golden("gold_0001", reference_summary="A reference.")]
    judged = RunnerConfig(judge=JudgeConfig())
    await evaluate(
        store,
        StubProvider(feature=[classification()], judge=[verdict(score=5)]),
        examples,
        settings=judged,
    )

    provider = StubProvider(feature=[classification()], judge=[verdict(score=3)])
    summary = await run_eval(
        examples,
        prompt_config(),
        store=store,
        settings=RunnerConfig(judge=JudgeConfig(), use_cache=False, kind=KIND_CALIBRATION),
        client=provider.client,
        sleep=no_sleep,
    )

    assert provider.judge_calls == 1
    assert summary.judge_cache_hits == 0
    assert store.aggregate_grader(summary.run_id, "summary_quality").mean_score == 3.0


# --- provider failure vs. the model answering badly -------------------------
#
# The distinction decides whether CI reports a quality regression or an
# infrastructure error, and the two call for nothing in common.


def result_with(**overrides: object) -> ClassificationResult:
    base = {
        "email_id": "gold_0001",
        "output": None,
        "raw_text": "",
        "parse_ok": False,
        "latency_ms": 1.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "model_snapshot": MODEL,
        "content_hash": "a" * 64,
    }
    return ClassificationResult.model_validate(base | overrides)


def test_a_transport_error_is_the_provider_not_the_model() -> None:
    """A 503, a timeout or a reset connection means the call never completed."""
    for error_type, status in (
        ("InternalServerError", 503),
        ("APITimeoutError", None),
        ("APIConnectionError", None),
        ("RateLimitError", 429),
        # Not retryable, and still not a quality signal: a rejected key fails
        # every case at once and says nothing about the prompt.
        ("AuthenticationError", 401),
    ):
        assert is_provider_failure(
            result_with(error_type=error_type, status_code=status, error="boom")
        ), error_type


def test_a_response_that_arrived_and_did_not_conform_is_the_model() -> None:
    """Schema failures are measurements of the feature under test.

    Counting them as infrastructure would hide a prompt that cannot produce
    valid JSON - which is exactly what `parse_valid` exists to track.
    """
    # No choices, a refusal, or a schema mismatch: `error` is set and
    # `error_type` is not, because nothing was raised.
    assert not is_provider_failure(result_with(error="provider returned no choices"))
    assert not is_provider_failure(result_with(error="refusal: I cannot help"))
    assert not is_provider_failure(
        result_with(error="response did not match schema (finish_reason=length)")
    )
    # Pydantic validation is the one raised error that is about the response
    # rather than the call.
    assert not is_provider_failure(
        result_with(error_type="ValidationError", error="2 validation errors")
    )


def test_an_unknown_exception_class_counts_as_the_provider() -> None:
    """The denylist has to fail safe.

    The SDK adds exception types over time. An allowlist that fell behind
    would quietly reclassify an outage as a quality failure, which is the one
    mistake this distinction exists to prevent.
    """
    assert is_provider_failure(result_with(error_type="SomeNewSdkErrorIn2027", error="who knows"))


def test_a_successful_result_is_not_a_failure() -> None:
    assert not is_provider_failure(
        result_with(parse_ok=True, output=ClassificationOutput(category="billing", summary="s"))
    )


async def test_the_run_counts_provider_failures_separately(store: Store) -> None:
    """Exhausted retries against a 503 are counted, not scored.

    The rows are still written - a failed call is a recorded fact - but the
    count is what lets the CLI exit with an infrastructure code instead of
    reporting that quality collapsed.
    """
    provider = StubProvider(feature=[server_error(), server_error(), server_error()])
    summary = await run_eval(
        (golden("gold_0001"),),
        prompt_config(),
        store=store,
        settings=RunnerConfig(judge=None, retry=RetryPolicy(max_attempts=3, jitter=False)),
        client=provider.client,
        sleep=no_sleep,
    )
    assert summary.provider_failures == 1
    assert summary.status == STATUS_COMPLETE


async def test_a_malformed_response_is_not_a_provider_failure(store: Store) -> None:
    """It arrived. It is a data point about the model, and it is scored."""
    provider = StubProvider(feature=[malformed()])
    summary = await run_eval(
        (golden("gold_0001"),),
        prompt_config(),
        store=store,
        settings=RunnerConfig(judge=None),
        client=provider.client,
        sleep=no_sleep,
    )
    assert summary.provider_failures == 0
