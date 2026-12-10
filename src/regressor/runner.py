"""The eval runner: call the feature over every case, grade it, record the rows.

What the runner is responsible for, and why each piece is here rather than in
`classify.py`:

**Concurrency.** Bounded by a semaphore, default 8. The bound exists so that a
120-case run does not open 120 connections at once and convert a rate limit
into a wall of retries; it also makes the latency numbers mean something,
because a run that saturates the provider measures queueing, not the model.

**Retries.** Only on transient transport failures - rate limits, 5xx,
timeouts, dropped connections - with exponential backoff and jitter. A response
that arrived but did not conform to the schema is *never* retried: that is a
data point about the model, and quietly asking again until it complies is
exactly the kind of repair that would hide the regression this system exists to
catch. Retrying lives here and not in `classify.py` for the same reason: the
feature under test must not retry itself.

**Caching.** Keyed on the prompt hash, the model snapshot, the input, the
sample index and the temperature, stored in SQLite. Re-running an unchanged
prompt over an unchanged dataset should cost nothing, which is what makes it
reasonable to run the eval on every push.

**Spend.** `budget_usd` is a ceiling, enforced before each call from an
estimate, and reconciled afterwards against the provider's real token counts.
When it is reached, no further calls are issued, the rows already produced stay
on disk, and the run is recorded as `aborted` - never as `complete`, because a
partial run's scores are a different sample of the dataset and comparing them
to a full baseline would report a regression that is only a change of subject.
"""

import asyncio
import hashlib
import secrets
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field, replace

from openai import AsyncOpenAI

from regressor.classify import classify, get_client, render_email
from regressor.contracts import ClassificationResult, EmailInput, PromptConfig
from regressor.dataset import GoldenExample
from regressor.graders import GraderContext, GraderResult, GraderSpec, specs
from regressor.judge import JudgeConfig
from regressor.pricing import (
    ESTIMATED_COMPLETION_TOKENS,
    PricingError,
    call_cost_usd,
    estimate_call_cost_usd,
    require_price,
)
from regressor.store import (
    KIND_CALIBRATION,
    KIND_EVAL,
    ResultRow,
    RunRecord,
    Store,
    dataset_hash,
    git_sha,
    new_run_id,
    utc_now_iso,
)

DEFAULT_CONCURRENCY = 8

# Bumping this invalidates every cached response. It is part of the key rather
# than a separate column so an old entry can never be served under new rules.
CACHE_SCHEME = "cache/v1"

# HTTP statuses worth trying again. 429 is the rate limit; 5xx is the provider
# failing in a way that is not about this request's content. 4xx is not here on
# purpose: a malformed request or a rejected key will fail identically forever,
# and retrying it only spends the run's wall clock.
_RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})

# Transport failures that never reach a status code.
_RETRYABLE_ERROR_TYPES = frozenset(
    {
        "APIConnectionError",
        "APITimeoutError",
        "APIConnectionTimeoutError",
        "InternalServerError",
        "RateLimitError",
    }
)

# Exception types that mean the *model* answered badly rather than that the
# call failed. Deliberately a denylist rather than an allowlist of provider
# errors: the SDK adds exception classes over time, and an allowlist that fell
# behind would quietly reclassify a provider outage as a quality failure - the
# one mistake this distinction exists to prevent. Anything that raised and is
# not pydantic validation is treated as the provider's.
_MODEL_ERROR_TYPES = frozenset({"ValidationError"})

STATUS_COMPLETE = "complete"
STATUS_ABORTED = "aborted"
STATUS_RUNNING = "running"


class RunnerError(RuntimeError):
    """The run cannot be started or cannot be trusted to mean anything."""


# --- retry ------------------------------------------------------------------


@dataclass(frozen=True)
class RetryPolicy:
    """How hard to try again, and how long to wait between attempts."""

    max_attempts: int = 3
    base_delay_s: float = 0.5
    max_delay_s: float = 8.0
    jitter: bool = True


def is_retryable(result: ClassificationResult) -> bool:
    """Whether this failure is worth another attempt.

    Reads the structured fields rather than matching on the error message: a
    substring check for "rate limit" stops working the day the provider rewords
    its error, and it would stop working silently, as a run that no longer
    retries and simply records more failures.
    """
    if result.parse_ok:
        return False
    if result.status_code is not None:
        return result.status_code in _RETRYABLE_STATUS
    return result.error_type in _RETRYABLE_ERROR_TYPES


def is_provider_failure(result: ClassificationResult) -> bool:
    """Whether the call never completed, as opposed to answering badly.

    The distinction decides whether a build reports a quality regression or an
    infrastructure error, and getting it backwards is expensive in both
    directions. A response that arrived and did not conform to the schema is a
    measurement of the model and belongs in the score. A 503, a timeout, a
    reset connection or a rejected key is a measurement of the provider's
    availability: scoring those as failures makes every case fail at once,
    which reads as a catastrophic regression and is nothing of the kind.

    Not the same question as `is_retryable`. A 401 is not worth retrying and is
    still not a quality signal.
    """
    if result.parse_ok:
        return False
    if result.error_type is None:
        # A response arrived. It had no choices, was refused, or did not match
        # the schema - all facts about the model under test.
        return False
    return result.error_type not in _MODEL_ERROR_TYPES


def backoff_delay(policy: RetryPolicy, attempt: int, random_fraction: float) -> float:
    """Exponential backoff with full jitter, capped.

    Full jitter rather than a fixed schedule because every unit of a run hits
    the same rate limit at the same moment: identical sleeps would send the
    whole batch back in one synchronised wave and trip the limit again.
    """
    ceiling = min(policy.max_delay_s, policy.base_delay_s * 2.0 ** (attempt - 1))
    if not policy.jitter:
        return ceiling
    return ceiling * random_fraction


async def _default_sleep(delay: float) -> None:
    await asyncio.sleep(delay)


def _default_random() -> float:
    # Not for cryptography; `secrets` simply avoids seeding a global RNG that a
    # caller may be relying on for something else.
    return secrets.randbelow(1_000_000) / 1_000_000


# --- cache key --------------------------------------------------------------


def input_hash(subject: str | None, body: str) -> str:
    """Hash the email exactly as the model will see it.

    Hashes the rendered text rather than the case id, so re-authoring a case's
    wording invalidates its cached response - which is the point - while
    renaming or renumbering a case does not throw away a response that is still
    valid for the same input.
    """
    return hashlib.sha256(render_email(subject, body).encode("utf-8")).hexdigest()


def cache_key(
    *,
    prompt_hash: str,
    model_snapshot: str,
    input_hash_hex: str,
    sample_index: int,
    temperature: float,
) -> str:
    """The cache identity of one call.

    Temperature is in the key alongside the four obvious components. It has to
    be: `content_hash` deliberately excludes it, so without it here a cached
    greedy answer would be served to a `temperature=0.7` run and every sample
    would come back identical - silently reporting zero run-to-run variance,
    which is the one number a sampled run exists to measure.
    """
    payload = "\x1f".join(
        [
            CACHE_SCHEME,
            prompt_hash,
            model_snapshot,
            input_hash_hex,
            str(sample_index),
            f"{temperature:.6f}",
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# --- spend ------------------------------------------------------------------


class BudgetGuard:
    """A ceiling on what one run may spend.

    Reservation, then reconciliation: a call's estimate is held against the
    ceiling before it is issued, and replaced by the provider's real cost when
    it returns. Estimating alone would let a run with a bad estimate blow
    through the limit; reconciling alone would let eight concurrent calls each
    see the same low total and all pass the check.

    No lock: every mutation below is synchronous, and nothing between a read
    and its write awaits, so the event loop cannot interleave two guards.
    """

    def __init__(self, limit_usd: float | None) -> None:
        self._limit = limit_usd
        self._spent = 0.0
        self._reserved = 0.0
        self._aborted_reason: str | None = None

    @property
    def limit_usd(self) -> float | None:
        return self._limit

    @property
    def spent_usd(self) -> float:
        return self._spent

    @property
    def aborted_reason(self) -> str | None:
        return self._aborted_reason

    @property
    def aborted(self) -> bool:
        return self._aborted_reason is not None

    def reserve(self, estimate_usd: float) -> bool:
        """Hold `estimate_usd` against the ceiling. False means do not make the call."""
        if self._aborted_reason is not None:
            return False
        if self._limit is None:
            self._reserved += estimate_usd
            return True
        projected = self._spent + self._reserved + estimate_usd
        if projected > self._limit:
            self._aborted_reason = (
                f"budget of ${self._limit:.4f} would be exceeded: ${self._spent:.4f} spent, "
                f"${self._reserved:.4f} in flight, next call estimated at ${estimate_usd:.4f}"
            )
            return False
        self._reserved += estimate_usd
        return True

    def settle(self, estimate_usd: float, actual_usd: float) -> None:
        """Release a reservation and book what was really spent."""
        self._reserved = max(0.0, self._reserved - estimate_usd)
        self._spent += actual_usd


# --- configuration and results ---------------------------------------------


@dataclass(frozen=True)
class RunnerConfig:
    """How to run, as opposed to what to run."""

    concurrency: int = DEFAULT_CONCURRENCY
    samples: int = 1
    use_cache: bool = True
    budget_usd: float | None = None
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    judge: JudgeConfig | None = None
    note: str | None = None
    # Why this run exists. `eval` measures a prompt and may become a baseline;
    # `calibration` is a deliberate repeat that measures the instrument and
    # must not. See `regressor.store.KIND_CALIBRATION`.
    kind: str = KIND_EVAL

    def __post_init__(self) -> None:
        if self.concurrency < 1:
            raise RunnerError(f"concurrency must be at least 1, got {self.concurrency}")
        if self.samples < 1:
            raise RunnerError(f"samples must be at least 1, got {self.samples}")
        if self.budget_usd is not None and self.budget_usd <= 0:
            raise RunnerError(f"budget-usd must be positive, got {self.budget_usd}")


@dataclass(frozen=True)
class RunSummary:
    """What happened, in the terms a caller has to make a decision in.

    Deliberately not scores. Scores are read back from the store, which
    recomputes them from the per-example rows; duplicating them here would be a
    second copy that could disagree with the first.
    """

    run_id: str
    status: str
    examples: int
    samples: int
    units_planned: int
    units_completed: int
    units_skipped: int
    cache_hits: int
    judge_cache_hits: int
    retries: int
    judge_calls: int
    judge_failures: int
    tier2_skipped_for_budget: int
    spent_usd: float
    # Units whose classification call never completed, after retries. Counted
    # apart from everything else because it is the one failure mode that must
    # not reach a verdict: an outage fails every case at once and would
    # otherwise be reported as a total quality collapse.
    provider_failures: int = 0
    aborted_reason: str | None = None

    @property
    def ok(self) -> bool:
        return self.status == STATUS_COMPLETE


@dataclass
class _Counters:
    cache_hits: int = 0
    judge_cache_hits: int = 0
    tier2_skipped_for_budget: int = 0
    retries: int = 0
    judge_calls: int = 0
    judge_failures: int = 0
    provider_failures: int = 0
    completed: int = 0
    skipped: int = 0


# --- the run ----------------------------------------------------------------


async def classify_with_retry(
    email: EmailInput,
    config: PromptConfig,
    *,
    client: AsyncOpenAI,
    policy: RetryPolicy,
    sleep: Callable[[float], Awaitable[None]] = _default_sleep,
    random_fraction: Callable[[], float] = _default_random,
) -> tuple[ClassificationResult, int]:
    """Call the feature, retrying only transient transport failures.

    Returns the final result and how many retries it took. The result is always
    the last attempt's, including its latency: a case that needed two retries
    really did take that long to answer on the attempt that worked, and the
    earlier failures cost no tokens.
    """
    retries = 0
    result = await classify(email, config, client=client)
    while retries < policy.max_attempts - 1 and is_retryable(result):
        await sleep(backoff_delay(policy, retries + 1, random_fraction()))
        retries += 1
        result = await classify(email, config, client=client)
    return result, retries


def _feature_estimate(example: GoldenExample, config: PromptConfig) -> float:
    """Pre-flight cost of one classification call."""
    prompt_text = config.system_prompt + render_email(example.email_subject, example.email_body)
    return estimate_call_cost_usd(config.model_snapshot, prompt_text)


def _judge_estimate(example: GoldenExample, judge: JudgeConfig | None) -> float:
    """Pre-flight cost of one judge call, or zero if this case will not be judged."""
    if judge is None or example.reference_summary is None:
        return 0.0
    judge_text = judge.rubric + render_email(example.email_subject, example.email_body)
    return estimate_call_cost_usd(
        judge.model_snapshot, judge_text, completion_tokens=ESTIMATED_COMPLETION_TOKENS
    )


def _estimate_unit_cost(
    example: GoldenExample,
    config: PromptConfig,
    judge: JudgeConfig | None,
) -> float:
    """Pre-flight cost of one case from cold: the classification call plus any judge call."""
    return _feature_estimate(example, config) + _judge_estimate(example, judge)


def _rows_for(
    *,
    run_id: str,
    example_id: str,
    sample_index: int,
    result: ClassificationResult,
    cached: bool,
    graded: Sequence[GraderResult | None],
) -> list[ResultRow]:
    """Turn one unit's verdicts into rows. A declined grader contributes nothing.

    Every row carries the call's own raw output, tokens and latency. That is
    duplicated across the graders of one unit on purpose: a results row is
    then self-contained, so a later query about one metric never has to join to
    find out what the model actually said.
    """
    created_at = utc_now_iso()
    return [
        ResultRow(
            run_id=run_id,
            example_id=example_id,
            sample_index=sample_index,
            grader_name=verdict.name,
            score=float(verdict.score),
            passed=verdict.passed,
            reason=verdict.reason,
            raw_output=result.raw_text,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            latency_ms=result.latency_ms,
            cached=cached,
            created_at=created_at,
        )
        for verdict in graded
        if verdict is not None
    ]


@dataclass
class _Executor:
    """One run's moving parts, so that `run_eval` stays readable.

    This exists for a structural reason rather than a stylistic one: the unit
    of work needs the prompt, the options, the store, two clients, the budget
    guard, the counters, the semaphore and both grader lists. Threading nine
    things through nested closures is how one of them ends up captured from the
    wrong scope.
    """

    run_id: str
    config: PromptConfig
    options: RunnerConfig
    store: Store
    client: AsyncOpenAI
    judge_client: AsyncOpenAI | None
    guard: BudgetGuard
    counters: _Counters
    semaphore: asyncio.Semaphore
    quality: tuple[GraderSpec, ...]
    measurement: tuple[GraderSpec, ...]
    total_units: int
    sleep: Callable[[float], Awaitable[None]] = _default_sleep
    random_fraction: Callable[[], float] = _default_random
    on_progress: Callable[[int, int], None] | None = None

    def _key(self, example: GoldenExample, sample_index: int) -> str:
        return cache_key(
            prompt_hash=self.config.content_hash,
            model_snapshot=self.config.model_snapshot,
            input_hash_hex=input_hash(example.email_subject, example.email_body),
            sample_index=sample_index,
            temperature=self.config.temperature,
        )

    async def _obtain(
        self, example: GoldenExample, sample_index: int
    ) -> tuple[ClassificationResult, bool] | None:
        """Get this unit's model output. None means the budget stopped it.

        A cache hit short-circuits before the budget is consulted, which is
        deliberate: serving a stored response spends nothing, so a ceiling that
        refused one would make `--budget-usd` a limit on how much of the run
        may be *read* rather than on what it may cost. Only the classification
        call is reserved here - the judge call is reserved separately, because a
        unit can be a cache hit on one and a real call on the other.
        """
        key = self._key(example, sample_index)
        if self.options.use_cache:
            hit = self.store.cache_get(key)
            if hit is not None:
                self.counters.cache_hits += 1
                return hit, True

        estimate = (
            _feature_estimate(example, self.config) if self.options.budget_usd is not None else 0.0
        )
        if not self.guard.reserve(estimate):
            return None

        email = EmailInput(
            id=example.id,
            subject=example.email_subject,
            body=example.email_body,
        )
        result, retries = await classify_with_retry(
            email,
            self.config,
            client=self.client,
            policy=self.options.retry,
            sleep=self.sleep,
            random_fraction=self.random_fraction,
        )
        self.counters.retries += retries
        if is_provider_failure(result):
            self.counters.provider_failures += 1
        actual = (
            call_cost_usd(result.model_snapshot, result.prompt_tokens, result.completion_tokens)
            or 0.0
        )
        self.guard.settle(estimate, actual)
        # Failures are cached too. A recorded failure is a data point about this
        # prompt and this model, and silently re-asking on the next run would
        # make a flaky provider look like a flaky prompt.
        #
        # A calibration repeat writes nothing. Its responses are throwaway
        # samples of one key, so last-write-wins would let a single arbitrary
        # repeat define what every later cached eval sees - measured here as a
        # baseline that moved a percentage point because a noise repeat ended
        # on the unlucky answer. Calibration measures the instrument; it must
        # not modify what the instrument later reads.
        if self.options.kind != KIND_CALIBRATION:
            self.store.cache_put(
                key, result, prompt_hash=self.config.content_hash, sample_index=sample_index
            )
        return result, False

    async def _grade(
        self, example: GoldenExample, result: ClassificationResult
    ) -> tuple[list[GraderResult | None], bool]:
        """Run every enabled grader, quality first, then measurement.

        The two passes are not cosmetic. `cost_usd` has to see what the judge
        call inside `summary_quality` spent, so measurement graders run only
        once the quality ones have reported their usage into the context.

        Returns the verdicts and whether any judge call actually went to the
        provider. That second value is what keeps the spend figures honest: a
        replayed verdict cost nothing, and only the calls that really happened
        are booked against the ceiling.

        A ceiling that stops the judge drops tier 2 for this case and keeps
        tier 1. The classification call has already been made and paid for by
        the time grading starts, and the deterministic graders cost nothing to
        run, so throwing their verdicts away would discard data the run has
        already bought.
        """
        estimate = (
            _judge_estimate(example, self.options.judge)
            if self.options.budget_usd is not None
            else 0.0
        )
        judge_allowed = True
        if estimate and not self.guard.reserve(estimate):
            judge_allowed = False
            estimate = 0.0
            self.counters.tier2_skipped_for_budget += 1

        context = GraderContext(
            example=example,
            result=result,
            judge=self.options.judge if judge_allowed else None,
            judge_client=self.judge_client if judge_allowed else None,
            # Same reasoning as the response cache: a calibration repeat neither
            # reads nor writes it. Reading would make the judge look perfectly
            # deterministic, which is the quantity being measured.
            judge_cache=(
                self.store
                if self.options.use_cache and self.options.kind != KIND_CALIBRATION
                else None
            ),
        )

        verdicts: list[GraderResult | None] = []
        for entry in self.quality:
            verdicts.append(await entry.fn(context))

        live_judge_cost = 0.0
        judged_live = False
        for call in context.judge_calls:
            self.counters.judge_calls += 1
            if call.from_cache:
                self.counters.judge_cache_hits += 1
                continue
            judged_live = True
            if not call.ok:
                self.counters.judge_failures += 1
            live_judge_cost += (
                call_cost_usd(call.model_snapshot, call.prompt_tokens, call.completion_tokens)
                or 0.0
            )
        self.guard.settle(estimate, live_judge_cost)

        for entry in self.measurement:
            verdicts.append(await entry.fn(context))
        return verdicts, judged_live

    async def run_unit(self, example: GoldenExample, sample_index: int) -> None:
        """Evaluate and record one (case, sample) pair.

        One permit covers the whole unit rather than each provider call. A
        judged case makes two sequential calls, and bounding the unit is what
        keeps `--concurrency 8` a promise about load on the provider instead of
        a number that silently doubles when tier 2 is on.
        """
        async with self.semaphore:
            if self.guard.aborted:
                self.counters.skipped += 1
                return

            obtained = await self._obtain(example, sample_index)
            if obtained is None:
                self.counters.skipped += 1
                return
            result, feature_cached = obtained

            verdicts, judged_live = await self._grade(example, result)

            # `cached` records that this unit reached the provider for nothing
            # at all - neither the classification nor the judge. A unit that
            # replayed one and paid for the other is not a cache hit, and
            # calling it one is how a run under-reports what it spent.
            self.store.record_results(
                _rows_for(
                    run_id=self.run_id,
                    example_id=example.id,
                    sample_index=sample_index,
                    result=result,
                    cached=feature_cached and not judged_live,
                    graded=verdicts,
                )
            )
            self.counters.completed += 1
            if self.on_progress is not None:
                self.on_progress(self.counters.completed + self.counters.skipped, self.total_units)


async def run_eval(
    examples: Sequence[GoldenExample],
    config: PromptConfig,
    *,
    store: Store,
    settings: RunnerConfig | None = None,
    client: AsyncOpenAI | None = None,
    judge_client: AsyncOpenAI | None = None,
    sleep: Callable[[float], Awaitable[None]] = _default_sleep,
    random_fraction: Callable[[], float] = _default_random,
    on_progress: Callable[[int, int], None] | None = None,
) -> RunSummary:
    """Run `config` over `examples`, grade every output, and record every row.

    The dataset is passed in rather than loaded here: which cases to evaluate -
    dev only, the locked holdout, one slice - is the caller's decision, and
    keeping that decision out of the runner is what stops a default from
    quietly reading the holdout.

    `sleep` and `random_fraction` are injected so the retry path is testable
    without a test suite that actually waits out a backoff schedule.
    """
    options = settings if settings is not None else RunnerConfig()
    if not examples:
        raise RunnerError(
            "nothing to evaluate: a run over zero cases would record a passing run "
            "that measured nothing"
        )

    active = client if client is not None else get_client()
    judging = options.judge is not None

    # Fail before spending anything: a ceiling that cannot be measured is not a
    # ceiling. Both models are checked, because the judge is often the
    # expensive half of a judged run.
    if options.budget_usd is not None:
        require_price(config.model_snapshot)
        if options.judge is not None:
            require_price(options.judge.model_snapshot)

    enabled = specs(include_tier2=judging)
    run_id = new_run_id()
    store.start_run(
        RunRecord(
            run_id=run_id,
            started_at=utc_now_iso(),
            finished_at=None,
            status=STATUS_RUNNING,
            prompt_id=config.prompt_id,
            prompt_hash=config.content_hash,
            model_snapshot=config.model_snapshot,
            judge_snapshot=options.judge.model_snapshot if options.judge else None,
            rubric_hash=options.judge.rubric_hash if options.judge else None,
            dataset_hash=dataset_hash(examples),
            git_sha=git_sha(),
            samples=options.samples,
            kind=options.kind,
            note=options.note,
        )
    )

    units = [
        (example, sample_index) for example in examples for sample_index in range(options.samples)
    ]
    guard = BudgetGuard(options.budget_usd)
    counters = _Counters()
    executor = _Executor(
        run_id=run_id,
        config=config,
        options=options,
        store=store,
        client=active,
        judge_client=(judge_client if judge_client is not None else active) if judging else None,
        guard=guard,
        counters=counters,
        semaphore=asyncio.Semaphore(options.concurrency),
        quality=tuple(entry for entry in enabled if entry.kind == "quality"),
        measurement=tuple(entry for entry in enabled if entry.kind == "measurement"),
        total_units=len(units),
        sleep=sleep,
        random_fraction=random_fraction,
        on_progress=on_progress,
    )

    await asyncio.gather(*(executor.run_unit(example, index) for example, index in units))

    status = STATUS_ABORTED if guard.aborted else STATUS_COMPLETE
    note = " | ".join(part for part in (options.note, guard.aborted_reason) if part) or None
    store.finish_run(run_id, status, note)

    return RunSummary(
        run_id=run_id,
        status=status,
        examples=len(examples),
        samples=options.samples,
        units_planned=len(units),
        units_completed=counters.completed,
        units_skipped=counters.skipped,
        cache_hits=counters.cache_hits,
        judge_cache_hits=counters.judge_cache_hits,
        retries=counters.retries,
        judge_calls=counters.judge_calls,
        judge_failures=counters.judge_failures,
        tier2_skipped_for_budget=counters.tier2_skipped_for_budget,
        spent_usd=guard.spent_usd,
        provider_failures=counters.provider_failures,
        aborted_reason=guard.aborted_reason,
    )


def estimate_run_cost_usd(
    examples: Sequence[GoldenExample],
    config: PromptConfig,
    *,
    judge: JudgeConfig | None = None,
    samples: int = 1,
) -> float | None:
    """Rough pre-flight cost of a whole run, or None if a model has no price.

    Printed before a run starts so the number a `--budget-usd` ceiling is being
    set against is visible. None rather than an exception: not knowing what a
    run will cost is a reason to show nothing, while silently showing $0.00
    would be a lie that a reader would act on.
    """
    try:
        per_case = sum(_estimate_unit_cost(example, config, judge) for example in examples)
    except PricingError:
        return None
    return per_case * samples


def with_samples(options: RunnerConfig, samples: int) -> RunnerConfig:
    """Convenience for the variance baseline CLAUDE.md asks for before tier-2 thresholds.

    Running the same unchanged prompt N times is how judge noise and provider
    nondeterminism get measured; the sample index is part of the cache key, so
    each repeat is a real call rather than N copies of one cached answer.
    """
    return replace(options, samples=samples)


__all__ = [
    "CACHE_SCHEME",
    "DEFAULT_CONCURRENCY",
    "STATUS_ABORTED",
    "STATUS_COMPLETE",
    "STATUS_RUNNING",
    "BudgetGuard",
    "PricingError",
    "RetryPolicy",
    "RunSummary",
    "RunnerConfig",
    "RunnerError",
    "backoff_delay",
    "cache_key",
    "classify_with_retry",
    "estimate_run_cost_usd",
    "input_hash",
    "is_retryable",
    "run_eval",
    "with_samples",
]
