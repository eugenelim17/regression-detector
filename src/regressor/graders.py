"""The graders, and the registry that holds them.

A grader takes one classification result and returns one `GraderResult`. They
are registered by decorator so that adding a check is a local change - a new
function and nothing else - and so the set of checks that ran is enumerable
from the registry rather than hand-listed in the runner, where a forgotten line
would silently drop a metric from every subsequent report.

Each registration carries metadata the runner and the report need, and that
metadata is what keeps CLAUDE.md's two-tier rule enforceable in code:

- `tier` - 1 is deterministic, 2 is judged. Nothing here ever averages across
  the two. A blended score is how a tier-1 accuracy drop hides behind a tier-2
  gain, so the tiers stay separate all the way to the display.
- `gated` - whether a build may fail on this number. `latency_ms` and
  `cost_usd` are recorded, not gated: they are facts about the run, and a
  slower run is not a worse classifier.
- `unit` - what the score column means for this grader. Without it, a mean over
  `results.score` would happily average a 1-5 judge score, a 0/1 match, and
  3400 milliseconds.
- `kind` - `quality` graders see the model's output; `measurement` graders run
  afterwards and may also account for what the quality graders spent. That
  ordering is explicit rather than incidental, because `cost_usd` has to
  include the judge call that `summary_quality` made.

Returning `None` from a grader means "not applicable to this case", which is
different from scoring zero. A case with no reference summary is not a tier-2
failure; counting it as one would drag the judged score down in proportion to
how many cases lack a reference.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal, Protocol, TypeVar

from openai import AsyncOpenAI

from regressor.contracts import ClassificationResult
from regressor.dataset import GoldenExample
from regressor.judge import (
    MIN_SCORE,
    JudgeConfig,
    JudgeOutcome,
    judge_cache_key,
    judge_summary,
)
from regressor.pricing import PRICES_AS_OF, call_cost_usd

Tier = Literal[1, 2]
Unit = Literal["ratio", "points_1_5", "ms", "usd"]
Kind = Literal["quality", "measurement"]


@dataclass(frozen=True)
class GraderResult:
    """One grader's verdict on one model output.

    `score` is in the grader's own unit - see the registry entry - and `passed`
    is the boolean a gate would read. `reason` is optional on the deterministic
    graders, where the score is self-explanatory, and mandatory in practice on
    the judged one, where a number without a justification cannot be reviewed.
    """

    name: str
    score: float
    passed: bool
    reason: str | None = None


class JudgeCache(Protocol):
    """Where a judged grader looks before paying for a verdict again.

    A protocol rather than the store itself: a grader has no business knowing
    about SQLite, and the runner is the only place that should decide whether
    caching is on at all.
    """

    def judge_cache_get(self, cache_key: str) -> JudgeOutcome | None: ...

    def judge_cache_put(
        self, cache_key: str, outcome: JudgeOutcome, *, example_id: str
    ) -> None: ...


@dataclass
class GraderContext:
    """Everything a grader is allowed to see, plus where it reports what it spent.

    `judge_calls` is mutable on purpose. A judged grader makes a provider call
    of its own, and that call's tokens are real money that the budget guard and
    the `cost_usd` grader both have to know about. Appending the outcome here
    keeps `GraderResult` to the four fields that describe a verdict, instead of
    growing usage-accounting fields that only one grader would ever set.
    """

    example: GoldenExample
    result: ClassificationResult
    judge: JudgeConfig | None = None
    judge_client: AsyncOpenAI | None = None
    judge_cache: JudgeCache | None = None
    judge_calls: list[JudgeOutcome] = field(default_factory=list)


Grader = Callable[[GraderContext], Awaitable[GraderResult | None]]

# The decorator returns the function unchanged, and this is what says so: a
# grader that cannot decline keeps its narrower `-> GraderResult` type at the
# call site instead of being widened to the registry's optional signature.
GraderFn = TypeVar("GraderFn", bound=Grader)


@dataclass(frozen=True)
class GraderSpec:
    """A registered grader and the metadata a report must not guess at."""

    name: str
    tier: Tier
    unit: Unit
    gated: bool
    kind: Kind
    description: str
    fn: Grader


REGISTRY: dict[str, GraderSpec] = {}


class GraderError(ValueError):
    """A grader is registered twice, or asked for by a name that does not exist."""


def grader(
    name: str,
    *,
    tier: Tier,
    unit: Unit,
    gated: bool,
    description: str,
    kind: Kind = "quality",
) -> Callable[[GraderFn], GraderFn]:
    """Register a grader under `name`.

    Re-registering a name is an error rather than an overwrite: two graders
    sharing a name would collide on the results table's primary key, and the
    one that happened to run last would define the metric.
    """

    def decorate(fn: GraderFn) -> GraderFn:
        if name in REGISTRY:
            raise GraderError(f"grader {name!r} is already registered")
        REGISTRY[name] = GraderSpec(
            name=name,
            tier=tier,
            unit=unit,
            gated=gated,
            kind=kind,
            description=description,
            fn=fn,
        )
        return fn

    return decorate


def spec(name: str) -> GraderSpec:
    try:
        return REGISTRY[name]
    except KeyError as exc:
        raise GraderError(
            f"no grader named {name!r}; registered: {', '.join(sorted(REGISTRY))}"
        ) from exc


def specs(*, include_tier2: bool = True) -> tuple[GraderSpec, ...]:
    """Every registered grader, quality first then measurement.

    The order is the contract described in the module docstring: a measurement
    grader may depend on what a quality grader spent, never the reverse.
    """
    chosen = [entry for entry in REGISTRY.values() if include_tier2 or entry.tier == 1]
    quality = [entry for entry in chosen if entry.kind == "quality"]
    measurement = [entry for entry in chosen if entry.kind == "measurement"]
    return (*quality, *measurement)


# --- tier 1: deterministic --------------------------------------------------


@grader(
    "category_match",
    tier=1,
    unit="ratio",
    gated=True,
    description="Predicted category is one of the human-authored acceptable categories.",
)
async def category_match(context: GraderContext) -> GraderResult:
    """Exact match against the accepted label set. No model involved.

    Scored against `acceptable_categories` rather than `expected_category`,
    because on a genuinely ambiguous email a second routing is a defensible
    answer and marking it wrong would make the metric measure agreement with
    one annotator's coin flip. `expected_category` stays the reporting label.
    """
    output = context.result.output
    if output is None:
        return GraderResult(
            name="category_match",
            score=0.0,
            passed=False,
            reason=f"no parsable output to score ({context.result.error or 'unknown failure'})",
        )

    accepted = context.example.acceptable_categories
    if output.category not in accepted:
        return GraderResult(
            name="category_match",
            score=0.0,
            passed=False,
            reason=(
                f"predicted {output.category!r}, accepted {list(accepted)!r} "
                f"(expected {context.example.expected_category!r})"
            ),
        )

    alternative = output.category != context.example.expected_category
    return GraderResult(
        name="category_match",
        score=1.0,
        passed=True,
        reason=(
            f"accepted alternative {output.category!r} "
            f"(expected {context.example.expected_category!r})"
            if alternative
            else None
        ),
    )


@grader(
    "parse_valid",
    tier=1,
    unit="ratio",
    gated=True,
    description="The response conformed to the output schema.",
)
async def parse_valid(context: GraderContext) -> GraderResult:
    """Schema conformance, tracked as its own metric rather than folded into accuracy.

    Kept separate because the two failures have different causes and different
    fixes: a wrong category is a prompt or model quality problem, while a
    response that does not parse is usually a schema, truncation, or refusal
    problem. Folding them together would report a quality regression for an
    outage. This grader also runs on every call whatever the outcome, which is
    what makes its row count the run's call count.
    """
    if context.result.parse_ok:
        return GraderResult(name="parse_valid", score=1.0, passed=True)
    detail = context.result.error or "response did not conform to the schema"
    if context.result.status_code is not None:
        detail = f"{detail} (HTTP {context.result.status_code})"
    return GraderResult(name="parse_valid", score=0.0, passed=False, reason=detail)


# --- tier 2: judged ---------------------------------------------------------


@grader(
    "summary_quality",
    tier=2,
    unit="points_1_5",
    gated=True,
    description="LLM-judged summary quality, 1-5, against the human reference.",
)
async def summary_quality(context: GraderContext) -> GraderResult | None:
    """Judge the summary, or decline to score it.

    There are three ways not to get a verdict, and they are deliberately not
    treated alike:

    - **No reference summary, or no judge configured.** Returns None. The case
      is scored on category alone; a missing reference is a property of the
      dataset, not a fault of the model.
    - **The model produced no summary** - the call failed or did not parse.
      Scored at the floor, with a reason saying why. Skipping these instead
      would hand a prompt that fails to parse half its inputs a *higher* judged
      mean than one that answers everything, because only its survivors would
      be scored.
    - **The judge call itself failed.** Returns None. A provider hiccup on the
      grading side is not evidence about the feature, so it must not be scored
      against it; the runner reports the resulting loss of tier-2 coverage
      instead of hiding it.
    """
    example = context.example
    if example.reference_summary is None:
        return None
    if context.judge is None or context.judge_client is None:
        return None

    output = context.result.output
    if output is None or not output.summary.strip():
        return GraderResult(
            name="summary_quality",
            score=float(MIN_SCORE),
            passed=False,
            reason=(
                "no summary was produced, so there was nothing to judge "
                f"({context.result.error or 'empty summary'}); scored at the floor so a "
                f"parse failure cannot raise the judged mean"
            ),
        )

    # Tier 2 is the expensive half of a run, so a verdict is replayed whenever
    # the judge, the rubric, the email, the reference and the candidate are all
    # unchanged - which is exactly when the judge would return the same answer.
    key = judge_cache_key(
        model_snapshot=context.judge.model_snapshot,
        rubric_hash=context.judge.rubric_hash,
        email_subject=example.email_subject,
        email_body=example.email_body,
        reference_summary=example.reference_summary,
        candidate_summary=output.summary,
    )
    outcome = context.judge_cache.judge_cache_get(key) if context.judge_cache else None
    if outcome is None:
        outcome = await judge_summary(
            email_subject=example.email_subject,
            email_body=example.email_body,
            reference_summary=example.reference_summary,
            candidate_summary=output.summary,
            config=context.judge,
            client=context.judge_client,
        )
        if outcome.ok and context.judge_cache is not None:
            context.judge_cache.judge_cache_put(key, outcome, example_id=example.id)
    context.judge_calls.append(outcome)

    if outcome.verdict is None:
        return None

    verdict = outcome.verdict
    return GraderResult(
        name="summary_quality",
        score=float(verdict.score),
        # No pass threshold is hard-coded. What counts as a tier-2 regression is
        # a delta against a baseline, justified against measured judge noise -
        # per CLAUDE.md, not picked by feel here. `passed` records only that a
        # verdict was obtained; the gate lives in the comparison, not in the
        # grader.
        passed=True,
        reason=verdict.reason.strip(),
    )


# --- measurements: recorded, never gated ------------------------------------


@grader(
    "latency_ms",
    tier=1,
    unit="ms",
    gated=False,
    kind="measurement",
    description="Wall-clock latency of the classification call, in milliseconds.",
)
async def latency_ms(context: GraderContext) -> GraderResult:
    """Record the call's latency.

    `passed` is always True: this is an observation, not a judgement. A latency
    budget is a real thing to want, but it belongs in the comparison step with
    a stated threshold, not in a grader that would then report a slow network
    as a quality regression. A cached row records the latency of the original
    call, which is the honest number for "what does this prompt cost in time".
    """
    return GraderResult(name="latency_ms", score=context.result.latency_ms, passed=True)


@grader(
    "cost_usd",
    tier=1,
    unit="usd",
    gated=False,
    kind="measurement",
    description="Provider spend for this case: the classification call plus any judge call.",
)
async def cost_usd(context: GraderContext) -> GraderResult:
    """Record what this case cost, from the provider's own token counts.

    Includes the judge call made by `summary_quality`, which is why this is a
    measurement grader and runs after the quality ones: tier 2 is the expensive
    tier, and a cost figure that omitted it would understate a judged run by
    most of its actual spend.

    This is the *cold* cost of the case - what it costs to produce from
    scratch - so a replayed judge verdict still contributes its price. What a
    particular invocation actually spent is tracked by the budget guard, which
    books only the calls that really happened.

    An unpriced snapshot records 0.0 with a reason rather than guessing a rate.
    The ceiling enforced by `--budget-usd` refuses to run in that state; a
    recorded cost is allowed to have a hole in it, a spend guarantee is not.
    """
    result = context.result
    unpriced: list[str] = []

    total = call_cost_usd(result.model_snapshot, result.prompt_tokens, result.completion_tokens)
    if total is None:
        unpriced.append(result.model_snapshot)
        total = 0.0

    for call in context.judge_calls:
        judged = call_cost_usd(call.model_snapshot, call.prompt_tokens, call.completion_tokens)
        if judged is None:
            unpriced.append(call.model_snapshot)
            continue
        total += judged

    reason = (
        f"no price on file for {', '.join(sorted(set(unpriced)))} "
        f"(priced as of {PRICES_AS_OF}); recorded cost is incomplete"
        if unpriced
        else None
    )
    return GraderResult(name="cost_usd", score=total, passed=True, reason=reason)
