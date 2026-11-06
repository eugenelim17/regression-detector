"""Tests for the graders and the registry.

The interesting assertions here are about what a grader does *not* do: never
average a judged score with a deterministic one, never score a case that has
no reference summary, never blame the model for a judge outage, and never gate
a build on latency or cost.
"""

import pytest

from regressor.contracts import ClassificationOutput, ClassificationResult
from regressor.graders import (
    REGISTRY,
    GraderContext,
    GraderError,
    category_match,
    cost_usd,
    grader,
    latency_ms,
    parse_valid,
    spec,
    specs,
    summary_quality,
)
from regressor.judge import JudgeConfig
from tests.factories import JUDGE_MODEL, MODEL, UNPRICED_MODEL, golden
from tests.stubs import StubProvider, refusal, verdict

REFERENCE = "Customer reports the export button returning a 500."


def result(
    *,
    category: str = "technical",
    summary: str = "Export button returns a 500 on every click.",
    parse_ok: bool = True,
    error: str | None = None,
    status_code: int | None = None,
    latency: float = 840.0,
    prompt_tokens: int = 300,
    completion_tokens: int = 20,
    model_snapshot: str = MODEL,
) -> ClassificationResult:
    output = (
        ClassificationOutput.model_validate({"category": category, "summary": summary})
        if parse_ok
        else None
    )
    return ClassificationResult(
        email_id="gold_0001",
        output=output,
        raw_text=output.model_dump_json() if output else "",
        parse_ok=parse_ok,
        latency_ms=latency,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        model_snapshot=model_snapshot,
        content_hash="c" * 64,
        error=error,
        status_code=status_code,
    )


def context(
    example_kwargs: dict[str, object] | None = None,
    *,
    judge: JudgeConfig | None = None,
    provider: StubProvider | None = None,
    **result_kwargs: object,
) -> GraderContext:
    return GraderContext(
        example=golden(**(example_kwargs or {})),  # type: ignore[arg-type]
        result=result(**result_kwargs),  # type: ignore[arg-type]
        judge=judge,
        judge_client=provider.client if provider is not None else None,
    )


# --- category_match ---------------------------------------------------------


async def test_category_match_passes_on_the_expected_label() -> None:
    verdict_ = await category_match(context({"expected": "technical"}))

    assert verdict_.passed is True
    assert verdict_.score == 1.0
    assert verdict_.reason is None


async def test_category_match_accepts_a_registered_alternative_and_says_so() -> None:
    """A widened case must not be marked wrong, but the report should see it."""
    verdict_ = await category_match(
        context(
            {"expected": "account", "acceptable": ("account", "technical")},
            category="technical",
        )
    )

    assert verdict_.passed is True
    assert verdict_.reason is not None
    assert "accepted alternative" in verdict_.reason
    assert "account" in verdict_.reason


async def test_category_match_fails_and_names_what_was_accepted() -> None:
    verdict_ = await category_match(context({"expected": "technical"}, category="billing"))

    assert verdict_.passed is False
    assert verdict_.score == 0.0
    assert verdict_.reason is not None
    assert "'billing'" in verdict_.reason
    assert "technical" in verdict_.reason


async def test_category_match_scores_an_unparsable_response_as_wrong() -> None:
    verdict_ = await category_match(context(parse_ok=False, error="timeout"))

    assert verdict_.passed is False
    assert verdict_.score == 0.0
    assert verdict_.reason is not None
    assert "timeout" in verdict_.reason


# --- parse_valid ------------------------------------------------------------


async def test_parse_valid_passes_on_a_conforming_response() -> None:
    verdict_ = await parse_valid(context())
    assert verdict_.passed is True
    assert verdict_.score == 1.0


async def test_parse_valid_records_the_status_code_when_there_was_one() -> None:
    """Schema conformance is its own metric: an outage is not a quality drop."""
    verdict_ = await parse_valid(
        context(parse_ok=False, error="InternalServerError: upstream", status_code=503)
    )

    assert verdict_.passed is False
    assert verdict_.reason is not None
    assert "503" in verdict_.reason


# --- summary_quality --------------------------------------------------------


async def test_summary_quality_declines_a_case_with_no_reference() -> None:
    """Not a zero. A missing reference is a dataset property, not a model fault."""
    provider = StubProvider(judge=[verdict()])

    assert (
        await summary_quality(
            context({"reference_summary": None}, judge=JudgeConfig(), provider=provider)
        )
        is None
    )
    assert provider.judge_calls == 0


async def test_summary_quality_declines_when_no_judge_is_configured() -> None:
    assert await summary_quality(context({"reference_summary": REFERENCE})) is None


async def test_summary_quality_passes_the_judges_score_and_reason_through() -> None:
    provider = StubProvider(judge=[verdict(score=5, reason="  Keeps the error code.  ")])

    verdict_ = await summary_quality(
        context({"reference_summary": REFERENCE}, judge=JudgeConfig(), provider=provider)
    )

    assert verdict_ is not None
    assert verdict_.score == 5.0
    assert verdict_.reason == "Keeps the error code."
    assert provider.judge_calls == 1


async def test_summary_quality_scores_a_missing_summary_at_the_floor() -> None:
    """Skipping these would hand a prompt that fails to parse a higher mean.

    Only its survivors would be judged, so the judged score would rise as the
    feature got worse.
    """
    provider = StubProvider(judge=[verdict()])

    verdict_ = await summary_quality(
        context(
            {"reference_summary": REFERENCE},
            judge=JudgeConfig(),
            provider=provider,
            parse_ok=False,
            error="length",
        )
    )

    assert verdict_ is not None
    assert verdict_.score == 1.0
    assert verdict_.passed is False
    assert verdict_.reason is not None
    assert "nothing to judge" in verdict_.reason
    assert provider.judge_calls == 0


async def test_summary_quality_declines_when_the_judge_itself_fails() -> None:
    """A judge outage is not evidence about the feature, so it is not scored."""
    provider = StubProvider(judge=[refusal()])

    verdict_ = await summary_quality(
        context({"reference_summary": REFERENCE}, judge=JudgeConfig(), provider=provider)
    )

    assert verdict_ is None


async def test_summary_quality_never_gates_on_a_hard_coded_threshold() -> None:
    """A low score is still a recorded verdict; the gate lives in the comparison."""
    provider = StubProvider(judge=[verdict(score=2, reason="Omits the ask.")])

    verdict_ = await summary_quality(
        context({"reference_summary": REFERENCE}, judge=JudgeConfig(), provider=provider)
    )

    assert verdict_ is not None
    assert verdict_.score == 2.0
    assert verdict_.passed is True


# --- measurements -----------------------------------------------------------


async def test_latency_is_recorded_and_always_passes() -> None:
    verdict_ = await latency_ms(context(latency=1234.5))
    assert verdict_.score == 1234.5
    assert verdict_.passed is True
    assert spec("latency_ms").gated is False


async def test_cost_includes_the_judge_call_it_followed() -> None:
    provider = StubProvider(judge=[verdict(prompt_tokens=1000, completion_tokens=100)])
    graded = context({"reference_summary": REFERENCE}, judge=JudgeConfig(), provider=provider)

    await summary_quality(graded)
    verdict_ = await cost_usd(graded)

    # 300 in + 20 out on gpt-4o-mini, then 1000 in + 100 out on the judge.
    feature = (300 * 0.15 + 20 * 0.60) / 1_000_000
    judged = (1000 * 2.50 + 100 * 10.00) / 1_000_000
    assert verdict_.score == pytest.approx(feature + judged)
    assert verdict_.passed is True
    assert verdict_.reason is None


async def test_cost_reports_an_unpriced_model_instead_of_guessing() -> None:
    verdict_ = await cost_usd(context(model_snapshot=UNPRICED_MODEL))

    assert verdict_.score == 0.0
    assert verdict_.reason is not None
    assert UNPRICED_MODEL in verdict_.reason
    assert "incomplete" in verdict_.reason


async def test_cost_of_a_judged_case_uses_the_judge_snapshots_own_price() -> None:
    provider = StubProvider(judge=[verdict(prompt_tokens=500, completion_tokens=50)])
    graded = context({"reference_summary": REFERENCE}, judge=JudgeConfig(), provider=provider)

    await summary_quality(graded)
    verdict_ = await cost_usd(graded)

    assert graded.judge_calls[0].model_snapshot == JUDGE_MODEL
    assert verdict_.score > (300 * 0.15 + 20 * 0.60) / 1_000_000


# --- the registry -----------------------------------------------------------


def test_every_grader_the_engine_needs_is_registered() -> None:
    assert set(REGISTRY) == {
        "category_match",
        "parse_valid",
        "summary_quality",
        "latency_ms",
        "cost_usd",
    }


def test_tiers_and_gating_are_declared_not_inferred() -> None:
    assert spec("category_match").tier == 1
    assert spec("parse_valid").tier == 1
    assert spec("summary_quality").tier == 2
    assert spec("summary_quality").unit == "points_1_5"
    assert spec("latency_ms").gated is False
    assert spec("cost_usd").gated is False
    assert spec("category_match").gated is True


def test_measurement_graders_run_after_quality_graders() -> None:
    """`cost_usd` has to see what the judge call spent, so order is a contract."""
    ordered = [entry.name for entry in specs()]
    assert ordered.index("summary_quality") < ordered.index("cost_usd")


def test_tier_two_can_be_excluded_wholesale() -> None:
    names = {entry.name for entry in specs(include_tier2=False)}
    assert "summary_quality" not in names
    assert "category_match" in names


def test_registering_a_duplicate_name_is_an_error() -> None:
    """Two graders under one name would collide on the results primary key."""
    with pytest.raises(GraderError, match="already registered"):
        grader(
            "category_match",
            tier=1,
            unit="ratio",
            gated=True,
            description="a second grader under an existing name",
        )(category_match)


def test_asking_for_an_unknown_grader_lists_the_known_ones() -> None:
    with pytest.raises(GraderError, match="category_match"):
        spec("does_not_exist")
