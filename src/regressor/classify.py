"""The feature under test: classify one support email.

Everything here is deliberately thin. This module is the thing being measured,
so it must not quietly repair, retry, or reinterpret what the model returned -
any of which would hide the very regressions the harness is built to catch. Its
job is to send the prompt, capture what came back, and record the metadata
needed to attribute a later score change to a cause.
"""

import json
import os
import time
from functools import lru_cache

from openai import AsyncOpenAI, OpenAIError
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)
from pydantic import ValidationError

from regressor.contracts import (
    ClassificationOutput,
    ClassificationResult,
    EmailInput,
    FewShotExample,
    PromptConfig,
)

ENV_API_KEY = "OPENAI_API_KEY"


class MissingCredentialsError(RuntimeError):
    """No provider key is configured, so nothing can be measured."""


@lru_cache(maxsize=1)
def get_client() -> AsyncOpenAI:
    """The default provider client, built once from the environment.

    Callers inject their own client for tests and for evaluating an alternative
    provider; nothing in this module reaches for global state otherwise.

    A blank key is treated as a missing one. `cp .env.example .env` produces
    exactly that - `OPENAI_API_KEY=` - and the SDK accepts an empty string,
    so without this check the first sign of a forgotten key would be every
    case failing with a 401, which reads as an outage rather than a setup step.
    """
    if not os.environ.get(ENV_API_KEY, "").strip():
        raise MissingCredentialsError(
            f"{ENV_API_KEY} is not set, so no model can be called. Put your key in the "
            f"gitignored .env (copy .env.example) or export it in this shell. "
            f"--dry-run, the tests, and every command that only reads recorded runs "
            f"work without one."
        )
    return AsyncOpenAI()


def render_email(subject: str | None, body: str) -> str:
    """Flatten an email into the exact text the model sees.

    Shared by the few-shot examples and the case under test so that an example
    is formatted identically to a real input - a formatting mismatch between
    the two is a silent prompt bug that shows up only as a score drop.
    """
    header = f"Subject: {subject}" if subject else "Subject: (none)"
    return f"{header}\n\n{body.strip()}"


def _example_answer(example: FewShotExample) -> str:
    return json.dumps(
        {"category": example.category, "summary": example.summary},
        ensure_ascii=False,
        separators=(",", ": "),
    )


def build_messages(email: EmailInput, config: PromptConfig) -> list[ChatCompletionMessageParam]:
    """Assemble system prompt, few-shot turns, and the email under test."""
    messages: list[ChatCompletionMessageParam] = [
        ChatCompletionSystemMessageParam(role="system", content=config.system_prompt)
    ]
    for example in config.few_shot_examples:
        messages.append(
            ChatCompletionUserMessageParam(
                role="user", content=render_email(example.subject, example.body)
            )
        )
        messages.append(
            ChatCompletionAssistantMessageParam(role="assistant", content=_example_answer(example))
        )
    messages.append(
        ChatCompletionUserMessageParam(role="user", content=render_email(email.subject, email.body))
    )
    return messages


async def classify(
    email: EmailInput,
    config: PromptConfig,
    *,
    client: AsyncOpenAI | None = None,
) -> ClassificationResult:
    """Classify one email, returning a result row whether or not the call worked.

    Failures - transport errors, refusals, truncation, a response that does not
    conform to the schema - are returned as `parse_ok=False` rows carrying
    whatever text did arrive. They are never raised: a run over the golden set
    must survive one bad response, and the failure rate is itself a number the
    report needs to show.

    There is exactly one construction site for the result below, so a new
    failure mode cannot be added without deciding what every recorded field
    says about it.
    """
    active = client if client is not None else get_client()

    output: ClassificationOutput | None = None
    raw_text = ""
    prompt_tokens = 0
    completion_tokens = 0
    error: str | None = None
    error_type: str | None = None
    status_code: int | None = None

    started = time.perf_counter()
    try:
        completion = await active.chat.completions.parse(
            model=config.model_snapshot,
            messages=build_messages(email, config),
            response_format=ClassificationOutput,
            temperature=config.temperature,
        )
    except (OpenAIError, ValidationError) as exc:
        # Includes truncation and content-filter stops, which the SDK raises
        # rather than returning; they are data points, not build breakers.
        latency_ms = _elapsed_ms(started)
        error = f"{type(exc).__name__}: {exc}"
        # Recorded, not acted on. Deciding what to do about a 429 belongs to
        # the runner; this module's contract is to report what happened.
        error_type = type(exc).__name__
        raw_status = getattr(exc, "status_code", None)
        status_code = raw_status if isinstance(raw_status, int) else None
    else:
        latency_ms = _elapsed_ms(started)
        if completion.usage is not None:
            prompt_tokens = completion.usage.prompt_tokens
            completion_tokens = completion.usage.completion_tokens

        if not completion.choices:
            error = "provider returned no choices"
        else:
            choice = completion.choices[0]
            raw_text = choice.message.content or ""
            output = choice.message.parsed
            if choice.message.refusal:
                error = f"refusal: {choice.message.refusal}"
            elif output is None:
                error = f"response did not match schema (finish_reason={choice.finish_reason})"

    return ClassificationResult(
        email_id=email.id,
        output=output,
        raw_text=raw_text,
        parse_ok=output is not None,
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        model_snapshot=config.model_snapshot,
        content_hash=config.content_hash,
        error=error,
        error_type=error_type,
        status_code=status_code,
    )


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0
