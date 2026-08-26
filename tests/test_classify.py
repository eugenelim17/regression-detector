"""Tests for the classifier call path.

Every test drives a stub client. The suite must never make a live provider
call: it would cost money, it would be flaky, and a test that depends on model
behaviour cannot tell you whether the harness around the model is correct.
"""

import json
from dataclasses import dataclass, field
from typing import Any, cast

from openai import APITimeoutError, AsyncOpenAI

from regressor.classify import build_messages, classify, render_email
from regressor.contracts import ClassificationOutput, EmailInput, FewShotExample, PromptConfig
from regressor.prompts import compute_content_hash

EXAMPLES = (
    FewShotExample(
        subject="Refund",
        body="Please refund INV-1.",
        category="billing",
        summary="Customer asks for a refund of INV-1.",
    ),
)

EMAIL = EmailInput(id="e-1", subject="App crashes", body="  The export button 500s.  ")


def make_config() -> PromptConfig:
    system_prompt = "Classify the email."
    return PromptConfig(
        prompt_id="t_stub",
        content_hash=compute_content_hash(system_prompt, EXAMPLES),
        system_prompt=system_prompt,
        few_shot_examples=EXAMPLES,
        model_snapshot="gpt-4o-mini-2024-07-18",
        temperature=0.0,
    )


# --- stub provider ---------------------------------------------------------


@dataclass
class StubMessage:
    content: str | None = None
    refusal: str | None = None
    parsed: ClassificationOutput | None = None


@dataclass
class StubChoice:
    message: StubMessage
    finish_reason: str = "stop"


@dataclass
class StubUsage:
    prompt_tokens: int
    completion_tokens: int


@dataclass
class StubCompletion:
    choices: list[StubChoice]
    usage: StubUsage | None = None


@dataclass
class StubCompletions:
    result: Any
    calls: list[dict[str, Any]] = field(default_factory=list)

    async def parse(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


@dataclass
class StubChat:
    completions: StubCompletions


class StubClient:
    def __init__(self, result: Any) -> None:
        self.chat = StubChat(completions=StubCompletions(result=result))


def stub(result: Any) -> tuple[AsyncOpenAI, StubClient]:
    """Return the stub typed as the real client, plus the stub for assertions."""
    client = StubClient(result)
    return cast("AsyncOpenAI", client), client


def ok_completion(
    category: str = "technical",
    summary: str = "Export button returns a 500.",
) -> StubCompletion:
    parsed = ClassificationOutput.model_validate({"category": category, "summary": summary})
    return StubCompletion(
        choices=[
            StubChoice(
                message=StubMessage(content=parsed.model_dump_json(), parsed=parsed),
            )
        ],
        usage=StubUsage(prompt_tokens=310, completion_tokens=24),
    )


# --- happy path ------------------------------------------------------------


async def test_successful_call_records_output_and_provenance() -> None:
    client, _ = stub(ok_completion())
    config = make_config()

    result = await classify(EMAIL, config, client=client)

    assert result.parse_ok is True
    assert result.error is None
    assert result.output is not None
    assert result.output.category == "technical"
    assert result.output.summary == "Export button returns a 500."
    assert result.email_id == "e-1"
    assert result.prompt_tokens == 310
    assert result.completion_tokens == 24
    assert result.latency_ms >= 0.0
    # Provenance comes from the config, so a result can be traced to what ran.
    assert result.model_snapshot == config.model_snapshot
    assert result.content_hash == config.content_hash


async def test_request_uses_the_pinned_snapshot_and_configured_temperature() -> None:
    client, spy = stub(ok_completion())
    config = make_config()

    await classify(EMAIL, config, client=client)

    assert len(spy.chat.completions.calls) == 1
    call = spy.chat.completions.calls[0]
    assert call["model"] == "gpt-4o-mini-2024-07-18"
    assert call["temperature"] == 0.0
    assert call["response_format"] is ClassificationOutput


# --- failures are data, not exceptions -------------------------------------


async def test_transport_error_is_captured_as_a_failed_row() -> None:
    client, _ = stub(APITimeoutError(request=cast("Any", None)))

    result = await classify(EMAIL, make_config(), client=client)

    assert result.parse_ok is False
    assert result.output is None
    assert result.error is not None
    assert result.error.startswith("APITimeoutError")
    assert result.prompt_tokens == 0
    assert result.latency_ms >= 0.0


async def test_refusal_is_captured_as_a_failed_row() -> None:
    completion = StubCompletion(
        choices=[StubChoice(message=StubMessage(refusal="I can't help with that."))],
        usage=StubUsage(prompt_tokens=12, completion_tokens=0),
    )
    client, _ = stub(completion)

    result = await classify(EMAIL, make_config(), client=client)

    assert result.parse_ok is False
    assert result.output is None
    assert result.error == "refusal: I can't help with that."
    # Token cost is still recorded: a refused call is not a free call.
    assert result.prompt_tokens == 12


async def test_unparsed_response_keeps_the_raw_text_for_diagnosis() -> None:
    completion = StubCompletion(
        choices=[
            StubChoice(
                message=StubMessage(content='{"category": "bil', parsed=None),
                finish_reason="length",
            )
        ],
        usage=StubUsage(prompt_tokens=300, completion_tokens=16),
    )
    client, _ = stub(completion)

    result = await classify(EMAIL, make_config(), client=client)

    assert result.parse_ok is False
    assert result.output is None
    assert result.raw_text == '{"category": "bil'
    assert result.error is not None
    assert "finish_reason=length" in result.error


async def test_empty_choices_is_captured_as_a_failed_row() -> None:
    client, _ = stub(StubCompletion(choices=[]))

    result = await classify(EMAIL, make_config(), client=client)

    assert result.parse_ok is False
    assert result.error == "provider returned no choices"


async def test_missing_usage_defaults_to_zero_tokens() -> None:
    completion = ok_completion()
    completion.usage = None
    client, _ = stub(completion)

    result = await classify(EMAIL, make_config(), client=client)

    assert result.parse_ok is True
    assert result.prompt_tokens == 0
    assert result.completion_tokens == 0


# --- prompt assembly -------------------------------------------------------


def test_messages_are_system_then_few_shot_pairs_then_the_email() -> None:
    messages = build_messages(EMAIL, make_config())

    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[0]["content"] == "Classify the email."

    answer = json.loads(cast("str", messages[2]["content"]))
    assert answer == {
        "category": "billing",
        "summary": "Customer asks for a refund of INV-1.",
    }

    final = cast("str", messages[3]["content"])
    assert final == "Subject: App crashes\n\nThe export button 500s."


def test_examples_and_the_case_under_test_are_rendered_identically() -> None:
    """A formatting mismatch here is a silent prompt bug, so it is pinned."""
    example = EXAMPLES[0]
    messages = build_messages(
        EmailInput(id="x", subject=example.subject, body=example.body), make_config()
    )

    assert messages[1]["content"] == messages[3]["content"]


def test_missing_subject_is_rendered_explicitly() -> None:
    assert render_email(None, "body text") == "Subject: (none)\n\nbody text"
