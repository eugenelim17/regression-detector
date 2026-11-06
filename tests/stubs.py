"""Shared provider stubs for the eval-engine tests.

No test in this suite may make a live provider call: it would cost money, it
would be flaky, and a test whose result depends on model behaviour cannot tell
you whether the harness around the model is correct.

`StubProvider` stands in for `AsyncOpenAI`. It routes on the `response_format`
the caller asked for, so one stub can serve both the classification call and
the judge call in the same run - which is what the runner actually does - and
each queue can be scripted independently with completions, exceptions, or
callables. It also records the peak number of concurrent calls, which is the
only honest way to assert that the runner's semaphore bound is real.
"""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

import httpx
from openai import APITimeoutError, AsyncOpenAI, InternalServerError, RateLimitError

from regressor.contracts import ClassificationOutput
from regressor.judge import JudgeVerdict

# --- response shapes --------------------------------------------------------


@dataclass
class StubMessage:
    content: str | None = None
    refusal: str | None = None
    parsed: Any = None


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


def classification(
    category: str = "technical",
    summary: str = "Export button returns a 500.",
    *,
    prompt_tokens: int = 300,
    completion_tokens: int = 20,
) -> StubCompletion:
    parsed = ClassificationOutput.model_validate({"category": category, "summary": summary})
    return StubCompletion(
        choices=[StubChoice(message=StubMessage(content=parsed.model_dump_json(), parsed=parsed))],
        usage=StubUsage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


def malformed(finish_reason: str = "length") -> StubCompletion:
    """A response that arrived but does not conform to the schema."""
    return StubCompletion(
        choices=[
            StubChoice(
                message=StubMessage(content='{"category": "bil', parsed=None),
                finish_reason=finish_reason,
            )
        ],
        usage=StubUsage(prompt_tokens=300, completion_tokens=5),
    )


def verdict(
    score: int = 4,
    reason: str = "Keeps the invoice number and the ask.",
    *,
    prompt_tokens: int = 400,
    completion_tokens: int = 30,
) -> StubCompletion:
    parsed = JudgeVerdict(score=score, reason=reason)
    return StubCompletion(
        choices=[StubChoice(message=StubMessage(content=parsed.model_dump_json(), parsed=parsed))],
        usage=StubUsage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


def refusal(text: str = "I cannot help with that.") -> StubCompletion:
    return StubCompletion(
        choices=[StubChoice(message=StubMessage(content=None, refusal=text))],
        usage=StubUsage(prompt_tokens=120, completion_tokens=0),
    )


# --- provider errors --------------------------------------------------------


# The SDK's exception types are annotated against the httpx build it vendors,
# which is not the `httpx` this project depends on directly. The objects are
# interchangeable for the three attributes these errors actually read - status
# code, request, headers - so the cast is a type-level accommodation, not a
# runtime one. Real SDK exception classes are used rather than stand-ins
# because `classify` catches `OpenAIError` and reads the status code off it:
# a fake would not exercise either.
def _request() -> Any:
    return cast("Any", httpx.Request("POST", "https://api.openai.com/v1/chat/completions"))


def _response(status: int) -> Any:
    return cast("Any", httpx.Response(status, request=_request()))


def rate_limited(message: str = "rate limit reached") -> RateLimitError:
    return RateLimitError(message, response=_response(429), body=None)


def server_error(status: int = 503) -> InternalServerError:
    return InternalServerError("upstream unavailable", response=_response(status), body=None)


def timed_out() -> APITimeoutError:
    return APITimeoutError(request=_request())


# --- the stub client --------------------------------------------------------

Scripted = StubCompletion | BaseException | Callable[[dict[str, Any]], Any]


@dataclass
class _Queue:
    """A scripted sequence of outcomes.

    The last entry repeats once the script runs out, so a test over 96 cases
    does not have to list 96 identical responses.
    """

    script: list[Scripted] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)
    index: int = 0

    def next_for(self, kwargs: dict[str, Any]) -> Any:
        self.calls.append(kwargs)
        if not self.script:
            raise AssertionError("stub provider was called with an empty script")
        item = self.script[min(self.index, len(self.script) - 1)]
        self.index += 1
        if callable(item):
            return item(kwargs)
        return item

    @property
    def count(self) -> int:
        return len(self.calls)


class StubCompletions:
    def __init__(self, feature: list[Scripted], judge: list[Scripted]) -> None:
        self.feature = _Queue(script=list(feature))
        self.judge = _Queue(script=list(judge))
        self.in_flight = 0
        self.max_in_flight = 0

    async def parse(self, **kwargs: Any) -> Any:
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            # Yield to the loop so concurrent callers actually overlap; without
            # it every call would complete before the next one started and the
            # concurrency assertions would pass vacuously.
            await asyncio.sleep(0)
            queue = self.judge if kwargs.get("response_format") is JudgeVerdict else self.feature
            outcome = queue.next_for(kwargs)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome
        finally:
            self.in_flight -= 1


@dataclass
class StubChat:
    completions: StubCompletions


class StubProvider:
    """Quacks like `AsyncOpenAI` for the one method this project calls."""

    def __init__(
        self,
        feature: list[Scripted] | None = None,
        judge: list[Scripted] | None = None,
    ) -> None:
        self.chat = StubChat(completions=StubCompletions(feature or [], judge or []))

    @property
    def client(self) -> AsyncOpenAI:
        """The stub, typed as the real client for the call sites under test."""
        return cast("AsyncOpenAI", self)

    @property
    def feature_calls(self) -> int:
        return self.chat.completions.feature.count

    @property
    def judge_calls(self) -> int:
        return self.chat.completions.judge.count

    @property
    def max_in_flight(self) -> int:
        return self.chat.completions.max_in_flight

    def feature_kwargs(self, index: int = 0) -> dict[str, Any]:
        return self.chat.completions.feature.calls[index]

    def judge_kwargs(self, index: int = 0) -> dict[str, Any]:
        return self.chat.completions.judge.calls[index]
