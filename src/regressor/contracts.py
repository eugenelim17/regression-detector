"""Typed contracts for the feature under test.

These models are the seam between the eval harness and the LLM feature. They
are deliberately small and provider-agnostic: `ClassificationOutput` doubles as
the JSON schema sent to the provider for structured outputs, and everything the
harness needs to attribute a score change later is captured on
`ClassificationResult` at call time rather than reconstructed afterwards.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# The triage queue this classifier feeds. Adding or renaming a member is a
# breaking change to every golden label and every recorded baseline, so it is
# a deliberate, committed decision - not something a prompt edit may drift.
Category = Literal["billing", "technical", "account", "general"]

CATEGORIES: tuple[Category, ...] = ("billing", "technical", "account", "general")


class EmailInput(BaseModel):
    """One customer support email, as handed to the classifier."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1, description="Stable id, unique within the golden dataset.")
    body: str = Field(min_length=1)
    subject: str | None = None


class ClassificationOutput(BaseModel):
    """What the model is asked to return.

    This class is passed to the provider as the response schema, so its field
    names and descriptions are part of the prompt surface: editing a
    description changes model behaviour and therefore invalidates baselines.
    Both fields are required and no extras are allowed, which is what strict
    structured-output mode demands.
    """

    model_config = ConfigDict(extra="forbid")

    category: Category = Field(description="The single best-fitting support category.")
    summary: str = Field(
        description=(
            "One sentence summarising the email for a human triage queue. State the "
            "concrete ask or problem, including any identifier the sender gave."
        ),
    )


class FewShotExample(BaseModel):
    """A worked example embedded in the prompt.

    Few-shot examples are prompt content, not evaluation data. They must never
    be drawn from `data/golden/`: an example the model has been shown is not a
    case the model is being tested on, and reusing one silently inflates the
    tier-1 score on that case.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    subject: str | None = None
    body: str = Field(min_length=1)
    category: Category
    summary: str = Field(min_length=1)


class PromptConfig(BaseModel):
    """A resolved, versioned prompt plus the pinned model it is evaluated on.

    `content_hash` identifies the prompt content alone and is computed at load
    time (see `regressor.prompts`); `model_snapshot` is tracked beside it
    rather than folded into it, so that a prompt change and a model change stay
    distinguishable in the report.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    prompt_id: str = Field(min_length=1)
    content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    system_prompt: str = Field(min_length=1)
    few_shot_examples: tuple[FewShotExample, ...] = ()
    model_snapshot: str = Field(min_length=1)
    temperature: float = Field(ge=0.0, le=2.0)
    label: str | None = Field(
        default=None,
        description="Human-readable note about this revision. Metadata only, never hashed.",
    )


class ClassificationResult(BaseModel):
    """The outcome of one classification call, success or failure.

    A failed call is a recorded row, not an exception: a single malformed
    response must not abort a run over the whole golden set, and the failure
    rate is itself a quality signal the report needs to show.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    email_id: str
    output: ClassificationOutput | None
    raw_text: str
    parse_ok: bool
    latency_ms: float = Field(ge=0.0)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    model_snapshot: str
    content_hash: str
    error: str | None = None
    # The error, split into the two parts a caller can branch on. The message
    # above is for a human reading a report; these are for the runner deciding
    # whether to retry. Sniffing a rate limit out of `error` with a substring
    # match would silently stop retrying the day the provider rewords it.
    error_type: str | None = Field(
        default=None,
        description="Exception class name when the call failed, e.g. 'RateLimitError'.",
    )
    status_code: int | None = Field(
        default=None,
        description="HTTP status when the provider supplied one. None for transport errors.",
    )
