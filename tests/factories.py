"""Data factories for the eval-engine tests.

These build the minimum valid `GoldenExample` and `PromptConfig`, so that each
test can state only the field it is actually about. Cases built here are test
fixtures, not dataset content: nothing in here is ever written to
`data/golden/`, where the hard rule is that every case is authored by a person.
"""

from typing import Any

from regressor.contracts import Category, PromptConfig
from regressor.dataset import GoldenExample
from regressor.prompts import compute_content_hash

MODEL = "gpt-4o-mini-2024-07-18"
JUDGE_MODEL = "gpt-4o-2024-08-06"
UNPRICED_MODEL = "some-other-model-2025-01-01"


def golden(
    example_id: str = "gold_0001",
    *,
    expected: Category = "technical",
    acceptable: tuple[Category, ...] | None = None,
    reference_summary: str | None = None,
    split: str = "dev",
    body: str = "The export button returns a 500 every time I click it.",
    subject: str | None = "Export broken",
    **overrides: Any,
) -> GoldenExample:
    record: dict[str, Any] = {
        "id": example_id,
        "email_subject": subject,
        "email_body": body,
        "expected_category": expected,
        "acceptable_categories": list(acceptable) if acceptable else [expected],
        "reference_summary": reference_summary,
        "difficulty": "medium",
        "slices": [],
        "provenance": "authored",
        "split": split,
        "annotator_id": "tester",
        **overrides,
    }
    return GoldenExample.model_validate(record)


def prompt_config(
    *,
    model_snapshot: str = MODEL,
    temperature: float = 0.0,
    system_prompt: str = "Classify the email and summarise it.",
    prompt_id: str = "t_stub",
) -> PromptConfig:
    return PromptConfig(
        prompt_id=prompt_id,
        content_hash=compute_content_hash(system_prompt, ()),
        system_prompt=system_prompt,
        few_shot_examples=(),
        model_snapshot=model_snapshot,
        temperature=temperature,
    )
