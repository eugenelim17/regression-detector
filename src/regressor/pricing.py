"""What a call costs, per pinned model snapshot.

Cost is a first-class number here for two reasons: it is one of the recorded
metrics, and it is what the runner's spend ceiling is measured against. Both
need a price, and a price that is guessed is worse than no price - a budget
guard built on an invented rate either fires on a cheap run or fails to fire on
an expensive one.

So the table below is hand-maintained and keyed by the same pinned snapshot ids
the rest of the project insists on, and an unknown snapshot is an absence
rather than a default. `price_for` returns None, `cost_usd` records 0.0 with a
reason saying why, and `--budget-usd` refuses to run rather than pretend it can
enforce a ceiling it cannot measure.
"""

from dataclasses import dataclass

# Prices are USD per one million tokens, as published for the snapshots below.
# Keep this in sync deliberately: a provider price change is a real change to
# every recorded cost, and silently inheriting it would make two runs'
# `cost_usd` figures incomparable with no commit explaining the jump.
PRICES_AS_OF = "2026-10-14"


@dataclass(frozen=True)
class ModelPrice:
    """Per-token rates for one snapshot, in USD per million tokens."""

    input_per_mtok: float
    output_per_mtok: float


PRICES: dict[str, ModelPrice] = {
    "gpt-4o-mini-2024-07-18": ModelPrice(input_per_mtok=0.15, output_per_mtok=0.60),
    "gpt-4o-2024-08-06": ModelPrice(input_per_mtok=2.50, output_per_mtok=10.00),
    "gpt-4o-2024-11-20": ModelPrice(input_per_mtok=2.50, output_per_mtok=10.00),
    "gpt-4.1-mini-2025-04-14": ModelPrice(input_per_mtok=0.40, output_per_mtok=1.60),
    "gpt-4.1-2025-04-14": ModelPrice(input_per_mtok=2.00, output_per_mtok=8.00),
}

_PER_MILLION = 1_000_000.0

# Pre-flight estimation only. Four characters per token is the usual
# English-prose rule of thumb and is wrong on any individual email; it is used
# to decide whether a run plausibly fits inside a budget before any money is
# spent. Every recorded cost uses the provider's own token counts instead.
_CHARS_PER_TOKEN = 4.0

# What a classification reply costs in output tokens. The schema is a category
# plus one sentence, so this is stable enough to estimate with.
ESTIMATED_COMPLETION_TOKENS = 60


class PricingError(LookupError):
    """A price is needed for a snapshot that has none on file.

    Raised only where the missing price changes behaviour - enforcing a spend
    ceiling. Recording a cost without a price is a gap in a report; enforcing a
    ceiling without one is a false promise.
    """


def price_for(model_snapshot: str) -> ModelPrice | None:
    return PRICES.get(model_snapshot)


def require_price(model_snapshot: str) -> ModelPrice:
    price = price_for(model_snapshot)
    if price is None:
        raise PricingError(
            f"no price on file for {model_snapshot!r}, so spend cannot be measured. "
            f"Add it to regressor.pricing.PRICES (priced as of {PRICES_AS_OF}: "
            f"{', '.join(sorted(PRICES))}) or drop --budget-usd."
        )
    return price


def call_cost_usd(model_snapshot: str, prompt_tokens: int, completion_tokens: int) -> float | None:
    """Actual cost of one call from the provider's own token counts."""
    price = price_for(model_snapshot)
    if price is None:
        return None
    return (
        prompt_tokens * price.input_per_mtok + completion_tokens * price.output_per_mtok
    ) / _PER_MILLION


def estimate_tokens(text: str) -> int:
    """A deliberately rough token count for pre-flight estimates only."""
    return max(1, int(len(text) / _CHARS_PER_TOKEN))


def estimate_call_cost_usd(
    model_snapshot: str,
    prompt_text: str,
    completion_tokens: int = ESTIMATED_COMPLETION_TOKENS,
) -> float:
    """Upper-ish bound on one call, used before the call is made.

    Raises `PricingError` rather than returning 0.0: this function is only
    reached when a ceiling is being enforced, and an unpriced model there must
    stop the run instead of being treated as free.
    """
    price = require_price(model_snapshot)
    return (
        estimate_tokens(prompt_text) * price.input_per_mtok
        + completion_tokens * price.output_per_mtok
    ) / _PER_MILLION
