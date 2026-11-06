"""Loading and identifying versioned prompts.

A prompt's identity is its content hash, and the hash is derived, never
declared: it is computed from the file at load time and cannot be written into
the YAML. A hand-maintained hash is worse than no hash, because the one moment
it goes stale is the moment someone edits a prompt without updating it - which
is exactly the change the harness exists to catch.
"""

import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from regressor.contracts import FewShotExample, PromptConfig

# Bumping this invalidates every stored hash and therefore every historical
# baseline keyed by one. Treat a change here as a deliberate baseline reset.
HASH_SCHEME = "sha256/v1"

# A pinned snapshot ends in a release date. Floating aliases like `gpt-4o` are
# repointed by the provider without a commit here, which would let the model
# under test change between two runs the report claims are comparable.
_PINNED_SNAPSHOT_SUFFIX_LEN = 11  # "-YYYY-MM-DD"

_PROMPTS_DIR_ENV = "REGRESSOR_PROMPTS_DIR"


class PromptError(ValueError):
    """A prompt file is missing, malformed, or violates a project hard rule.

    This is raised, unlike a model parse failure: a bad prompt file is a broken
    build, not a data point to score.
    """


class _PromptFile(BaseModel):
    """The on-disk YAML shape.

    `extra="forbid"` is doing real work: it turns a typo like `model:` instead
    of `model_snapshot:` into a load error rather than a silent fallback to a
    different model than the report will claim was used.
    """

    model_config = ConfigDict(extra="forbid")

    prompt_id: str = Field(min_length=1)
    model_snapshot: str = Field(min_length=1)
    temperature: float = Field(ge=0.0, le=2.0)
    system_prompt: str = Field(min_length=1)
    few_shot_examples: list[FewShotExample] = Field(default_factory=list)
    label: str | None = None


def default_prompts_dir() -> Path:
    """Where prompts live when a caller does not say.

    Resolved from the working directory rather than from this file's location,
    so the same code finds `/app/prompts` in the container and `./prompts` in a
    checkout. `REGRESSOR_PROMPTS_DIR` overrides both.
    """
    override = os.environ.get(_PROMPTS_DIR_ENV)
    return Path(override) if override else Path.cwd() / "prompts"


def compute_content_hash(system_prompt: str, few_shot_examples: Sequence[FewShotExample]) -> str:
    """Hash the prompt content that the model actually sees.

    Deliberately excluded: `model_snapshot`, `temperature`, `prompt_id`, and
    `label`. Those are recorded alongside the hash on every result instead. If
    the model id were folded in, a model swap and a prompt edit would produce
    the same kind of hash change, and the report could no longer tell the
    reader which variable moved.

    The system prompt is stripped before hashing so that trailing-newline noise
    from a YAML block scalar does not read as a prompt revision.
    """
    payload = {
        "scheme": HASH_SCHEME,
        "system_prompt": system_prompt.strip(),
        "few_shot_examples": [example.model_dump(mode="json") for example in few_shot_examples],
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def assert_pinned_snapshot(model_snapshot: str, source: Path | str) -> None:
    """Refuse a model id that is not a dated snapshot.

    Public because the judge is pinned under the same rule as the feature
    model: a judge that the provider can repoint silently invalidates every
    tier-2 baseline without a commit to point at.
    """
    tail = model_snapshot[-_PINNED_SNAPSHOT_SUFFIX_LEN:]
    dated = (
        len(model_snapshot) > _PINNED_SNAPSHOT_SUFFIX_LEN
        and tail[0] == "-"
        and tail[1:5].isdigit()
        and tail[5] == "-"
        and tail[6:8].isdigit()
        and tail[8] == "-"
        and tail[9:11].isdigit()
    )
    if not dated:
        raise PromptError(
            f"{source}: model_snapshot {model_snapshot!r} is not a pinned dated snapshot "
            f"(expected a trailing -YYYY-MM-DD, e.g. 'gpt-4o-mini-2024-07-18'). A floating "
            f"alias lets the provider change the model under test without a commit."
        )


def load_prompt(path: Path) -> PromptConfig:
    """Load one prompt YAML file into a resolved, hashed `PromptConfig`."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PromptError(f"{path}: cannot read prompt file: {exc}") from exc

    try:
        raw: Any = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise PromptError(f"{path}: invalid YAML: {exc}") from exc

    if not isinstance(raw, dict):
        raise PromptError(f"{path}: expected a YAML mapping, got {type(raw).__name__}")

    if "content_hash" in raw:
        raise PromptError(
            f"{path}: content_hash must not appear in the YAML. It is computed from the file "
            f"at load time; a hand-written copy would go stale on the first prompt edit."
        )

    try:
        parsed = _PromptFile.model_validate(raw)
    except ValidationError as exc:
        raise PromptError(f"{path}: {exc}") from exc

    assert_pinned_snapshot(parsed.model_snapshot, path)

    examples = tuple(parsed.few_shot_examples)
    return PromptConfig(
        prompt_id=parsed.prompt_id,
        content_hash=compute_content_hash(parsed.system_prompt, examples),
        system_prompt=parsed.system_prompt,
        few_shot_examples=examples,
        model_snapshot=parsed.model_snapshot,
        temperature=parsed.temperature,
        label=parsed.label,
    )


def load_prompt_by_id(prompt_id: str, prompts_dir: Path | None = None) -> PromptConfig:
    """Load `<prompts_dir>/<prompt_id>.yaml` and check the file agrees with its name.

    The filename/`prompt_id` cross-check keeps a report's stated prompt id
    pointing at the file a reader would open to see what ran.
    """
    directory = prompts_dir if prompts_dir is not None else default_prompts_dir()
    path = directory / f"{prompt_id}.yaml"
    config = load_prompt(path)
    if config.prompt_id != prompt_id:
        raise PromptError(
            f"{path}: declares prompt_id {config.prompt_id!r} but is named {prompt_id!r}"
        )
    return config
