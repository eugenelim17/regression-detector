"""Tests for prompt loading and content hashing."""

from pathlib import Path

import pytest

from regressor.contracts import FewShotExample
from regressor.prompts import PromptError, compute_content_hash, load_prompt, load_prompt_by_id

REPO_ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = REPO_ROOT / "prompts"

VALID_YAML = """\
prompt_id: t_valid
label: "a note"
model_snapshot: gpt-4o-mini-2024-07-18
temperature: 0.0
system_prompt: |
  Classify the email.
few_shot_examples:
  - subject: "Refund"
    body: "Please refund invoice INV-1."
    category: billing
    summary: "Customer asks for a refund of INV-1."
"""


def write_prompt(tmp_path: Path, text: str, name: str = "t_valid.yaml") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_loads_the_real_baseline_prompt() -> None:
    config = load_prompt_by_id("v1_baseline", PROMPTS_DIR)

    assert config.prompt_id == "v1_baseline"
    assert config.model_snapshot == "gpt-4o-mini-2024-07-18"
    assert config.temperature == 0.0
    assert len(config.few_shot_examples) == 2
    assert len(config.content_hash) == 64


def test_every_prompt_in_the_repo_pins_a_dated_snapshot() -> None:
    """The hard rule, enforced against the files that actually ship."""
    files = sorted(PROMPTS_DIR.glob("*.yaml"))
    assert files, "expected at least one prompt file"
    for path in files:
        config = load_prompt(path)
        assert config.model_snapshot[-11] == "-", f"{path} is not a dated snapshot"


def test_hash_covers_prompt_content_only(tmp_path: Path) -> None:
    """Metadata and the model must not move the hash.

    If they did, swapping the model would look like a prompt revision and the
    report could no longer say which variable changed.
    """
    base = load_prompt(write_prompt(tmp_path, VALID_YAML))

    relabelled = VALID_YAML.replace('label: "a note"', 'label: "a different note"')
    remodelled = VALID_YAML.replace("gpt-4o-mini-2024-07-18", "gpt-4o-2024-08-06")
    reheated = VALID_YAML.replace("temperature: 0.0", "temperature: 1.0")

    for variant, name in ((relabelled, "a.yaml"), (remodelled, "b.yaml"), (reheated, "c.yaml")):
        assert load_prompt(write_prompt(tmp_path, variant, name)).content_hash == base.content_hash


def test_hash_changes_when_prompt_text_or_examples_change(tmp_path: Path) -> None:
    base = load_prompt(write_prompt(tmp_path, VALID_YAML))

    edited_prompt = VALID_YAML.replace("Classify the email.", "Classify the email carefully.")
    edited_example = VALID_YAML.replace("INV-1", "INV-2")

    assert load_prompt(write_prompt(tmp_path, edited_prompt, "a.yaml")).content_hash != (
        base.content_hash
    )
    assert load_prompt(write_prompt(tmp_path, edited_example, "b.yaml")).content_hash != (
        base.content_hash
    )


def test_hash_ignores_trailing_whitespace_but_not_inner_text() -> None:
    example = FewShotExample(body="b", category="general", summary="s")

    assert compute_content_hash("Classify.\n\n", [example]) == compute_content_hash(
        "Classify.", [example]
    )
    assert compute_content_hash("Classify. Be brief.", [example]) != compute_content_hash(
        "Classify.  Be brief.",
        [example],  # internal whitespace is content, and survives
    )


def test_hash_is_order_sensitive_across_examples() -> None:
    first = FewShotExample(body="one", category="billing", summary="s1")
    second = FewShotExample(body="two", category="account", summary="s2")

    assert compute_content_hash("p", [first, second]) != compute_content_hash("p", [second, first])


def test_rejects_a_hand_written_content_hash(tmp_path: Path) -> None:
    text = VALID_YAML + "content_hash: deadbeef\n"
    with pytest.raises(PromptError, match="must not appear in the YAML"):
        load_prompt(write_prompt(tmp_path, text))


def test_rejects_a_floating_model_alias(tmp_path: Path) -> None:
    text = VALID_YAML.replace("gpt-4o-mini-2024-07-18", "gpt-4o-mini")
    with pytest.raises(PromptError, match="not a pinned dated snapshot"):
        load_prompt(write_prompt(tmp_path, text))


def test_rejects_an_unknown_key(tmp_path: Path) -> None:
    """A typo must fail the load, not silently select a different model."""
    text = VALID_YAML.replace("model_snapshot:", "model:") + "model_snapshot: gpt-4o-2024-08-06\n"
    with pytest.raises(PromptError):
        load_prompt(write_prompt(tmp_path, text))


def test_rejects_a_prompt_id_that_disagrees_with_its_filename(tmp_path: Path) -> None:
    write_prompt(tmp_path, VALID_YAML, "other_name.yaml")
    with pytest.raises(PromptError, match="but is named"):
        load_prompt_by_id("other_name", tmp_path)


def test_reports_a_missing_file_as_a_prompt_error(tmp_path: Path) -> None:
    with pytest.raises(PromptError, match="cannot read prompt file"):
        load_prompt_by_id("nope", tmp_path)


def test_rejects_malformed_yaml(tmp_path: Path) -> None:
    with pytest.raises(PromptError, match="invalid YAML"):
        load_prompt(write_prompt(tmp_path, "prompt_id: [unclosed\n"))
