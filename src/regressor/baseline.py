"""The baseline pointer: which recorded run represents production right now.

`data/baseline.json` pins one `run_id`. Everything that asks "did quality
drop?" compares against that run and no other, which is what makes a red build
name a cause: the comparison is against a specific, committed, reviewable
decision rather than against whatever happened to run last.

**Promotion is never automatic, and that is the entire design.** A system that
advanced its own baseline on a green build would ratchet: each run becomes the
thing the next run is measured against, so a sequence of changes each one case
worse than the last passes every individual check and arrives anywhere at all.
The pointer only moves when a person runs `regressor promote`, and the only
function here that writes the file is `promote`.

Two things are deliberately *not* in the file.

**No scores.** Not a pass rate, not a judged mean, not a delta. Those are
computed from the run's rows on read, exactly as `store.py` requires, and a
copy of them here would be a second version of the truth that goes stale the
moment a grader is fixed - while still looking authoritative in a diff.

**No fallback.** If the pointer is missing, `resolve_baseline` raises and says
to promote something. Quietly defaulting to the most recent run is how the
baseline becomes implicit again, and an implicit baseline is the thing this
file exists to replace.

What *is* in the file, beside the id, is the run's identity: prompt, model,
judge, rubric and dataset hashes. Those are immutable properties of a recorded
run rather than derived numbers, so they cannot go stale, and they earn their
place twice over. They make the committed diff reviewable - a reader sees
`model_snapshot` change rather than one opaque id becoming another - and they
let a pointer whose run is missing from the local log be diagnosed, which is
the normal case rather than a corner one: this file is committed and
`.regressor/runs.db` is not, so a fresh clone has the pointer and none of the
runs.
"""

import json
import subprocess
from collections.abc import Mapping
from pathlib import Path
from shutil import which
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from regressor.calibration import utc_now_iso
from regressor.runner import STATUS_COMPLETE
from regressor.store import KIND_EVAL, RunRecord, Store

BASELINE_RELPATH = Path("data") / "baseline.json"
POINTER_SCHEMA_VERSION = 1

# The identity fields a promoted run is pinned by. Compared, never recomputed:
# if the log and the pointer disagree about any of these, something has been
# rewritten and the disagreement is the finding.
IDENTITY_FIELDS = (
    "prompt_id",
    "prompt_hash",
    "model_snapshot",
    "judge_snapshot",
    "rubric_hash",
    "dataset_hash",
)


class BaselineError(ValueError):
    """The baseline pointer is missing, unusable, or being moved illegitimately."""


def default_baseline_path() -> Path:
    return Path.cwd() / BASELINE_RELPATH


def git_user_name(root: Path | None = None) -> str | None:
    """`git config user.name`, for attributing a promotion to a person.

    A promotion is a decision someone made, so the record says who. Returns
    None outside a checkout or without git, which is a legitimate state rather
    than an error - the caller asks instead.
    """
    git = which("git")
    if git is None:
        return None
    try:
        # Fixed argv, absolute binary, no shell: nothing user-supplied.
        completed = subprocess.run(  # noqa: S603
            [git, "config", "user.name"],
            cwd=root if root is not None else Path.cwd(),
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or None


class BaselinePointer(BaseModel):
    """One promotion: which run is production, who said so, and when."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str = Field(min_length=1)
    promoted_at: str = Field(min_length=1)
    promoted_by: str = Field(min_length=1)
    prompt_id: str = Field(min_length=1)
    prompt_hash: str = Field(min_length=1)
    model_snapshot: str = Field(min_length=1)
    judge_snapshot: str | None = None
    rubric_hash: str | None = None
    dataset_hash: str = Field(min_length=1)
    # The commit the promoted run was made from, carried so a reader can get
    # back to the code. A `-dirty` suffix is preserved rather than cleaned:
    # promoting a run from an uncommitted tree is a real thing people do and a
    # real thing a later reader needs to know.
    git_sha: str | None = None
    note: str | None = None
    schema_version: int = POINTER_SCHEMA_VERSION

    @model_validator(mode="after")
    def _check_note(self) -> Self:
        if self.note is not None and not self.note.strip():
            raise ValueError("note is empty or whitespace only")
        return self

    @classmethod
    def from_run(
        cls,
        record: RunRecord,
        *,
        promoted_by: str,
        note: str | None = None,
        promoted_at: str | None = None,
    ) -> Self:
        return cls(
            run_id=record.run_id,
            promoted_at=promoted_at or utc_now_iso(),
            promoted_by=promoted_by,
            prompt_id=record.prompt_id,
            prompt_hash=record.prompt_hash,
            model_snapshot=record.model_snapshot,
            judge_snapshot=record.judge_snapshot,
            rubric_hash=record.rubric_hash,
            dataset_hash=record.dataset_hash,
            git_sha=record.git_sha,
            note=note,
        )

    def disagreements(self, record: RunRecord) -> tuple[str, ...]:
        """Identity fields where the log disagrees with this pointer.

        Should always be empty. Runs are append-only, so a disagreement means
        the log was rewritten or the pointer hand-edited, and either way the
        pinned baseline is not the run it claims to be.
        """
        return tuple(
            f"{field}: pointer says {getattr(self, field)!r}, run says {getattr(record, field)!r}"
            for field in IDENTITY_FIELDS
            if getattr(self, field) != getattr(record, field)
        )

    def to_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"


def load_pointer(path: Path | None = None) -> BaselinePointer | None:
    """Read the pointer. A missing file means nothing is promoted yet.

    That is a legitimate state - the tooling is committed before the first
    promotion - so it is None rather than an error. Callers that cannot work
    without a baseline raise their own message; see `resolve_baseline`.
    """
    target = path if path is not None else default_baseline_path()
    if not target.exists():
        return None
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BaselineError(f"{target}: invalid JSON: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise BaselineError(f"{target}: expected a JSON object, got {type(payload).__name__}")
    try:
        return BaselinePointer.model_validate(payload)
    except ValidationError as exc:
        raise BaselineError(f"{target}: {exc}") from exc


def write_pointer(path: Path, pointer: BaselinePointer) -> None:
    """Write the pointer. Called only by `promote`.

    Pretty-printed with sorted keys because this file is reviewed in a pull
    request like source: a one-line diff showing which hash moved is the
    mechanism by which a promotion gets noticed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(pointer.to_json(), encoding="utf-8")


def assert_promotable(store: Store, run_id: str) -> RunRecord:
    """The run, if it can legitimately represent production.

    Three refusals, each of which has already caused a real problem in this
    project or is one rule away from it. An **aborted** run graded a subset of
    the cases, so its aggregates describe a different evaluation and every
    later comparison against it would be measuring the missing cases. A
    **calibration** repeat is a deliberate duplicate whose only purpose is to
    show how much a number moves on its own - promoting one pins production to
    an arbitrary draw from the instrument's noise, which is the same mistake
    `Store.latest_complete_run` and `_resolve_run` each had to be taught
    separately. A run with **no rows** cannot be compared against at all.
    """
    record = store.fetch_run(run_id)
    if record is None:
        raise BaselineError(
            f"no run recorded with id {run_id!r}. `regressor run` records one; the run log "
            f"is per-machine, so a run made elsewhere is not promotable here"
        )
    if record.status != STATUS_COMPLETE:
        raise BaselineError(
            f"run {run_id} is {record.status}, not complete: it graded a subset of the cases, "
            f"so promoting it would make every later comparison measure the missing ones"
        )
    if record.kind != KIND_EVAL:
        raise BaselineError(
            f"run {run_id} is kind={record.kind or 'unknown'}, not an eval run. A calibration "
            f"repeat is a deliberate duplicate that measures the instrument, so pinning "
            f"production to one pins it to a single draw from the instrument's own noise"
        )
    if not store.grader_names(run_id):
        raise BaselineError(
            f"run {run_id} recorded no grader results, so there is nothing to compare against"
        )
    return record


def promote(
    store: Store,
    run_id: str,
    *,
    path: Path,
    promoted_by: str,
    note: str | None = None,
    promoted_at: str | None = None,
) -> BaselinePointer:
    """Move the pointer to `run_id`. The only writer of the pointer file.

    Deliberately takes no "if better" test. Promoting a run that scores worse
    than the outgoing baseline is sometimes the right call - an accepted
    tradeoff, a deliberate scope change - and encoding a quality gate here
    would both duplicate the comparison layer and quietly prevent a legitimate
    decision. What this guarantees is that the move is explicit and attributed;
    whether it is *wise* is for the caller to show the promoter first.
    """
    record = assert_promotable(store, run_id)
    pointer = BaselinePointer.from_run(
        record, promoted_by=promoted_by, note=note, promoted_at=promoted_at
    )
    write_pointer(path, pointer)
    return pointer


def resolve_baseline(store: Store, path: Path | None = None) -> RunRecord:
    """The pinned run, or an error saying what to do about it.

    No fallback to "the latest run" on purpose. That fallback is what makes a
    baseline implicit, and an implicit baseline cannot be reviewed, cannot be
    pinned in a pull request, and silently changes meaning every time anything
    runs.
    """
    target = path if path is not None else default_baseline_path()
    pointer = load_pointer(target)
    if pointer is None:
        raise BaselineError(
            f"no baseline is pinned ({target} does not exist). Promote a run deliberately "
            f"with `regressor promote <run_id>` - there is no automatic baseline, because "
            f"one that moves on its own cannot tell a regression from a ratchet"
        )
    record = store.fetch_run(pointer.run_id)
    if record is None:
        raise BaselineError(
            f"the pinned baseline {pointer.run_id} is not in this run log. The pointer is "
            f"committed and the log is per-machine, so this is expected on a fresh clone: "
            f"re-run the pinned configuration (prompt {pointer.prompt_id}, model "
            f"{pointer.model_snapshot}) and promote the result, or point --db at the log "
            f"that holds it"
        )
    drift = pointer.disagreements(record)
    if drift:
        raise BaselineError(
            f"the pinned baseline {pointer.run_id} does not match its record in the log: "
            + "; ".join(drift)
            + ". Runs are append-only, so either the log was rewritten or the pointer was "
            "hand-edited, and the pinned baseline is not the run it claims to be"
        )
    return record


def pointer_payload(pointer: BaselinePointer | None) -> dict[str, Any]:
    """Report-shaped view of the pointer, for embedding in a comparison."""
    if pointer is None:
        return {"pinned": False, "reason": "no baseline promoted yet"}
    return {"pinned": True, **pointer.model_dump(mode="json")}
