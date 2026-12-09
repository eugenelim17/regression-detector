"""Tests for the baseline pointer.

The claim this module rests on is that the pointer never moves by itself, so
that is what most of these tests are about. The rest guard the three refusals
on `promote`, each of which pins production to something that cannot serve as
a baseline, and the fresh-clone case: the pointer is committed and the run log
is not, so a pinned id that is absent locally is the normal state rather than
corruption and has to say so.
"""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from regressor.baseline import (
    BASELINE_RELPATH,
    BaselineError,
    BaselinePointer,
    assert_promotable,
    load_pointer,
    promote,
    resolve_baseline,
    write_pointer,
)
from regressor.runner import STATUS_ABORTED, STATUS_COMPLETE
from regressor.store import (
    KIND_CALIBRATION,
    KIND_EVAL,
    ResultRow,
    RunRecord,
    Store,
    connect,
    utc_now_iso,
)
from tests.factories import MODEL

JUDGE = "gpt-4o-2024-08-06"


@pytest.fixture
def store() -> Store:
    return connect(Path(":memory:"))


def make_record(run_id: str = "run_1", **overrides: object) -> RunRecord:
    base = RunRecord(
        run_id=run_id,
        started_at=utc_now_iso(),
        finished_at=None,
        status=STATUS_COMPLETE,
        prompt_id="v1_baseline",
        prompt_hash="a" * 64,
        model_snapshot=MODEL,
        judge_snapshot=JUDGE,
        dataset_hash="b" * 64,
        git_sha="deadbeef",
        samples=1,
        rubric_hash="r" * 64,
        kind=KIND_EVAL,
    )
    return replace(base, **overrides)  # type: ignore[arg-type]


def seed(store: Store, record: RunRecord, *, with_rows: bool = True) -> RunRecord:
    store.start_run(replace(record, status="running"))
    if with_rows:
        store.record_results(
            [
                ResultRow(
                    run_id=record.run_id,
                    example_id="gold_0001",
                    sample_index=0,
                    grader_name="category_match",
                    score=1.0,
                    passed=True,
                    reason=None,
                    raw_output="{}",
                    prompt_tokens=100,
                    completion_tokens=20,
                    latency_ms=500.0,
                    cached=False,
                    created_at=utc_now_iso(),
                )
            ]
        )
    store.finish_run(record.run_id, record.status)
    fetched = store.fetch_run(record.run_id)
    assert fetched is not None
    return fetched


# --- the pointer never moves by itself --------------------------------------


def test_promote_is_the_only_writer_of_the_pointer() -> None:
    """An architectural guard, not a behavioural one.

    A system that advanced its own baseline on a green build would ratchet:
    each run becomes what the next is measured against, so a sequence of
    changes each one case worse than the last passes every check. The way that
    gets introduced is a later session calling `write_pointer` from a run or a
    gate, so the import is what this test watches.
    """
    package = Path(__file__).resolve().parents[1] / "src" / "regressor"
    offenders = [
        path.name
        for path in sorted(package.glob("*.py"))
        if path.name != "baseline.py" and "write_pointer" in path.read_text(encoding="utf-8")
    ]
    assert offenders == [], (
        f"{offenders} write the baseline pointer directly. Promotion must stay deliberate: "
        f"route it through `promote`, which requires an attributed, explicit decision"
    )


def test_the_pointer_stores_no_scores() -> None:
    """Identity only. A stored aggregate is a second copy of the truth.

    It goes stale the moment a grader is fixed while still looking
    authoritative in a diff, which is exactly what `store.py` refuses to do.
    """
    pointer = BaselinePointer.from_run(make_record(), promoted_by="tester")
    payload = json.loads(pointer.to_json())
    forbidden = {"pass_rate", "mean_score", "score", "delta", "accuracy", "n"}
    assert forbidden.isdisjoint(payload)


def test_the_pointer_round_trips_through_the_file(tmp_path: Path) -> None:
    path = tmp_path / BASELINE_RELPATH
    pointer = BaselinePointer.from_run(make_record(), promoted_by="tester", note="first baseline")
    write_pointer(path, pointer)
    assert load_pointer(path) == pointer


def test_the_pointer_file_is_written_for_review(tmp_path: Path) -> None:
    """Indented and key-sorted: the diff is how a promotion gets noticed."""
    path = tmp_path / "baseline.json"
    write_pointer(path, BaselinePointer.from_run(make_record(), promoted_by="tester"))
    text = path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert "\n  " in text
    keys = list(json.loads(text))
    assert keys == sorted(keys)


def test_a_missing_pointer_is_not_an_error(tmp_path: Path) -> None:
    """The tooling is committed before the first promotion."""
    assert load_pointer(tmp_path / "nope.json") is None


def test_a_corrupt_pointer_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "baseline.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(BaselineError, match="invalid JSON"):
        load_pointer(path)

    path.write_text('["a list"]', encoding="utf-8")
    with pytest.raises(BaselineError, match="expected a JSON object"):
        load_pointer(path)


# --- what may be promoted ---------------------------------------------------


def test_promote_refuses_an_aborted_run(store: Store) -> None:
    """It graded a subset, so later comparisons would measure the gap."""
    seed(store, make_record("run_part", status=STATUS_ABORTED))
    with pytest.raises(BaselineError, match="not complete"):
        assert_promotable(store, "run_part")


def test_promote_refuses_a_calibration_repeat(store: Store) -> None:
    """The third place this rule has had to be taught.

    `Store.latest_complete_run` and `cli._resolve_run` each learned it
    separately after selecting a noise repeat; pinning production to one would
    fix production to a single draw from the instrument's own noise.
    """
    seed(store, make_record("run_noise", kind=KIND_CALIBRATION))
    with pytest.raises(BaselineError, match="not an eval run"):
        assert_promotable(store, "run_noise")


def test_promote_refuses_a_run_with_no_rows(store: Store) -> None:
    seed(store, make_record("run_empty"), with_rows=False)
    with pytest.raises(BaselineError, match="no grader results"):
        assert_promotable(store, "run_empty")


def test_promote_refuses_an_unknown_run(store: Store) -> None:
    with pytest.raises(BaselineError, match="no run recorded"):
        assert_promotable(store, "run_nope")


def test_promote_records_who_and_why(store: Store, tmp_path: Path) -> None:
    seed(store, make_record("run_good"))
    path = tmp_path / "baseline.json"
    pointer = promote(
        store, "run_good", path=path, promoted_by="eugene", note="accepted the tradeoff"
    )
    assert pointer.run_id == "run_good"
    assert pointer.promoted_by == "eugene"
    assert pointer.note == "accepted the tradeoff"
    assert load_pointer(path) == pointer


def test_promote_has_no_quality_gate_of_its_own(store: Store, tmp_path: Path) -> None:
    """Pinning a worse run is a legitimate, deliberate decision.

    An accepted tradeoff or a scope change are both real reasons, and encoding
    a threshold here would duplicate the comparison layer while quietly
    preventing a call that is the promoter's to make.
    """
    seed(store, make_record("run_good"))
    worse = seed(store, make_record("run_worse", prompt_hash="c" * 64))
    store.record_results(
        [
            ResultRow(
                run_id=worse.run_id,
                example_id="gold_0002",
                sample_index=0,
                grader_name="category_match",
                score=0.0,
                passed=False,
                reason=None,
                raw_output="{}",
                prompt_tokens=100,
                completion_tokens=20,
                latency_ms=500.0,
                cached=False,
                created_at=utc_now_iso(),
            )
        ]
    )
    path = tmp_path / "baseline.json"
    promote(store, "run_good", path=path, promoted_by="eugene")
    pointer = promote(store, "run_worse", path=path, promoted_by="eugene")
    assert pointer.run_id == "run_worse"


# --- resolving it -----------------------------------------------------------


def test_resolve_refuses_to_guess_when_nothing_is_pinned(store: Store, tmp_path: Path) -> None:
    """No fallback to "the latest run".

    That fallback is what makes a baseline implicit, and an implicit baseline
    cannot be reviewed or pinned in a pull request.
    """
    seed(store, make_record("run_good"))
    with pytest.raises(BaselineError, match="no baseline is pinned"):
        resolve_baseline(store, tmp_path / "baseline.json")


def test_resolve_explains_a_pointer_whose_run_is_not_in_this_log(
    store: Store, tmp_path: Path
) -> None:
    """The fresh-clone case, which is normal rather than broken.

    `data/baseline.json` is committed and `.regressor/runs.db` is gitignored,
    so a new checkout has the pointer and none of the runs. The message has to
    say that, and say which configuration to re-run.
    """
    path = tmp_path / "baseline.json"
    write_pointer(
        path, BaselinePointer.from_run(make_record("run_elsewhere"), promoted_by="eugene")
    )
    with pytest.raises(BaselineError, match="fresh clone") as caught:
        resolve_baseline(store, path)
    assert "v1_baseline" in str(caught.value)
    assert MODEL in str(caught.value)


def test_resolve_detects_a_pointer_that_disagrees_with_the_log(
    store: Store, tmp_path: Path
) -> None:
    """Runs are append-only, so disagreement means something was rewritten."""
    seed(store, make_record("run_good"))
    path = tmp_path / "baseline.json"
    tampered = BaselinePointer.from_run(
        make_record("run_good", model_snapshot="gpt-4o-2024-08-06"), promoted_by="eugene"
    )
    write_pointer(path, tampered)
    with pytest.raises(BaselineError, match="does not match its record"):
        resolve_baseline(store, path)


def test_resolve_returns_the_pinned_run(store: Store, tmp_path: Path) -> None:
    seed(store, make_record("run_good"))
    path = tmp_path / "baseline.json"
    promote(store, "run_good", path=path, promoted_by="eugene")
    assert resolve_baseline(store, path).run_id == "run_good"
