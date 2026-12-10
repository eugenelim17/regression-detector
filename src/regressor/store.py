"""Where runs are recorded: SQLite, per-example rows, aggregates on read.

Two rules shape this module.

**Per-example rows are the source of truth.** The table that matters is
`results`, one row per (run, example, sample, grader). Everything a report
says - accuracy, per-slice breakdowns, which cases flipped between two runs -
is derived from those rows at read time. A run that only stored "accuracy:
0.91" could tell you a number moved but never which inputs moved it, and
"which inputs" is the entire diagnostic value of the system.

**Aggregates are never stored.** No column holds a mean, a pass rate, or a
delta. A stored aggregate is a second copy of the truth that drifts the moment
a grader is fixed or a row is corrected, and the drift is invisible because
both numbers look authoritative. Recomputing is cheap at this scale: a run is
on the order of a few hundred rows.

The database file is local state, not source - it is gitignored. Nothing in
here is a migration framework: `connect` creates the schema if it is absent,
and a schema change that cannot be made additively is handled by deleting the
file and re-running, which is honest about the fact that old rows graded by
different code were never comparable anyway.
"""

import hashlib
import json
import os
import secrets
import sqlite3
import subprocess
from collections.abc import Iterable, Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from shutil import which

from regressor.contracts import ClassificationResult
from regressor.dataset import GoldenExample
from regressor.judge import JudgeOutcome

_DB_PATH_ENV = "REGRESSOR_DB"
DEFAULT_DB_RELPATH = Path(".regressor") / "runs.db"

# Bumping this is a declaration that old rows are not comparable to new ones.
# It is recorded on every run so a later reader can tell why two runs of the
# same prompt disagree.
SCHEMA_VERSION = 1

# Why a run happened, which decides whether it may serve as a baseline.
#
# `eval` is a measurement of a prompt: a candidate baseline. `calibration` is a
# deliberate duplicate of a run that already exists - a noise-floor repeat -
# made to measure the instrument rather than the feature. Those repeats are
# chosen for being redundant, and one of them is by definition the unluckiest
# run in the log, so treating the most recent as a known-good baseline would
# compare the next prompt against an artifact of the measurement. Recording the
# intent is the only honest way to tell them apart; inferring it from a
# free-text note would make a baseline depend on how someone worded a flag.
KIND_EVAL = "eval"
KIND_CALIBRATION = "calibration"
RUN_KINDS = (KIND_EVAL, KIND_CALIBRATION)

# Rows written before this column existed carry NULL, and `None` is kept as a
# distinct third state rather than back-filled to `eval`. Those runs really did
# not record why they happened, and the calibration commands that produce
# duplicates already existed for some of them - so assuming `eval` would
# silently readmit the exact noise-floor repeat this column exists to exclude.
# Unknown intent is therefore not a baseline candidate, which costs nothing: a
# real comparison starts by recording a fresh baseline anyway.

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id          TEXT PRIMARY KEY,
    started_at      TEXT NOT NULL,
    finished_at     TEXT,
    status          TEXT NOT NULL,
    prompt_id       TEXT NOT NULL,
    prompt_hash     TEXT NOT NULL,
    model_snapshot  TEXT NOT NULL,
    judge_snapshot  TEXT,
    rubric_hash     TEXT,
    dataset_hash    TEXT NOT NULL,
    git_sha         TEXT,
    samples         INTEGER NOT NULL,
    schema_version  INTEGER NOT NULL,
    kind            TEXT,
    note            TEXT
);

CREATE TABLE IF NOT EXISTS results (
    run_id            TEXT NOT NULL,
    example_id        TEXT NOT NULL,
    sample_index      INTEGER NOT NULL,
    grader_name       TEXT NOT NULL,
    score             REAL NOT NULL,
    passed            INTEGER NOT NULL,
    reason            TEXT,
    raw_output        TEXT NOT NULL,
    prompt_tokens     INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    latency_ms        REAL NOT NULL,
    cached            INTEGER NOT NULL,
    created_at        TEXT NOT NULL,
    PRIMARY KEY (run_id, example_id, sample_index, grader_name),
    FOREIGN KEY (run_id) REFERENCES runs (run_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS results_by_grader ON results (run_id, grader_name);

CREATE TABLE IF NOT EXISTS cache (
    cache_key         TEXT PRIMARY KEY,
    model_snapshot    TEXT NOT NULL,
    prompt_hash       TEXT NOT NULL,
    example_id        TEXT NOT NULL,
    sample_index      INTEGER NOT NULL,
    result_json       TEXT NOT NULL,
    created_at        TEXT NOT NULL
);

-- Judge verdicts cache separately from classification responses. They are
-- keyed on different things - a verdict depends on the rubric and on the
-- candidate summary, not on the prompt that produced it - and tier 2 is the
-- expensive half of a run, so replaying only tier 1 would leave most of the
-- cost of a re-run in place.
CREATE TABLE IF NOT EXISTS judge_cache (
    cache_key         TEXT PRIMARY KEY,
    judge_snapshot    TEXT NOT NULL,
    rubric_hash       TEXT NOT NULL,
    example_id        TEXT NOT NULL,
    outcome_json      TEXT NOT NULL,
    created_at        TEXT NOT NULL
);
"""


# --- paths and ids ----------------------------------------------------------


def default_db_path() -> Path:
    """Where runs are recorded when a caller does not say.

    Resolved from the working directory, like the prompt and data directories,
    so the container and a checkout behave the same. `REGRESSOR_DB` overrides.
    """
    override = os.environ.get(_DB_PATH_ENV)
    return Path(override) if override else Path.cwd() / DEFAULT_DB_RELPATH


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def new_run_id() -> str:
    """A sortable, human-readable run id.

    Timestamp first so `ORDER BY run_id` is chronological without parsing, plus
    random suffix so two runs started in the same second cannot collide.
    """
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"run_{stamp}_{secrets.token_hex(3)}"


def git_sha(root: Path | None = None) -> str | None:
    """The commit the run was made from, suffixed `-dirty` if tracked files differ.

    The suffix is the point. This whole system exists to attribute a score
    change to a committed cause, and a bare sha recorded from a modified tree
    names a commit whose contents are not what actually ran - which is the one
    failure mode that makes a report confidently wrong.

    **Untracked files do not count**, which is a deliberate narrowing and the
    same rule `git describe --dirty` follows. The first version counted them,
    via a bare `git status --porcelain`, and the result was that every CI run
    marked itself dirty from a pristine checkout: the workflows write
    `baseline-prompts/` and `.ci/` into the working tree before the run, so the
    marker fired on 100% of runs. A signal that always fires carries no
    information, which is the same argument `policy.py` makes for not warning
    on a dirty tree at all.

    The cost of the narrowing is real and worth stating: a new *untracked*
    source file that the run imports would not register here. That is a
    narrower hole than the one it replaces - an unreadable marker - and it is
    the convention every other tool in this space uses.

    Returns None outside a checkout or without git, which is a legitimate state
    (a container run from a tarball) rather than an error.
    """
    git = which("git")
    if git is None:
        return None
    cwd = root if root is not None else Path.cwd()

    def run(*args: str) -> str | None:
        try:
            # Fixed argv, absolute binary, no shell: nothing here is
            # user-supplied, so S603's injection concern does not apply.
            completed = subprocess.run(  # noqa: S603
                [git, *args],
                cwd=cwd,
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if completed.returncode != 0:
            return None
        return completed.stdout.strip()

    sha = run("rev-parse", "HEAD")
    if not sha:
        return None
    # --untracked-files=no: see the docstring. Tracked modifications only.
    dirty = run("status", "--porcelain", "--untracked-files=no")
    return f"{sha}-dirty" if dirty else sha


def dataset_hash(examples: Sequence[GoldenExample]) -> str:
    """Hash of the exact set of cases evaluated, not of the file on disk.

    Two runs are comparable only if they were scored against the same cases, so
    what gets recorded is the content of the cases that actually ran. A run
    limited to the dev split therefore has a different hash from a full-dataset
    run, which is correct: those two numbers were never comparable.
    """
    ordered = sorted(examples, key=lambda example: example.id)
    payload = "\n".join(example.to_json_line() for example in ordered)
    return hashlib.sha256(f"dataset/v1\n{payload}".encode()).hexdigest()


# --- records ----------------------------------------------------------------


@dataclass(frozen=True)
class RunRecord:
    """One row of `runs`: everything needed to say what produced these scores."""

    run_id: str
    started_at: str
    finished_at: str | None
    status: str
    prompt_id: str
    prompt_hash: str
    model_snapshot: str
    judge_snapshot: str | None
    dataset_hash: str
    git_sha: str | None
    samples: int
    # The rubric is half of what a tier-2 score means. Recording the snapshot
    # without it would leave a stored judged score unattributable: per
    # CLAUDE.md a rubric edit invalidates tier-2 history exactly like a model
    # swap, and a reader cannot see that happen without this column.
    rubric_hash: str | None = None
    kind: str | None = KIND_EVAL
    schema_version: int = SCHEMA_VERSION
    note: str | None = None


@dataclass(frozen=True)
class ResultRow:
    """One grader's verdict on one sample of one example."""

    run_id: str
    example_id: str
    sample_index: int
    grader_name: str
    score: float
    passed: bool
    reason: str | None
    raw_output: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    cached: bool
    created_at: str


@dataclass(frozen=True)
class GraderAggregate:
    """Per-grader numbers, recomputed from rows on every read.

    Deliberately unlabelled by tier: this module does not know what a grader
    means. Whether a number belongs to tier 1 or tier 2, and whether it gates a
    build or is merely recorded, comes from the grader registry at display
    time. Mixing those two concerns here is how a latency figure ends up
    averaged into a quality score.
    """

    grader_name: str
    n: int
    mean_score: float
    passed: int
    pass_rate: float
    p50: float
    p95: float
    min_score: float
    max_score: float


@dataclass(frozen=True)
class RunTotals:
    """Run-level counts that are facts about the run, not quality scores."""

    examples: int
    samples: int
    calls: int
    cache_hits: int
    cost_usd: float
    uncached_cost_usd: float
    total_prompt_tokens: int
    total_completion_tokens: int

    @property
    def cache_hit_rate(self) -> float:
        return self.cache_hits / self.calls if self.calls else 0.0


def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    """Nearest-rank percentile. No interpolation, so the result is a real observation."""
    if not sorted_values:
        return 0.0
    index = min(len(sorted_values) - 1, max(0, round(fraction * (len(sorted_values) - 1))))
    return sorted_values[index]


# --- the store --------------------------------------------------------------


class Store:
    """A SQLite-backed run log.

    Writes are committed per call rather than batched into one transaction for
    the whole run. A run that dies halfway - a budget abort, a Ctrl-C, a crash -
    must leave the rows it already produced on disk: those rows are the
    expensive part, and re-running to recover them costs real money.
    """

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection

    # --- lifecycle ---

    @property
    def connection(self) -> sqlite3.Connection:
        return self._connection

    def close(self) -> None:
        self._connection.close()

    # --- runs ---

    def start_run(self, record: RunRecord) -> None:
        self._connection.execute(
            """
            INSERT INTO runs (run_id, started_at, finished_at, status, prompt_id, prompt_hash,
                              model_snapshot, judge_snapshot, rubric_hash, dataset_hash,
                              git_sha, samples, schema_version, kind, note)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.run_id,
                record.started_at,
                record.finished_at,
                record.status,
                record.prompt_id,
                record.prompt_hash,
                record.model_snapshot,
                record.judge_snapshot,
                record.rubric_hash,
                record.dataset_hash,
                record.git_sha,
                record.samples,
                record.schema_version,
                record.kind,
                record.note,
            ),
        )
        self._connection.commit()

    def finish_run(self, run_id: str, status: str, note: str | None = None) -> None:
        self._connection.execute(
            "UPDATE runs SET status = ?, finished_at = ?, note = ? WHERE run_id = ?",
            (status, utc_now_iso(), note, run_id),
        )
        self._connection.commit()

    def fetch_run(self, run_id: str) -> RunRecord | None:
        row = self._connection.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return _run_from_row(row) if row is not None else None

    def list_runs(self, limit: int = 20) -> tuple[RunRecord, ...]:
        rows = self._connection.execute(
            "SELECT * FROM runs ORDER BY started_at DESC, run_id DESC LIMIT ?", (limit,)
        ).fetchall()
        return tuple(_run_from_row(row) for row in rows)

    def latest_complete_run(
        self,
        prompt_hash: str,
        model_snapshot: str,
        *,
        dataset_hash: str | None = None,
        kind: str = KIND_EVAL,
    ) -> RunRecord | None:
        """The most recent run usable as a baseline for this prompt and model.

        Three filters, each closing a way a comparison could be quietly wrong:

        - **status** must be `complete`. A partial run scored a subset of the
          cases, so a delta against it is partly a change of sample.
        - **kind** must match exactly, so a calibration repeat is excluded -
          it is a deliberate duplicate made to measure the instrument, and the
          most recent one is as likely as not to be the unluckiest run in the
          log. A legacy row whose kind is NULL is excluded too; see the note
          beside `KIND_EVAL` for why unknown intent is not assumed to be an
          eval.
        - **dataset_hash**, when given, must match. This is what keeps a
          `--limit 5` smoke run from serving as the baseline for a 96-case
          evaluation: both are `complete` and both are `eval`, and only the
          dataset hash says they measured different things. Callers that intend
          to compare against a different case set must say so by omitting it.
        """
        clauses = ["status = 'complete'", "prompt_hash = ?", "model_snapshot = ?", "kind = ?"]
        parameters: list[str] = [prompt_hash, model_snapshot, kind]
        if dataset_hash is not None:
            clauses.append("dataset_hash = ?")
            parameters.append(dataset_hash)
        row = self._connection.execute(
            f"SELECT * FROM runs WHERE {' AND '.join(clauses)} "  # noqa: S608 - fixed clauses
            f"ORDER BY started_at DESC, run_id DESC LIMIT 1",
            tuple(parameters),
        ).fetchone()
        return _run_from_row(row) if row is not None else None

    # --- results ---

    def record_results(self, rows: Iterable[ResultRow]) -> None:
        payload = [
            (
                row.run_id,
                row.example_id,
                row.sample_index,
                row.grader_name,
                row.score,
                int(row.passed),
                row.reason,
                row.raw_output,
                row.prompt_tokens,
                row.completion_tokens,
                row.latency_ms,
                int(row.cached),
                row.created_at,
            )
            for row in rows
        ]
        if not payload:
            return
        self._connection.executemany(
            """
            INSERT OR REPLACE INTO results
                (run_id, example_id, sample_index, grader_name, score, passed, reason,
                 raw_output, prompt_tokens, completion_tokens, latency_ms, cached, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            payload,
        )
        self._connection.commit()

    def fetch_results(self, run_id: str, grader_name: str | None = None) -> tuple[ResultRow, ...]:
        if grader_name is None:
            rows = self._connection.execute(
                "SELECT * FROM results WHERE run_id = ? ORDER BY example_id, sample_index,"
                " grader_name",
                (run_id,),
            ).fetchall()
        else:
            rows = self._connection.execute(
                "SELECT * FROM results WHERE run_id = ? AND grader_name = ?"
                " ORDER BY example_id, sample_index",
                (run_id, grader_name),
            ).fetchall()
        return tuple(_result_from_row(row) for row in rows)

    # --- aggregates, computed here and stored nowhere ---

    def grader_names(self, run_id: str) -> tuple[str, ...]:
        rows = self._connection.execute(
            "SELECT DISTINCT grader_name FROM results WHERE run_id = ? ORDER BY grader_name",
            (run_id,),
        ).fetchall()
        return tuple(str(row["grader_name"]) for row in rows)

    def aggregate_grader(self, run_id: str, grader_name: str) -> GraderAggregate:
        rows = self._connection.execute(
            "SELECT score, passed FROM results WHERE run_id = ? AND grader_name = ?",
            (run_id, grader_name),
        ).fetchall()
        scores = sorted(float(row["score"]) for row in rows)
        passed = sum(int(row["passed"]) for row in rows)
        count = len(scores)
        return GraderAggregate(
            grader_name=grader_name,
            n=count,
            mean_score=sum(scores) / count if count else 0.0,
            passed=passed,
            pass_rate=passed / count if count else 0.0,
            p50=_percentile(scores, 0.50),
            p95=_percentile(scores, 0.95),
            min_score=scores[0] if scores else 0.0,
            max_score=scores[-1] if scores else 0.0,
        )

    def aggregate(self, run_id: str) -> tuple[GraderAggregate, ...]:
        return tuple(self.aggregate_grader(run_id, name) for name in self.grader_names(run_id))

    def totals(
        self,
        run_id: str,
        *,
        cost_grader: str = "cost_usd",
        call_grader: str = "parse_valid",
    ) -> RunTotals:
        """Counts and spend for one run.

        Cost comes from the `cost_usd` grader's own rows rather than being
        recomputed, so the number here and the number in the per-example rows
        cannot disagree. `cost_usd` is the cold cost: what this eval costs to
        produce from scratch.

        `uncached_cost_usd` sums only the rows whose unit reached the provider.
        It is a row-derived cross-check and is deliberately not named as this
        run's spend: it attributes a unit's whole cold cost to whichever side
        of the cache the unit fell on, so a unit that replayed one call and
        paid for the other is counted at full price. The authoritative figure
        is `RunSummary.spent_usd`, which the budget guard accumulates call by
        call.
        """
        row = self._connection.execute(
            """
            SELECT COUNT(DISTINCT example_id) AS examples,
                   COUNT(DISTINCT sample_index) AS samples
            FROM results WHERE run_id = ?
            """,
            (run_id,),
        ).fetchone()

        calls_row = self._connection.execute(
            """
            SELECT COUNT(*) AS calls,
                   COALESCE(SUM(cached), 0) AS cache_hits,
                   COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                   COALESCE(SUM(completion_tokens), 0) AS completion_tokens
            FROM results WHERE run_id = ? AND grader_name = ?
            """,
            (run_id, call_grader),
        ).fetchone()

        cost_row = self._connection.execute(
            """
            SELECT COALESCE(SUM(score), 0.0) AS cost,
                   COALESCE(SUM(CASE WHEN cached = 0 THEN score ELSE 0.0 END), 0.0) AS uncached
            FROM results WHERE run_id = ? AND grader_name = ?
            """,
            (run_id, cost_grader),
        ).fetchone()

        return RunTotals(
            examples=int(row["examples"] or 0),
            samples=int(row["samples"] or 0),
            calls=int(calls_row["calls"] or 0),
            cache_hits=int(calls_row["cache_hits"] or 0),
            cost_usd=float(cost_row["cost"] or 0.0),
            uncached_cost_usd=float(cost_row["uncached"] or 0.0),
            total_prompt_tokens=int(calls_row["prompt_tokens"] or 0),
            total_completion_tokens=int(calls_row["completion_tokens"] or 0),
        )

    # --- cache ---

    def cache_get(self, cache_key: str) -> ClassificationResult | None:
        row = self._connection.execute(
            "SELECT result_json FROM cache WHERE cache_key = ?", (cache_key,)
        ).fetchone()
        if row is None:
            return None
        return ClassificationResult.model_validate_json(str(row["result_json"]))

    def cache_put(
        self,
        cache_key: str,
        result: ClassificationResult,
        *,
        prompt_hash: str,
        sample_index: int,
    ) -> None:
        self._connection.execute(
            """
            INSERT OR REPLACE INTO cache
                (cache_key, model_snapshot, prompt_hash, example_id, sample_index,
                 result_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cache_key,
                result.model_snapshot,
                prompt_hash,
                result.email_id,
                sample_index,
                result.model_dump_json(),
                utc_now_iso(),
            ),
        )
        self._connection.commit()

    def cache_size(self) -> int:
        row = self._connection.execute("SELECT COUNT(*) AS n FROM cache").fetchone()
        return int(row["n"] or 0)

    def judge_cache_get(self, cache_key: str) -> JudgeOutcome | None:
        row = self._connection.execute(
            "SELECT outcome_json FROM judge_cache WHERE cache_key = ?", (cache_key,)
        ).fetchone()
        if row is None:
            return None
        return JudgeOutcome.from_json(str(row["outcome_json"]))

    def judge_cache_put(self, cache_key: str, outcome: JudgeOutcome, *, example_id: str) -> None:
        """Store one verdict.

        Only successful verdicts reach here, and that asymmetry with the
        classification cache is deliberate. A failed classification is a
        measurement of the feature, so caching it keeps the number stable. A
        failed judge call is infrastructure noise on the grading side; caching
        it would freeze a provider hiccup into every future run of this case.
        """
        self._connection.execute(
            """
            INSERT OR REPLACE INTO judge_cache
                (cache_key, judge_snapshot, rubric_hash, example_id, outcome_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                cache_key,
                outcome.model_snapshot,
                outcome.rubric_hash,
                example_id,
                outcome.to_json(),
                utc_now_iso(),
            ),
        )
        self._connection.commit()

    def judge_cache_size(self) -> int:
        row = self._connection.execute("SELECT COUNT(*) AS n FROM judge_cache").fetchone()
        return int(row["n"] or 0)


def _optional_column(row: sqlite3.Row, name: str) -> str | None:
    """Read a column that an older database file may not have.

    Rows written before a column existed are still readable, which is what
    keeps an additive schema change from forcing a reader to throw away runs
    that cost real money to produce.
    """
    try:
        value = row[name]
    except (IndexError, KeyError):
        return None
    return str(value) if value is not None else None


def _run_from_row(row: sqlite3.Row) -> RunRecord:
    return RunRecord(
        run_id=str(row["run_id"]),
        started_at=str(row["started_at"]),
        finished_at=row["finished_at"],
        status=str(row["status"]),
        prompt_id=str(row["prompt_id"]),
        prompt_hash=str(row["prompt_hash"]),
        model_snapshot=str(row["model_snapshot"]),
        judge_snapshot=row["judge_snapshot"],
        rubric_hash=_optional_column(row, "rubric_hash"),
        dataset_hash=str(row["dataset_hash"]),
        git_sha=row["git_sha"],
        samples=int(row["samples"]),
        schema_version=int(row["schema_version"]),
        kind=_optional_column(row, "kind"),
        note=row["note"],
    )


def _result_from_row(row: sqlite3.Row) -> ResultRow:
    return ResultRow(
        run_id=str(row["run_id"]),
        example_id=str(row["example_id"]),
        sample_index=int(row["sample_index"]),
        grader_name=str(row["grader_name"]),
        score=float(row["score"]),
        passed=bool(row["passed"]),
        reason=row["reason"],
        raw_output=str(row["raw_output"]),
        prompt_tokens=int(row["prompt_tokens"]),
        completion_tokens=int(row["completion_tokens"]),
        latency_ms=float(row["latency_ms"]),
        cached=bool(row["cached"]),
        created_at=str(row["created_at"]),
    )


def connect(path: Path | None = None) -> Store:
    """Open (and if needed create) the run database.

    `:memory:` is passed through for tests, which is why this takes a path
    rather than always resolving the default.
    """
    target = path if path is not None else default_db_path()
    if str(target) != ":memory:":
        target.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(target))
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.executescript(_SCHEMA)
    _add_missing_columns(connection)
    connection.commit()
    return Store(connection)


# Columns added after the first version of the schema. Additive only: an
# existing file gains the column with NULLs for old rows, which is honest -
# those runs really did not record it - and nothing already on disk is
# rewritten or dropped.
_ADDED_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("runs", "rubric_hash", "TEXT"),
    ("runs", "kind", "TEXT"),
)


def _add_missing_columns(connection: sqlite3.Connection) -> None:
    for table, column, column_type in _ADDED_COLUMNS:
        existing = {str(row["name"]) for row in connection.execute(f"PRAGMA table_info({table})")}
        if column not in existing:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {column_type}")


@contextmanager
def open_store(path: Path | None = None) -> Iterator[Store]:
    store = connect(path)
    with closing(store.connection):
        yield store


def dumps_compact(payload: object) -> str:
    """Canonical JSON for anything stashed in a text column."""
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
