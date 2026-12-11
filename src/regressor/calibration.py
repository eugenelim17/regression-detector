"""Calibrating the instruments: the judge, the annotators, and the noise floor.

Every number this project reports comes out of a measuring device - a model, a
rubric, a person labelling cases - and none of those devices is accurate by
assumption. This module measures them, so that a later threshold can be
justified by something other than feel. CLAUDE.md requires exactly that for
tier 2, and the same logic applies to tier 1: a dataset that cannot see a
three-point change should not be used to make three-point claims.

Four measurements, each answering a question that the eval itself cannot:

- **the judge** against human labels, as quadratic-weighted kappa. Does the
  cheap grader agree with the expensive one?
- **the annotators** against each other. Is the ground truth itself stable?
- **the noise floor**, by running an unchanged config repeatedly. How much does
  a score move when nothing changed?
- **the minimum detectable effect**, from the above. What is the smallest real
  change this setup could notice?

Two design points worth stating.

**A human label is about one specific summary, not about a case.** Summaries
change when the prompt changes, and a label written against last month's
wording says nothing about this month's. Labels are therefore fingerprinted by
the exact text that was judged, and a label whose fingerprint is absent from
the run being calibrated is reported as stale rather than silently reused.

**An absent measurement is a state, not an error.** No human labels yet, or an
empty secondary annotation file, produces a section marked `unmeasured` with
the reason and the command that would fix it. Writing a zero there, or omitting
the section, would both read as a result.
"""

import hashlib
import json
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from regressor.contracts import CATEGORIES, PromptConfig
from regressor.dataset import ID_PATTERN, GoldenExample, load_examples, parse_id
from regressor.graders import REGISTRY
from regressor.judge import MAX_SCORE, MIN_SCORE
from regressor.runner import STATUS_COMPLETE, RunnerConfig, run_eval
from regressor.stats import (
    ALPHA,
    POWER,
    BootstrapMde,
    KappaInterval,
    KappaResult,
    McNemarMde,
    RepeatSummary,
    bootstrap_kappa_interval,
    cohen_kappa,
    mde_mcnemar,
    mde_paired_bootstrap,
    summarise_repeats,
)
from regressor.store import KIND_CALIBRATION, Store

_CALIBRATION_DIR_ENV = "REGRESSOR_CALIBRATION_DIR"
HUMAN_LABELS_FILENAME = "human_labels.jsonl"
REPORT_RELPATH = Path("reports") / "calibration.json"

REPORT_SCHEMA_VERSION = 1

SECTION_JUDGE = "judge"
SECTION_ANNOTATORS = "annotators"
# Agreement between two people scoring the same summaries, which is what says
# whether the judge's coefficient is low for a mediocre judge or low for a hard
# task. Without it, `judge` is a number with no scale to read it against.
SECTION_SUMMARY_ANNOTATORS = "summary_annotators"
SECTION_NOISE_FLOOR = "noise_floor"
SECTION_MDE = "mde"
SECTIONS = (
    SECTION_JUDGE,
    SECTION_ANNOTATORS,
    SECTION_SUMMARY_ANNOTATORS,
    SECTION_NOISE_FLOOR,
    SECTION_MDE,
)

# Cohen's kappa is defined between exactly two raters. Three people scoring the
# same summaries is a richer dataset than this measurement can take, so the pair
# is named rather than averaged - averaging pairwise kappas is a different
# statistic with a different interpretation.
RATERS_PER_KAPPA = 2

STATUS_MEASURED = "measured"
STATUS_UNMEASURED = "unmeasured"

# Two repeats give a spread; fewer than three make the standard deviation of
# that spread an anecdote rather than an estimate, so the report says so.
MIN_REPEATS = 2
REPEATS_FOR_A_CREDIBLE_SD = 3

SCORE_CATEGORIES: tuple[int, ...] = tuple(range(MIN_SCORE, MAX_SCORE + 1))

# The conventional bar for "this grader is usable". Treated as a point to
# report the interval against, never as an automatic decision: whether a
# sample can even distinguish being above it from being below it is the
# first thing worth knowing, and at these sample sizes it often cannot.
DECISION_KAPPA = 0.60


class CalibrationError(ValueError):
    """A calibration input is missing or cannot be trusted."""


# --- paths ------------------------------------------------------------------


def default_calibration_dir() -> Path:
    override = os.environ.get(_CALIBRATION_DIR_ENV)
    return Path(override) if override else Path.cwd() / "data" / "calibration"


def human_labels_path(calibration_dir: Path | None = None) -> Path:
    directory = calibration_dir if calibration_dir is not None else default_calibration_dir()
    return directory / HUMAN_LABELS_FILENAME


def default_report_path() -> Path:
    return Path.cwd() / REPORT_RELPATH


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def summary_fingerprint(summary: str) -> str:
    """Identity of one candidate summary.

    Whitespace-normalised so that a reformat does not invalidate a label, but
    otherwise exact: a reworded summary is a different thing to judge, and a
    label written against the old wording must not be counted as agreement
    with the new one.
    """
    return hashlib.sha256(" ".join(summary.split()).encode("utf-8")).hexdigest()


# --- human labels -----------------------------------------------------------


class HumanLabel(BaseModel):
    """One person's 1-5 score for one specific candidate summary.

    The candidate text is stored alongside the fingerprint, not just the hash.
    A calibration record whose inputs cannot be read back is not auditable, and
    the whole point of this file is to be the thing that checks the judge.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    example_id: str = Field(pattern=ID_PATTERN)
    summary_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    candidate_summary: str = Field(min_length=1)
    score: int = Field(ge=MIN_SCORE, le=MAX_SCORE)
    labeller_id: str = Field(min_length=1)
    labelled_at: str = Field(min_length=1)
    run_id: str | None = None
    # Which rubric the labeller read. The rubric defines the scale, so a score
    # given under one rubric is not a measurement on another - without this,
    # editing the rubric would silently turn old labels into disagreement.
    rubric_hash: str | None = None
    notes: str | None = None

    @model_validator(mode="after")
    def _check_fingerprint(self) -> Self:
        if summary_fingerprint(self.candidate_summary) != self.summary_sha256:
            raise ValueError(
                "summary_sha256 does not match candidate_summary: the label would be "
                "attributed to a summary that was never judged"
            )
        if self.notes is not None and not self.notes.strip():
            raise ValueError("notes is empty or whitespace only")
        return self

    @property
    def summary_key(self) -> tuple[str, str]:
        """Which summary this is an opinion about, irrespective of whose opinion it is."""
        return (self.example_id, self.summary_sha256)

    @property
    def label_key(self) -> tuple[str, str, str]:
        """One person's opinion of one summary - the thing there may only be one of.

        The dedup key carries the labeller, because two *people* scoring the same
        summary is the measurement, while one person scoring it twice is the
        double-count. Keyed on the summary alone, as it was, a second labeller
        could not record a single score: every summary already had one.
        """
        return (self.labeller_id, self.example_id, self.summary_sha256)

    def to_json_line(self) -> str:
        return json.dumps(self.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)


def load_human_labels(path: Path) -> tuple[HumanLabel, ...]:
    """Load the label file. A missing file means no labels yet, not an error."""
    if not path.exists():
        return ()
    labels: list[HumanLabel] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise CalibrationError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
        try:
            labels.append(HumanLabel.model_validate(record))
        except ValidationError as exc:
            raise CalibrationError(f"{path}:{line_no}: {exc}") from exc
    return tuple(labels)


def write_human_labels(path: Path, labels: Iterable[HumanLabel]) -> None:
    """Rewrite the file, sorted by case id then fingerprint, for reviewable diffs."""
    ordered = sorted(labels, key=lambda label: (parse_id(label.example_id), label.summary_sha256))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{label.to_json_line()}\n" for label in ordered), encoding="utf-8")


def append_human_label(path: Path, label: HumanLabel) -> None:
    """Add one label, refusing to let one person score one summary twice.

    A second label from the same person for the same (case, summary) would weight
    that item twice in the kappa, which quietly inflates agreement on whichever
    cases they happened to revisit. A second label from a *different* person is
    the opposite: it is the only way a human-human baseline can exist, so the
    refusal is keyed on the labeller too.
    """
    existing = load_human_labels(path)
    if any(other.label_key == label.label_key for other in existing):
        raise CalibrationError(
            f"{path}: {label.labeller_id} has already scored this exact summary "
            f"for {label.example_id}"
        )
    write_human_labels(path, [*existing, label])


# --- what the judge said ----------------------------------------------------


@dataclass(frozen=True)
class JudgedSummary:
    """One judged summary from a recorded run, as the labeller will see it."""

    run_id: str
    example_id: str
    sample_index: int
    candidate_summary: str
    summary_sha256: str
    judge_score: float
    judge_reason: str | None


def collect_judged_summaries(store: Store, run_id: str) -> tuple[JudgedSummary, ...]:
    """Every judged summary in one run, read back out of the per-example rows.

    The candidate text comes from the `raw_output` recorded on the row rather
    than from a re-run, which is what makes this work offline and keeps the
    labelling target identical to what the judge actually scored.
    """
    judged: list[JudgedSummary] = []
    for row in store.fetch_results(run_id, "summary_quality"):
        try:
            payload = json.loads(row.raw_output)
            summary = str(payload["summary"])
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise CalibrationError(
                f"{run_id}/{row.example_id}: recorded output is not a classification "
                f"payload with a summary: {exc}"
            ) from exc
        judged.append(
            JudgedSummary(
                run_id=run_id,
                example_id=row.example_id,
                sample_index=row.sample_index,
                candidate_summary=summary,
                summary_sha256=summary_fingerprint(summary),
                judge_score=row.score,
                judge_reason=row.reason,
            )
        )
    return tuple(judged)


def pending_for_labelling(
    judged: Sequence[JudgedSummary], labels: Sequence[HumanLabel], labeller: str
) -> tuple[JudgedSummary, ...]:
    """Judged summaries this labeller has not scored yet, in case order.

    Pending is per person, not global. Filtered on every label regardless of who
    wrote it - as it was - a second labeller would open the command and be told
    every summary was already done, which is precisely the sitting the
    human-human baseline needs.
    """
    done = {label.summary_key for label in labels if label.labeller_id == labeller}
    return tuple(
        item
        for item in sorted(
            judged, key=lambda entry: (parse_id(entry.example_id), entry.sample_index)
        )
        if (item.example_id, item.summary_sha256) not in done
    )


# --- section: the judge -----------------------------------------------------


def _interval_payload(interval: KappaInterval) -> dict[str, Any]:
    return {
        "n": interval.n,
        "low": interval.low,
        "high": interval.high,
        "confidence": interval.confidence,
        "resamples": interval.resamples,
        "undefined_resample_fraction": interval.undefined_fraction,
        "spans_decision_point": interval.spans(DECISION_KAPPA),
        "decision_point": DECISION_KAPPA,
        "note": interval.note,
    }


def _kappa_payload(result: KappaResult, interval: KappaInterval | None = None) -> dict[str, Any]:
    return {
        "n": result.n,
        "kappa": result.kappa,
        "kappa_ci": _interval_payload(interval) if interval is not None else None,
        "weighting": result.weighting,
        "interpretation": result.interpretation,
        "interpretation_scale": "Landis & Koch (1977) convention, not a decision threshold",
        "raw_agreement": result.raw_agreement,
        "within_one_point": result.within_one,
        "categories": list(result.categories),
        "confusion": [list(row) for row in result.confusion],
        "observed_disagreement": result.observed_disagreement,
        "expected_disagreement": result.expected_disagreement,
        "undefined_reason": result.undefined_reason,
    }


def labellers_in(labels: Sequence[HumanLabel]) -> tuple[str, ...]:
    """Everyone who has scored at least one summary, in a stable order."""
    return tuple(sorted({label.labeller_id for label in labels}))


def judge_section(
    judged: Sequence[JudgedSummary],
    labels: Sequence[HumanLabel],
    *,
    run_id: str,
    judge_snapshot: str | None,
    rubric_hash: str | None = None,
    labeller: str | None = None,
) -> dict[str, Any]:
    """Agreement between the judge and one human labeller, on matched summaries.

    Matched is the operative word. Only labels whose fingerprint appears in
    this run contribute; a label written against a summary this run did not
    produce is counted as stale and reported, because including it would
    compare the judge's opinion of one text with a human's opinion of another.

    One labeller, also operative. Once a second person has scored the same
    summaries, pooling both would enter those summaries twice and weight
    whichever ones happen to be double-labelled - so the caller names whose
    agreement this is, and the payload records it. The CLI refuses to guess.
    """
    if labeller is not None:
        labels = [label for label in labels if label.labeller_id == labeller]
    by_key = {(item.example_id, item.summary_sha256): item for item in judged}
    matched: list[tuple[int, int]] = []
    stale: list[str] = []
    other_rubric: list[str] = []
    for label in labels:
        item = by_key.get(label.summary_key)
        if item is None:
            stale.append(label.example_id)
            continue
        if (
            rubric_hash is not None
            and label.rubric_hash is not None
            and label.rubric_hash != rubric_hash
        ):
            # The label is a real human opinion, but it was formed against
            # different instructions. Counting it as agreement or disagreement
            # with this rubric would measure the rubric change, not the judge.
            other_rubric.append(label.example_id)
            continue
        matched.append((label.score, round(item.judge_score)))

    base: dict[str, Any] = {
        "measured_at": utc_now_iso(),
        "run_id": run_id,
        "judge_snapshot": judge_snapshot,
        "rubric_hash": rubric_hash,
        "judged_in_run": len(judged),
        "human_labels": len(labels),
        "matched": len(matched),
        "stale_labels": sorted(stale),
        "labels_under_a_different_rubric": sorted(other_rubric),
        # Whose opinion the coefficient is agreement with. Null only for the
        # single-labeller case this file started as.
        "labeller_id": labeller,
    }

    if not matched:
        base.update(
            {
                "status": STATUS_UNMEASURED,
                "reason": (
                    "no human label matches a summary in this run under this rubric"
                    if labels
                    else "no human labels have been written yet"
                ),
                "next_step": (
                    f"uv run regressor label --run {run_id} - scores {len(judged)} judged "
                    f"summaries one at a time, without showing the judge's score"
                ),
            }
        )
        return base

    human = [pair[0] for pair in matched]
    judge = [pair[1] for pair in matched]
    result = cohen_kappa(human, judge, SCORE_CATEGORIES, weighting="quadratic")
    interval = bootstrap_kappa_interval(human, judge, SCORE_CATEGORIES, weighting="quadratic")

    differences = [pair[1] - pair[0] for pair in matched]
    base.update(
        {
            "status": STATUS_MEASURED,
            "agreement": _kappa_payload(result, interval),
            "mean_judge_minus_human": sum(differences) / len(differences),
            "judge_higher": sum(1 for value in differences if value > 0),
            "judge_lower": sum(1 for value in differences if value < 0),
            "exact": sum(1 for value in differences if value == 0),
            "note": (
                "a consistent sign in mean_judge_minus_human is a rubric problem - the judge "
                "reads the scale differently from the labeller - while a symmetric scatter is "
                "noise. The two have different fixes and the coefficient alone cannot tell "
                "them apart, which is why the confusion matrix is recorded."
            ),
        }
    )
    return base


# --- section: the annotators ------------------------------------------------


def annotator_section(
    primary: Sequence[GoldenExample],
    secondary: Sequence[GoldenExample],
) -> dict[str, Any]:
    """Inter-annotator agreement on the overlapping cases.

    Unweighted, because the categories are nominal: routing a billing email to
    `technical` is not "closer" than routing it to `general`, and a weighted
    kappa would invent an ordering the enum does not have.

    This number bounds everything else. A model cannot be shown to be more
    accurate than the ground truth is reproducible, so a tier-1 score near the
    annotator agreement ceiling is measuring the labels, not the model.
    """
    by_id = {example.id: example for example in primary}
    pairs: list[tuple[str, str]] = []
    orphans: list[str] = []
    for example in secondary:
        match = by_id.get(example.id)
        if match is None:
            orphans.append(example.id)
            continue
        pairs.append((match.expected_category, example.expected_category))

    base: dict[str, Any] = {
        "measured_at": utc_now_iso(),
        "primary_cases": len(primary),
        "secondary_cases": len(secondary),
        "overlap": len(pairs),
        "secondary_without_primary": sorted(orphans),
    }

    if not pairs:
        base.update(
            {
                "status": STATUS_UNMEASURED,
                "reason": (
                    "the secondary annotation file is empty, so inter-annotator agreement "
                    "has never been measured"
                ),
                "consequence": (
                    "every tier-1 figure in this project rests on one annotator's judgement, "
                    "and its reproducibility is unknown. The README lists this as an accepted "
                    "limitation."
                ),
                "next_step": "uv run regressor dataset add --secondary",
            }
        )
        return base

    primary_labels = [pair[0] for pair in pairs]
    secondary_labels = [pair[1] for pair in pairs]
    result = cohen_kappa(primary_labels, secondary_labels, CATEGORIES, weighting="unweighted")
    interval = bootstrap_kappa_interval(
        primary_labels, secondary_labels, CATEGORIES, weighting="unweighted"
    )
    base.update({"status": STATUS_MEASURED, "agreement": _kappa_payload(result, interval)})
    return base


# --- section: two humans on one summary -------------------------------------


_NEXT_STEP_SUMMARIES = (
    "uv run regressor label --labeller <second person> - scores the same summaries "
    "blind, then uv run regressor calibrate summaries"
)


def summary_annotator_section(
    labels: Sequence[HumanLabel],
    *,
    labellers: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Agreement between two people scoring the same summaries, 1-5.

    This is the missing scale for the judge coefficient. A judge at 0.573 is a
    different finding depending on whether two humans on the same task reach 0.9
    or 0.6: the first says the judge is the weak link, the second says summary
    quality is this rubric's irreducibly fuzzy edge and the judge is near parity.
    Nothing else in the project can tell those apart.

    Quadratic weighting, matching `judge_section`, because the scores are ordinal
    - one point out is not the same mistake as four - and because a human-human
    figure computed under different weighting than the judge's is not a
    comparison at all, which is the only thing it is for.

    Pairs are formed on the exact summary text, not the case: two people must
    have scored the same string, under the same rubric, or the pair measures the
    rubric edit rather than the disagreement. A summary where only one side
    carries a rubric hash is kept - an unknown rubric is not evidence of a
    different one - while an outright mismatch is excluded and reported.
    """
    present = labellers_in(labels)
    base: dict[str, Any] = {
        "measured_at": utc_now_iso(),
        "labels": len(labels),
        "labellers_present": list(present),
        "weighting": "quadratic",
    }

    if labellers is None:
        if len(present) < RATERS_PER_KAPPA:
            base.update(
                {
                    "status": STATUS_UNMEASURED,
                    "reason": (
                        "only one person has scored summaries"
                        if present
                        else "no summary scores have been written yet"
                    ),
                    "consequence": (
                        "the judge's coefficient has no human baseline to be read against, "
                        "so it is unknown whether it sits below human parity or at it"
                    ),
                    "next_step": _NEXT_STEP_SUMMARIES,
                }
            )
            return base
        if len(present) > RATERS_PER_KAPPA:
            base.update(
                {
                    "status": STATUS_UNMEASURED,
                    "reason": (
                        f"{len(present)} people have scored summaries, so which pair this "
                        f"coefficient is between has to be stated rather than guessed"
                    ),
                    "next_step": (
                        "uv run regressor calibrate summaries --labellers "
                        f"{present[0]},{present[1]}"
                    ),
                }
            )
            return base
        labellers = (present[0], present[1])

    first, second = labellers
    base["labellers"] = [first, second]
    if first == second:
        base.update(
            {
                "status": STATUS_UNMEASURED,
                "reason": "a labeller cannot be compared against themselves",
                "next_step": _NEXT_STEP_SUMMARIES,
            }
        )
        return base

    by_labeller: dict[str, dict[tuple[str, str], HumanLabel]] = {first: {}, second: {}}
    for label in labels:
        if label.labeller_id in by_labeller:
            by_labeller[label.labeller_id][label.summary_key] = label

    pairs: list[tuple[int, int]] = []
    rubric_mismatch: list[str] = []
    for key, one in sorted(by_labeller[first].items(), key=lambda item: parse_id(item[0][0])):
        other = by_labeller[second].get(key)
        if other is None:
            continue
        if (
            one.rubric_hash is not None
            and other.rubric_hash is not None
            and one.rubric_hash != other.rubric_hash
        ):
            rubric_mismatch.append(one.example_id)
            continue
        pairs.append((one.score, other.score))

    base.update(
        {
            "labels_by_first": len(by_labeller[first]),
            "labels_by_second": len(by_labeller[second]),
            "overlap": len(pairs),
            "pairs_under_different_rubrics": sorted(rubric_mismatch),
        }
    )

    if not pairs:
        base.update(
            {
                "status": STATUS_UNMEASURED,
                "reason": (
                    f"{first} and {second} have both scored summaries, but never the same "
                    f"summary text under the same rubric"
                ),
                "consequence": (
                    "agreement can only be computed on summaries both people read, and the "
                    "pairing is on the exact text the judge scored"
                ),
                "next_step": _NEXT_STEP_SUMMARIES,
            }
        )
        return base

    left = [pair[0] for pair in pairs]
    right = [pair[1] for pair in pairs]
    result = cohen_kappa(left, right, SCORE_CATEGORIES, weighting="quadratic")
    interval = bootstrap_kappa_interval(left, right, SCORE_CATEGORIES, weighting="quadratic")
    base.update({"status": STATUS_MEASURED, "agreement": _kappa_payload(result, interval)})
    return base


# --- section: the noise floor -----------------------------------------------


def _repeat_payload(summary: RepeatSummary, unit: str) -> dict[str, Any]:
    return {
        "unit": unit,
        "repeats": summary.n,
        "values": list(summary.values),
        "mean": summary.mean,
        "sd": summary.sd,
        "p5": summary.p5,
        "p95": summary.p95,
        "min": summary.minimum,
        "max": summary.maximum,
        "span": summary.span,
    }


def noise_floor_section(
    *,
    run_ids: Sequence[str],
    per_grader: dict[str, list[float]],
    units: dict[str, str],
    cases: int,
    judged_cases: int,
    cached: bool,
) -> dict[str, Any]:
    """Spread of each aggregate across repeated runs of an unchanged config.

    `cached` is recorded because it decides whether the number means anything.
    Replayed responses are identical by construction, so a cached repeat
    measures nothing and would report a noise floor of exactly zero - the most
    dangerous possible answer, since it licenses arbitrarily small thresholds.
    """
    summaries = {name: summarise_repeats(values) for name, values in per_grader.items()}
    payload: dict[str, Any] = {
        "measured_at": utc_now_iso(),
        "status": STATUS_MEASURED if run_ids else STATUS_UNMEASURED,
        "repeats": len(run_ids),
        "run_ids": list(run_ids),
        "cases": cases,
        "judged_cases": judged_cases,
        "cache_bypassed": not cached,
        "graders": {
            name: _repeat_payload(summary, units.get(name, "ratio"))
            for name, summary in summaries.items()
        },
    }
    if cached:
        payload["warning"] = (
            "these repeats were served from cache, so they are identical by construction "
            "and the measured floor is meaningless. Re-run with the cache bypassed."
        )
    if len(run_ids) < REPEATS_FOR_A_CREDIBLE_SD:
        payload["caveat"] = (
            f"{len(run_ids)} repeat(s) is too few to estimate a standard deviation with "
            f"confidence; the 5th-95th band is effectively the observed range"
        )
    return payload


@dataclass(frozen=True)
class NoiseFloorMeasurement:
    """What repeated runs of an unchanged config produced."""

    run_ids: tuple[str, ...]
    per_grader: dict[str, list[float]]
    units: dict[str, str]
    cases: int
    judged_cases: int
    last_tier2_scores: tuple[float, ...]
    spent_usd: float
    aborted: tuple[str, ...]


def _aggregate_for_noise(store: Store, run_id: str) -> tuple[dict[str, float], tuple[float, ...]]:
    """One run's gated aggregates, each in the unit its grader declared.

    Tier 1 contributes a pass rate. Tier 2 contributes the mean judged score,
    not a pass rate, because `summary_quality` deliberately hard-codes no
    threshold - inventing one here to produce a comparable-looking percentage
    would be exactly the by-feel cutoff CLAUDE.md forbids.
    """
    aggregates: dict[str, float] = {}
    for grader in store.grader_names(run_id):
        entry = REGISTRY.get(grader)
        if entry is None or not entry.gated:
            continue
        summary = store.aggregate_grader(run_id, grader)
        if summary.n == 0:
            continue
        aggregates[grader] = summary.pass_rate if entry.tier == 1 else summary.mean_score
    scores = tuple(row.score for row in store.fetch_results(run_id, "summary_quality"))
    return aggregates, scores


def noise_grader_units() -> dict[str, str]:
    return {
        name: ("ratio" if entry.tier == 1 else entry.unit)
        for name, entry in REGISTRY.items()
        if entry.gated
    }


async def measure_noise_floor(
    examples: Sequence[GoldenExample],
    config: PromptConfig,
    *,
    store: Store,
    settings: RunnerConfig,
    repeats: int = 10,
    client: AsyncOpenAI | None = None,
    judge_client: AsyncOpenAI | None = None,
    on_repeat: Callable[[int, int, str], None] | None = None,
) -> NoiseFloorMeasurement:
    """Run the same config `repeats` times and collect each run's aggregates.

    The cache is forced off. A replayed response is identical by construction,
    so a cached repeat would measure nothing and report a noise floor of
    exactly zero - which would then license a threshold of any size at all.
    This is the one command in the project that is *supposed* to spend money on
    work it has already done.

    Repeats are sequential rather than concurrent. Running ten copies at once
    would multiply the load the `--concurrency` bound exists to cap, and the
    rate limiting that followed would land in the latency figures.
    """
    if repeats < MIN_REPEATS:
        raise CalibrationError(
            f"a noise floor needs at least {MIN_REPEATS} repeats to have a spread, got {repeats}"
        )

    # Two overrides, both load-bearing. The cache is forced off because a
    # replayed response is identical by construction. The kind is forced to
    # `calibration` because these runs are deliberate duplicates: the most
    # recent of them is as likely as not to be the unluckiest run in the log,
    # and a later comparison that adopted it as a baseline would measure the
    # instrument's worst moment rather than the prompt.
    uncached = dataclass_replace(settings, use_cache=False, kind=KIND_CALIBRATION)
    run_ids: list[str] = []
    aborted: list[str] = []
    per_grader: dict[str, list[float]] = {}
    last_scores: tuple[float, ...] = ()
    spent = 0.0

    for index in range(1, repeats + 1):
        summary = await run_eval(
            examples,
            config,
            store=store,
            settings=uncached,
            client=client,
            judge_client=judge_client,
        )
        spent += summary.spent_usd
        if summary.status != STATUS_COMPLETE:
            # A partial repeat scored a different subset, so pooling it with the
            # others would report spread that is really a change of sample.
            aborted.append(summary.run_id)
            if on_repeat is not None:
                on_repeat(index, repeats, summary.run_id)
            break

        run_ids.append(summary.run_id)
        aggregates, scores = _aggregate_for_noise(store, summary.run_id)
        for grader, value in aggregates.items():
            per_grader.setdefault(grader, []).append(value)
        if scores:
            last_scores = scores
        if on_repeat is not None:
            on_repeat(index, repeats, summary.run_id)

    return NoiseFloorMeasurement(
        run_ids=tuple(run_ids),
        per_grader=per_grader,
        units=noise_grader_units(),
        cases=len(examples),
        judged_cases=sum(1 for example in examples if example.reference_summary is not None),
        last_tier2_scores=last_scores,
        spent_usd=spent,
        aborted=tuple(aborted),
    )


# --- section: the minimum detectable effect ---------------------------------


def _mcnemar_payload(mde: McNemarMde) -> dict[str, Any]:
    return {
        "test": "exact McNemar on discordant pairs",
        "n": mde.n,
        "alpha": mde.alpha,
        "power": mde.power,
        "discordant_rate": mde.discordant_rate,
        "discordant_rate_source": mde.discordant_rate_source,
        "discordant_rate_caveat": (
            "an assumed rate describes what this dataset could detect against an "
            "unrelated system. Two revisions of one prompt fail on mostly the same "
            "cases, which caps the real effect lower - measure the rate from two runs "
            "and pass it with --discordant-rate"
            if mde.discordant_rate_source != "supplied"
            else None
        ),
        "mde_pass_rate_points": mde.effect_pass_rate_points,
        "mde_cases": mde.effect_cases,
        "min_flips_for_significance": mde.min_flips_for_significance,
        "note": mde.note,
    }


def _bootstrap_payload(mde: BootstrapMde) -> dict[str, Any]:
    return {
        "test": "paired bootstrap on the mean judged score",
        "n": mde.n,
        "alpha": mde.alpha,
        "power": mde.power,
        "case_sd": mde.case_sd,
        "case_se": mde.case_se,
        "judge_run_sd": mde.judge_run_sd,
        "paired_se": mde.paired_se,
        "mde_rubric_points": mde.effect_points,
        "assumptions": mde.correlation_assumption,
        "note": mde.note,
    }


def _absent_bootstrap_payload(reason: str) -> dict[str, Any]:
    """A tier-2 MDE that cannot be computed, in the same shape as one that can.

    Same keys with None values rather than an omitted section: a reader - or a
    later gate - should find `mde_rubric_points` and see that it is absent,
    not have to discover that the field it was looking for is missing.
    """
    return {
        "test": "paired bootstrap on the mean judged score",
        "n": 0,
        "alpha": None,
        "power": None,
        "case_sd": None,
        "case_se": None,
        "judge_run_sd": None,
        "paired_se": None,
        "mde_rubric_points": None,
        "assumptions": "not applicable",
        "note": reason,
    }


def mde_section(
    *,
    tier1_n: int,
    tier1_pass_rate: float,
    tier2_n: int,
    tier2_scores: Sequence[float] | None,
    judge_run_sd: float | None,
    discordant_rate: float | None = None,
    alpha: float = ALPHA,
    power: float = POWER,
    source_run_id: str | None = None,
) -> dict[str, Any]:
    """The smallest change each tier could actually detect.

    Reported per tier and never combined. The two tiers are measured by
    different tests on different scales - a pass-rate change in percentage
    points against a rubric-score change in points out of five - and a single
    "sensitivity" figure over both would be meaningless even before it hid
    which tier had gone blind.
    """
    tier1 = mde_mcnemar(
        tier1_n,
        pass_rate=tier1_pass_rate,
        discordant_rate=discordant_rate,
        alpha=alpha,
        power=power,
    )
    tier2_payload = (
        _bootstrap_payload(
            mde_paired_bootstrap(
                tier2_n,
                case_scores=tier2_scores,
                judge_run_sd=judge_run_sd,
                alpha=alpha,
                power=power,
            )
        )
        if tier2_n > 0
        else _absent_bootstrap_payload(
            "this run scored no judged cases, so tier 2 has no sensitivity to report. "
            "A run with --no-judge, or a dataset slice with no reference summaries, "
            "lands here."
        )
    )
    return {
        "measured_at": utc_now_iso(),
        "status": STATUS_MEASURED,
        "source_run_id": source_run_id,
        "alpha": alpha,
        "power": power,
        "tier1_category": {**_mcnemar_payload(tier1), "observed_pass_rate": tier1_pass_rate},
        "tier2_summary": tier2_payload,
        "note": (
            "the two tiers are reported separately and in their own units. A threshold set "
            "inside a tier's MDE cannot distinguish a real regression from the instrument."
        ),
    }


# --- the report file --------------------------------------------------------


def load_report(path: Path) -> dict[str, Any]:
    """Read the existing report, or start a fresh one."""
    if not path.exists():
        return {"schema_version": REPORT_SCHEMA_VERSION, "sections": {}}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CalibrationError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise CalibrationError(f"{path}: expected a JSON object, got {type(payload).__name__}")
    payload.setdefault("schema_version", REPORT_SCHEMA_VERSION)
    payload.setdefault("sections", {})
    return payload


def write_section(path: Path, name: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Merge one section into the report, leaving the others alone.

    Merging rather than overwriting is the point: the four measurements are
    made at different times and at different costs - the noise floor needs real
    calls, the judge needs a person - so a run of one command must not erase
    the result of another.
    """
    if name not in SECTIONS:
        raise CalibrationError(f"unknown calibration section {name!r}; expected one of {SECTIONS}")
    report = load_report(path)
    report["sections"][name] = payload
    report["generated_at"] = utc_now_iso()
    report["missing_sections"] = [
        section for section in SECTIONS if section not in report["sections"]
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def load_dataset_pair(
    primary_path: Path, secondary_path: Path
) -> tuple[tuple[GoldenExample, ...], tuple[GoldenExample, ...]]:
    return load_examples(primary_path), load_examples(secondary_path)


# --- noise-floor drift ------------------------------------------------------
#
# The committed noise floor is what every threshold is derived from, so it
# going stale is not a small problem: a floor measured months ago describes a
# provider's behaviour months ago, and the gate would keep deriving its
# thresholds from it while the real noise moved underneath. Nightly
# re-measurement exists to notice that.
#
# What this deliberately does not do is overwrite the committed record. A
# scheduled job that silently updated the floor would move every threshold
# without anyone reading a diff, which is the same ratchet that automatic
# promotion would be.


@dataclass(frozen=True)
class FloorDrift:
    """How a freshly measured floor compares with the committed one."""

    grader: str
    unit: str
    calibrated_mean: float | None
    calibrated_span: float | None
    calibrated_p5: float | None
    calibrated_p95: float | None
    fresh_mean: float
    fresh_span: float
    fresh_repeats: int
    # Both tests are measured comparisons rather than invented tolerances.
    mean_outside_band: bool
    span_wider: bool
    note: str | None = None

    @property
    def drifted(self) -> bool:
        return self.mean_outside_band or self.span_wider


def compare_noise_floor(
    report: Mapping[str, Any],
    *,
    per_grader: Mapping[str, Sequence[float]],
    units: Mapping[str, str],
) -> tuple[FloorDrift, ...]:
    """Measure a fresh floor against the committed one, per grader.

    Two signals, both derived from what was already recorded rather than from a
    tolerance somebody picked.

    The fresh **mean** is compared against the committed 5th-95th percentile
    band. That band is the committed measurement's own statement about where a
    repeat should land, so a mean outside it is the recorded calibration
    disagreeing with today's provider in its own terms.

    The fresh **span** is flagged whenever it exceeds the committed span at
    all, with no margin. A span is a minimum rather than an estimate: more
    repeats reach further into the tail, which this project measured directly
    when three repeats reported half the span ten did. A wider span is
    therefore new information about the floor every time, and the committed
    value was already the smaller of the two possible errors.
    """
    section = report.get("sections", {}).get(SECTION_NOISE_FLOOR)
    calibrated: Mapping[str, Any] = {}
    if isinstance(section, Mapping) and section.get("status") == STATUS_MEASURED:
        graders = section.get("graders")
        if isinstance(graders, Mapping):
            calibrated = graders

    drifts: list[FloorDrift] = []
    for grader, values in sorted(per_grader.items()):
        if len(values) < MIN_REPEATS:
            continue
        fresh = summarise_repeats(values)
        stored = calibrated.get(grader)
        stored = stored if isinstance(stored, Mapping) else {}

        def number(key: str, source: Mapping[str, Any] = stored) -> float | None:
            value = source.get(key)
            return float(value) if isinstance(value, int | float) else None

        p5, p95 = number("p5"), number("p95")
        stored_span = number("span")
        note: str | None = None
        if not stored:
            note = (
                f"no committed floor for {grader}, so there is nothing to drift from - "
                f"run `regressor calibrate noise-floor` and commit the result"
            )
        drifts.append(
            FloorDrift(
                grader=grader,
                unit=units.get(grader, "ratio"),
                calibrated_mean=number("mean"),
                calibrated_span=stored_span,
                calibrated_p5=p5,
                calibrated_p95=p95,
                fresh_mean=fresh.mean,
                fresh_span=fresh.maximum - fresh.minimum,
                fresh_repeats=len(values),
                mean_outside_band=(
                    p5 is not None and p95 is not None and not p5 <= fresh.mean <= p95
                ),
                span_wider=(
                    stored_span is not None and (fresh.maximum - fresh.minimum) > stored_span
                ),
                note=note,
            )
        )
    return tuple(drifts)


def drift_payload(drifts: Sequence[FloorDrift]) -> dict[str, Any]:
    return {
        "checked_at": utc_now_iso(),
        "drifted": any(drift.drifted for drift in drifts),
        "graders": [
            {
                "grader": drift.grader,
                "unit": drift.unit,
                "calibrated_mean": drift.calibrated_mean,
                "calibrated_span": drift.calibrated_span,
                "calibrated_p5": drift.calibrated_p5,
                "calibrated_p95": drift.calibrated_p95,
                "fresh_mean": drift.fresh_mean,
                "fresh_span": drift.fresh_span,
                "fresh_repeats": drift.fresh_repeats,
                "mean_outside_band": drift.mean_outside_band,
                "span_wider": drift.span_wider,
                "drifted": drift.drifted,
                "note": drift.note,
            }
            for drift in drifts
        ],
    }


# --- the calibration panel --------------------------------------------------
#
# A presentation-shaped view of the four instruments, for the report that leads
# with them. It lives here because this module owns the schema of
# `reports/calibration.json`, and a second reader of that file in the renderer
# would be a second place that has to learn what `unmeasured` means.
#
# Every field is optional and an absent one keeps its reason. That is the same
# rule the sections themselves follow: a measurement nobody has taken is not a
# zero, and a panel that rendered it as one would present an uncalibrated
# instrument as a perfectly precise one.


@dataclass(frozen=True)
class Instrument:
    """One measured property of the measuring apparatus."""

    key: str
    label: str
    value: float | None
    unit: str
    detail: str
    ci_low: float | None = None
    ci_high: float | None = None
    n: int | None = None
    measured_at: str | None = None
    unmeasured_reason: str | None = None
    next_step: str | None = None

    @property
    def measured(self) -> bool:
        return self.value is not None


def _section_status(report: Mapping[str, Any], name: str) -> tuple[Mapping[str, Any], bool]:
    section = report.get("sections", {}).get(name)
    if not isinstance(section, Mapping):
        return {}, False
    return section, section.get("status") == STATUS_MEASURED


def _absent(
    key: str, label: str, unit: str, section: Mapping[str, Any], command: str
) -> Instrument:
    return Instrument(
        key=key,
        label=label,
        value=None,
        unit=unit,
        detail="",
        unmeasured_reason=str(section.get("reason") or "never measured"),
        next_step=str(section.get("next_step") or command),
    )


def _kappa_instrument(
    *, key: str, label: str, name: str, report: Mapping[str, Any], command: str, detail: str
) -> Instrument:
    section, measured = _section_status(report, name)
    if not measured:
        return _absent(key, label, "kappa", section, command)
    agreement = section.get("agreement")
    agreement = agreement if isinstance(agreement, Mapping) else {}
    interval = agreement.get("kappa_ci")
    interval = interval if isinstance(interval, Mapping) else {}
    kappa = agreement.get("kappa")
    if not isinstance(kappa, int | float):
        # Measured, but undefined: two raters who both answered 5 to
        # everything have perfect raw agreement and no kappa at all. The
        # reason travels instead of a number.
        return Instrument(
            key=key,
            label=label,
            value=None,
            unit="kappa",
            detail=detail,
            n=int(agreement["n"]) if isinstance(agreement.get("n"), int) else None,
            measured_at=str(section.get("measured_at") or "") or None,
            unmeasured_reason=str(agreement.get("undefined_reason") or "kappa is undefined here"),
        )
    return Instrument(
        key=key,
        label=label,
        value=float(kappa),
        unit=f"{agreement.get('weighting', 'unweighted')} kappa",
        detail=detail,
        ci_low=_optional_float(interval.get("low")),
        ci_high=_optional_float(interval.get("high")),
        n=int(agreement["n"]) if isinstance(agreement.get("n"), int) else None,
        measured_at=str(section.get("measured_at") or "") or None,
    )


def _optional_float(value: Any) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def _floor_instrument(
    *, key: str, label: str, grader: str, unit: str, report: Mapping[str, Any]
) -> Instrument:
    section, measured = _section_status(report, SECTION_NOISE_FLOOR)
    if not measured:
        return _absent(
            key, label, unit, section, "uv run regressor calibrate noise-floor --prompt <id>"
        )
    graders = section.get("graders")
    payload = graders.get(grader) if isinstance(graders, Mapping) else None
    if not isinstance(payload, Mapping):
        return _absent(
            key, label, unit, section, "uv run regressor calibrate noise-floor --prompt <id>"
        )
    repeats = payload.get("repeats")
    return Instrument(
        key=key,
        label=label,
        value=_optional_float(payload.get("span")),
        unit=unit,
        detail=(
            f"observed span over {repeats} repeats of one unchanged prompt with the cache "
            f"off; sd {_optional_float(payload.get('sd')):.4f}"
            if _optional_float(payload.get("sd")) is not None
            else f"observed span over {repeats} repeats"
        ),
        n=int(repeats) if isinstance(repeats, int) else None,
        measured_at=str(section.get("measured_at") or "") or None,
    )


def _mde_instrument(
    *, key: str, label: str, tier_key: str, field: str, unit: str, report: Mapping[str, Any]
) -> Instrument:
    section, measured = _section_status(report, SECTION_MDE)
    if not measured:
        return _absent(key, label, unit, section, "uv run regressor calibrate mde")
    tier = section.get(tier_key)
    tier = tier if isinstance(tier, Mapping) else {}
    power = section.get("power")
    return Instrument(
        key=key,
        label=label,
        value=_optional_float(tier.get(field)),
        unit=unit,
        detail=(
            f"the smallest change detectable at {power:.0%} power by "
            f"{tier.get('test', 'this test')}, n={tier.get('n')}"
            if isinstance(power, int | float)
            else str(tier.get("test", ""))
        ),
        n=int(tier["n"]) if isinstance(tier.get("n"), int) else None,
        measured_at=str(section.get("measured_at") or "") or None,
    )


def calibration_panel(report: Mapping[str, Any]) -> tuple[Instrument, ...]:
    """The five instruments, in the order the report leads with them.

    Judge agreement first, because tier 2 cannot mean more than its judge
    does, and the human-human figure immediately after it, because that is the
    scale the judge's coefficient is read against and separating the two
    invites a reader to judge 0.573 against nothing. Then annotator agreement,
    which is the ceiling on every tier-1 number; then the two floors and the two
    MDEs, which are what any delta below has to be read against.
    """
    return (
        _kappa_instrument(
            key="judge_kappa",
            label="Judge vs. human",
            name=SECTION_JUDGE,
            report=report,
            command="uv run regressor label && uv run regressor calibrate judge",
            detail=(
                "quadratic-weighted, because the scores are ordinal and being one point out "
                "is not the same mistake as being four points out"
            ),
        ),
        _kappa_instrument(
            key="summary_annotator_kappa",
            label="Human vs. human (summaries)",
            name=SECTION_SUMMARY_ANNOTATORS,
            report=report,
            command=(
                "uv run regressor label --labeller <second person>, then "
                "uv run regressor calibrate summaries"
            ),
            detail=(
                "the scale the judge coefficient above is read against: it says whether that "
                "number is a mediocre judge or a hard task"
            ),
        ),
        _kappa_instrument(
            key="annotator_kappa",
            label="Annotator vs. annotator",
            name=SECTION_ANNOTATORS,
            report=report,
            command=(
                "uv run regressor dataset add --secondary, then "
                "uv run regressor calibrate annotators"
            ),
            detail="the ceiling on every tier-1 number: the model cannot be scored above it",
        ),
        _floor_instrument(
            key="tier1_floor",
            label="Tier-1 noise floor",
            grader="category_match",
            unit="pass-rate proportion",
            report=report,
        ),
        _floor_instrument(
            key="tier2_floor",
            label="Tier-2 noise floor",
            grader="summary_quality",
            unit="rubric points",
            report=report,
        ),
        _mde_instrument(
            key="tier1_mde",
            label="Tier-1 MDE",
            tier_key="tier1_category",
            field="mde_pass_rate_points",
            unit="pass-rate proportion",
            report=report,
        ),
        _mde_instrument(
            key="tier2_mde",
            label="Tier-2 MDE",
            tier_key="tier2_summary",
            field="mde_rubric_points",
            unit="rubric points",
            report=report,
        ),
    )


def panel_payload(instruments: Sequence[Instrument]) -> list[dict[str, Any]]:
    return [
        {
            "key": instrument.key,
            "label": instrument.label,
            "value": instrument.value,
            "unit": instrument.unit,
            "detail": instrument.detail,
            "ci_low": instrument.ci_low,
            "ci_high": instrument.ci_high,
            "n": instrument.n,
            "measured_at": instrument.measured_at,
            "unmeasured_reason": instrument.unmeasured_reason,
            "next_step": instrument.next_step,
        }
        for instrument in instruments
    ]
