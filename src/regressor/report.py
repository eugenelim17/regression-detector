"""The published report: one self-contained HTML page a reviewer can open.

This is the rendering meant for somebody who was not watching the build. The
terminal view assumes a person who just typed a command, the pull request
comment assumes the diff is on screen, the Slack message assumes an
interruption. This assumes nothing, which is why it carries the metadata and
the calibration as well as the result.

Three decisions shape it.

**The calibration panel goes above the results.** The reliability of the
instrument is the headline, not the pass rate. A page that led with "87.5%"
would invite a reader to compare it with some other project's 91% and conclude
something, when the only honest reading of a pass rate here is against this
dataset's own noise floor, its own minimum detectable effect, and a judge whose
agreement with a human is 0.573. Those four numbers decide what every figure
below them is allowed to mean, so they are read first.

**Nothing is fetched.** No CDN, no external stylesheet, no font, no script,
and the trend chart is inline SVG rather than a charting library. The page is
opened from a filesystem or from a static host long after the build, and a
dependency on the network would make it render differently, or not at all, in
exactly the situation it exists for.

**It renders the same document everything else does**, so the page, the pull
request comment, the Slack message and the JSON cannot disagree about what
happened. The one exception is deliberate and is the reason `trend_series`
lives here: a trend over the last 30 runs is not derivable from the two runs a
comparison holds, so it has to be gathered from the run log. That gathering is
confined to one named function; everything else in this module is a pure
function of the document it is given.

The chart's shaded band is the measured noise floor, drawn around the
baseline's pass rate rather than around zero. A point inside the band is a run
that cannot be distinguished from the baseline by this instrument - which is
the whole question a reader of a trend line is asking, and a plain line would
invite them to read a 1-point wiggle as a decline.
"""

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from regressor.compare import GRADER_CATEGORY
from regressor.render import floor_note, judged, number, percent, points, pp, pp_magnitude
from regressor.runner import STATUS_COMPLETE
from regressor.store import KIND_EVAL, Store

TEMPLATE_DIR = Path(__file__).parent / "templates"
TEMPLATE_NAME = "report.html.j2"

# The conventional place a rendered page lands. Named for the format rather
# than for the word "report", because `calibration.REPORT_RELPATH` is already
# `reports/calibration.json` and two different files under one name is how a
# workflow ends up publishing the wrong one. `reports/` is gitignored except
# for calibration.json, so a rendered page is an artifact, not source.
HTML_REPORT_RELPATH = Path("reports") / "report.html"

# How many runs the trend looks back over.
TREND_RUNS = 30

# Below this many points, the line says more about how long this machine has
# been running evals than about the prompt - so the page says so rather than
# drawing a confident-looking two-point trend and leaving the reader to guess.
MIN_TREND_POINTS = 5

ROLE_BASELINE = "baseline"
ROLE_CANDIDATE = "candidate"
ROLE_HISTORY = "history"

# Chart geometry, in user units. The viewBox scales to the container, so these
# are proportions rather than pixels.
CHART_WIDTH = 760
CHART_HEIGHT = 240
MARGIN = {"left": 58, "right": 14, "top": 14, "bottom": 34}
Y_TICKS = 4


@dataclass(frozen=True)
class TrendPoint:
    """One run's pass rate, for the trend line."""

    run_id: str
    started_at: str
    prompt_id: str
    prompt_hash: str
    pass_rate: float
    n: int
    role: str


def trend_series(
    store: Store,
    *,
    grader: str = GRADER_CATEGORY,
    limit: int = TREND_RUNS,
    dataset_hash: str | None = None,
    baseline_run_id: str | None = None,
    candidate_run_id: str | None = None,
) -> tuple[TrendPoint, ...]:
    """The last `limit` comparable runs, oldest first.

    Three filters, each of which changes what the line means.

    Only `kind = 'eval'` runs. A noise-floor repeat is a deliberate duplicate
    of one configuration, so a trend that included them would be part picture
    of the prompt and part picture of the instrument, drawn as one line.

    Only completed runs. An aborted run graded a subset, so its pass rate is
    over different cases.

    Only runs over the same `dataset_hash`. A run of five cases and a run of
    ninety-six are different evaluations, and plotting them as consecutive
    points invites a reader to read the dataset changing as quality moving.
    """
    roles = {baseline_run_id: ROLE_BASELINE, candidate_run_id: ROLE_CANDIDATE}
    # Over-fetch, because the filters below reject rows and the limit is a
    # count of what survives them.
    records = [
        record
        for record in store.list_runs(limit=max(limit * 8, 100))
        if record.status == STATUS_COMPLETE
        and record.kind == KIND_EVAL
        and (dataset_hash is None or record.dataset_hash == dataset_hash)
    ]
    # `list_runs` is newest first; take the newest `limit`, then reverse so the
    # line reads left to right in time.
    chosen = list(reversed(records[:limit]))

    series: list[TrendPoint] = []
    for record in chosen:
        aggregate = store.aggregate_grader(record.run_id, grader)
        if aggregate.n == 0:
            continue
        series.append(
            TrendPoint(
                run_id=record.run_id,
                started_at=record.started_at,
                prompt_id=record.prompt_id,
                prompt_hash=record.prompt_hash,
                pass_rate=aggregate.pass_rate,
                n=aggregate.n,
                role=roles.get(record.run_id, ROLE_HISTORY),
            )
        )
    return tuple(series)


def trend_payload(
    series: Sequence[TrendPoint],
    *,
    grader: str = GRADER_CATEGORY,
    centre: float | None = None,
    half_width: float | None = None,
    limit: int = TREND_RUNS,
) -> dict[str, Any]:
    """The trend as part of the comparison document.

    `centre` is the baseline's pass rate and `half_width` the measured noise
    band - the same band `policy.py` derives and clamps BLOCK against, passed
    in rather than recomputed here so the chart and the gate cannot disagree
    about where the floor is.
    """
    return {
        "grader": grader,
        "unit": "pass-rate proportion",
        "limit": limit,
        "runs_plotted": len(series),
        "band": (
            None
            if centre is None or half_width is None
            else {
                "centre": centre,
                "half_width": half_width,
                "low": centre - half_width,
                "high": centre + half_width,
                "source": (
                    "the measured noise floor: max(observed span, z*sd*sqrt(2)), drawn around "
                    "the baseline's pass rate. A point inside this band is a run that cannot "
                    "be distinguished from the baseline by this instrument"
                ),
            }
        ),
        "underpowered": len(series) < MIN_TREND_POINTS,
        "note": (
            (
                f"only {len(series)} comparable run(s) are in this machine's run log, which is "
                f"fewer than the {MIN_TREND_POINTS} it takes for a line to say more about the "
                f"prompt than about how long this checkout has been evaluating. The log is "
                f"per-machine and gitignored"
            )
            if len(series) < MIN_TREND_POINTS
            else None
        ),
        "points": [
            {
                "run_id": point.run_id,
                "started_at": point.started_at,
                "prompt_id": point.prompt_id,
                "prompt_hash": point.prompt_hash,
                "pass_rate": point.pass_rate,
                "n": point.n,
                "role": point.role,
            }
            for point in series
        ],
    }


# --- chart geometry ---------------------------------------------------------
#
# Arithmetic, but presentation arithmetic: it turns pass rates into
# coordinates and computes nothing a reader could quote. It is a pure function
# of the payload above, and it is here rather than in the template because
# coordinate projection written in Jinja is unreadable and untestable.


def _axis_range(payload: Mapping[str, Any]) -> tuple[float, float]:
    """The y-range to draw, padded, including the whole band.

    Auto-scaled on purpose. A fixed 0-100% axis would flatten a 2-point noise
    band and a 4-point regression into the same invisible wobble, which is the
    one thing this chart exists to tell apart.
    """
    values = [float(point["pass_rate"]) for point in payload["points"]]
    band = payload.get("band")
    if band:
        values += [float(band["low"]), float(band["high"])]
    if not values:
        return 0.0, 1.0
    low, high = min(values), max(values)
    spread = high - low
    if spread <= 0:
        # Every run scored the same and the band is zero. Open a window around
        # the value so the line is visible rather than drawn on the axis.
        spread = max(abs(high), 0.01) * 0.1
    pad = spread * 0.25
    return max(0.0, low - pad), min(1.0, high + pad)


def chart_geometry(payload: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """SVG coordinates for the trend, or None when there is nothing to draw."""
    if not payload or not payload.get("points"):
        return None
    series = list(payload["points"])
    low, high = _axis_range(payload)
    span = high - low or 1.0

    plot_left = MARGIN["left"]
    plot_right = CHART_WIDTH - MARGIN["right"]
    plot_top = MARGIN["top"]
    plot_bottom = CHART_HEIGHT - MARGIN["bottom"]

    def y_of(value: float) -> float:
        return plot_bottom - ((value - low) / span) * (plot_bottom - plot_top)

    def x_of(index: int) -> float:
        if len(series) == 1:
            return (plot_left + plot_right) / 2
        step = (plot_right - plot_left) / (len(series) - 1)
        return plot_left + index * step

    placed = [
        {
            "x": round(x_of(index), 2),
            "y": round(y_of(float(point["pass_rate"])), 2),
            "run_id": point["run_id"],
            "prompt_id": point["prompt_id"],
            "pass_rate": point["pass_rate"],
            "started_at": point["started_at"],
            "role": point["role"],
            "n": point["n"],
        }
        for index, point in enumerate(series)
    ]

    band = payload.get("band")
    band_box = None
    if band:
        top = y_of(min(float(band["high"]), high))
        bottom = y_of(max(float(band["low"]), low))
        band_box = {
            "x": plot_left,
            "y": round(top, 2),
            "width": plot_right - plot_left,
            "height": round(max(bottom - top, 1.0), 2),
            "centre_y": round(y_of(float(band["centre"])), 2),
        }

    return {
        "width": CHART_WIDTH,
        "height": CHART_HEIGHT,
        "plot": {"left": plot_left, "right": plot_right, "top": plot_top, "bottom": plot_bottom},
        "band": band_box,
        "points": placed,
        "polyline": " ".join(f"{item['x']},{item['y']}" for item in placed),
        "y_ticks": [
            {
                "y": round(y_of(low + (span * index / Y_TICKS)), 2),
                "label": percent(low + (span * index / Y_TICKS)),
            }
            for index in range(Y_TICKS + 1)
        ],
        "x_ticks": _x_ticks(placed),
    }


def _x_ticks(placed: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """First, middle and last dates only.

    Thirty run ids along an axis is thirty unreadable labels; the point of the
    axis here is "this is ordered in time", and each point carries its own run
    id in its tooltip.
    """
    if not placed:
        return []
    indices = sorted({0, len(placed) // 2, len(placed) - 1})
    return [
        {"x": placed[index]["x"], "label": str(placed[index]["started_at"])[:10]}
        for index in indices
    ]


# --- rendering --------------------------------------------------------------


def _environment() -> Environment:
    return Environment(
        loader=FileSystemLoader(TEMPLATE_DIR),
        # Autoescaping is not a nicety here: summaries and email bodies are
        # arbitrary text, one of them is model output, and an unescaped tag
        # would break the page at best and inject into it at worst.
        # Unconditional rather than extension-driven: the template is named
        # `.html.j2`, which `select_autoescape` does not recognise by default,
        # and a silently-unescaped page is the failure this guards against.
        autoescape=True,
        # A missing key fails loudly rather than rendering as empty. A report
        # that silently dropped the verdict would still look like a report.
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )


def report_context(
    document: Mapping[str, Any], *, generated_at: str | None = None
) -> dict[str, Any]:
    """Fill in the sections an older document may not carry.

    CI writes the document to a file and this page may be rendered from one
    produced by an earlier version - a downloaded artifact, a replayed build.
    Defaulting here keeps `StrictUndefined` usable in the template, which is
    what makes a genuinely missing verdict an error instead of a blank.
    """
    # These two are not defaulted on purpose. A document without a verdict or
    # a comparison is not a comparison document, and rendering it as a page
    # with a blank badge would produce something that still looks like a
    # report. Everything below them is genuinely optional.
    verdict = document["verdict"]
    comparison = dict(document["comparison"] or {})
    # Defaults for the sections a document may legitimately lack - a
    # `--no-slices` comparison, an unjudged run, an artifact written by an
    # earlier version. Filling them here is what lets the template run under
    # `StrictUndefined`, so a *genuinely* missing verdict is an error rather
    # than a blank space on a page that still looks complete.
    comparison.setdefault("baseline", {})
    comparison.setdefault("candidate", {})
    comparison.setdefault("tier1", [])
    comparison.setdefault("tier2", None)
    comparison.setdefault("caveats", [])
    comparison.setdefault("flipped", [])
    return {
        "verdict": verdict,
        "reasons": list(document.get("reasons") or []),
        "noise_floor_held": list(document.get("noise_floor_held") or []),
        "policy": dict(document.get("policy") or {}),
        "comparison": comparison,
        "slices": document.get("slices"),
        "calibration": list(document.get("calibration") or []),
        "trend": document.get("trend"),
        "chart": chart_geometry(document.get("trend")),
        "flipped": list(comparison.get("flipped") or []),
        "generated_at": generated_at or datetime.now(UTC).isoformat(timespec="seconds"),
    }


def render_report(document: Mapping[str, Any], *, generated_at: str | None = None) -> str:
    """One self-contained HTML page for the given comparison document."""
    environment = _environment()
    environment.filters.update(
        {
            "percent": percent,
            "pp": pp,
            "pp_magnitude": pp_magnitude,
            "points": points,
            "number": number,
            "judged": judged,
            "floor_note": floor_note,
            "short": _short,
        }
    )
    template = environment.get_template(TEMPLATE_NAME)
    return template.render(**report_context(document, generated_at=generated_at)) + "\n"


def _short(value: object, length: int = 12) -> str:
    text = "—" if value is None else str(value)
    return text[:length]


def write_report(
    path: Path, document: Mapping[str, Any], *, generated_at: str | None = None
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(document, generated_at=generated_at), encoding="utf-8")
    return path


def load_document(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"expected a JSON object, got {type(payload).__name__}")
    return payload


def instruments_present(context: Iterable[Mapping[str, Any]]) -> int:
    return sum(1 for instrument in context if instrument.get("value") is not None)
