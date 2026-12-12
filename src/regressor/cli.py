"""Command line tools for authoring the golden dataset and running the eval.

    uv run regressor dataset validate
    uv run regressor dataset add
    uv run regressor run --prompt v1_baseline

The `add` flow exists so that cases are entered against the schema rather than
hand-written into JSONL, where a mistyped field name or an unregistered slice
tag would only surface much later as an unexplained score movement.

`run` evaluates a prompt over the dataset and records every per-example row. It
is deliberately not a gate yet: it reports the two tiers and exits 0 on a
completed run whatever the scores say. Failing a build on a regression needs a
baseline to compare against, and comparing a score to a threshold picked by
feel is the thing CLAUDE.md rules out.

Two defaults in here are discipline rather than taste. `--split` is `dev`,
because the locked holdout answers exactly one question and only while it stays
unread. And tier 2 is on unless `--no-judge` is passed, because a tier-1-only
number is the cheap half of the signal and silently running only it would make
a judged regression invisible.
"""

import argparse
import asyncio
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.prompt import Confirm, Prompt
from rich.table import Table

from regressor import __version__
from regressor.alerts import (
    ACTION_DELIVERY_FAILED,
    ACTION_FIRED,
    ALERTS_RELPATH,
    DEFAULT_SUPPRESSION_HOURS,
    ENV_WEBHOOK,
    AlertDecision,
    AlertError,
    append_alert_record,
    decide_alert,
    decision_payload,
    default_alerts_path,
    load_alert_log,
    load_document,
    record_for,
    report_url,
    send_alert,
    slack_message,
    suppression_lines,
    webhook_from_env,
)
from regressor.baseline import (
    BASELINE_RELPATH,
    BaselineError,
    BaselinePointer,
    assert_promotable,
    default_baseline_path,
    git_user_name,
    load_pointer,
    promote,
    resolve_baseline,
)
from regressor.calibration import (
    RATERS_PER_KAPPA,
    REPORT_RELPATH,
    SCORE_CATEGORIES,
    SECTION_ANNOTATORS,
    SECTION_JUDGE,
    SECTION_MDE,
    SECTION_NOISE_FLOOR,
    SECTION_SUMMARY_ANNOTATORS,
    SECTIONS,
    STATUS_MEASURED,
    STATUS_UNMEASURED,
    CalibrationError,
    FloorDrift,
    HumanLabel,
    JudgedSummary,
    annotator_section,
    append_human_label,
    calibration_panel,
    collect_judged_summaries,
    compare_noise_floor,
    default_report_path,
    human_labels_path,
    judge_section,
    labellers_in,
    load_dataset_pair,
    load_human_labels,
    load_report,
    mde_section,
    measure_noise_floor,
    noise_floor_section,
    panel_payload,
    pending_for_labelling,
    summary_annotator_section,
    write_section,
)
from regressor.calibration import (
    utc_now_iso as calibration_now,
)
from regressor.classify import MissingCredentialsError
from regressor.compare import (
    CHANGE_BROKEN,
    CHANGE_FIXED,
    CHANGE_SCORE_DROP,
    CHANGE_SCORE_GAIN,
    GRADER_CATEGORY,
    Comparison,
    ComparisonError,
    OutputDiff,
    compare_runs,
    comparison_payload,
    flipped_outputs,
)
from regressor.contracts import CATEGORIES, Category, PromptConfig
from regressor.dataset import (
    DIFFICULTIES,
    PROVENANCES,
    SLICES,
    DatasetError,
    Difficulty,
    GoldenExample,
    Provenance,
    Slice,
    ValidationReport,
    append_example,
    dataset_path,
    load_examples,
    next_id,
    secondary_path,
    validate_file,
)
from regressor.graders import REGISTRY, GraderSpec
from regressor.judge import JudgeConfig
from regressor.policy import (
    POLICY_RELPATH,
    VERDICT_BLOCK,
    VERDICT_PASS,
    VERDICT_WARN,
    Decision,
    PolicyConfig,
    PolicyError,
    decide,
    load_policy,
    policy_payload,
    write_policy,
)
from regressor.pricing import PricingError
from regressor.prompts import PromptError, load_prompt_by_id
from regressor.render import markdown_diff
from regressor.report import (
    HTML_REPORT_RELPATH,
    TREND_RUNS,
    render_report,
    trend_payload,
    trend_series,
)
from regressor.runner import (
    DEFAULT_CONCURRENCY,
    STATUS_COMPLETE,
    RunnerConfig,
    RunnerError,
    RunSummary,
    estimate_run_cost_usd,
    run_eval,
)
from regressor.slices import SliceAnalysis, analyse_slices, slice_payload
from regressor.stats import ALPHA, FDR_ALPHA, MIN_SLICE_N, POWER
from regressor.store import (
    DEFAULT_DB_RELPATH,
    KIND_EVAL,
    GraderAggregate,
    RunRecord,
    Store,
    default_db_path,
    open_store,
)

console = Console()

# --- exit codes -------------------------------------------------------------
#
# A build has to be able to tell three outcomes apart, and a single non-zero
# code collapses them into one.
#
# `EXIT_REGRESSION` means the measurement succeeded and the answer was bad:
# quality dropped past a threshold derived from the measured noise floor. That
# is a finding, and the right response is to read the diff and fix the prompt.
#
# `EXIT_INFRASTRUCTURE` means the measurement itself did not happen. A 503, a
# timeout, a rejected key or an exhausted budget leaves cases ungraded, and a
# case with no response scores as a failure on every deterministic grader - so
# an outage arrives looking like a total quality collapse, which is the most
# alarming possible shape for a non-finding. Reported separately so CI can
# retry or page someone instead of blaming the last commit, and so that a
# provider's bad afternoon never gets recorded as a regression in this
# project's own history.
#
# The two must not share a code even though both are "the build failed",
# because the actions they call for have nothing in common.
EXIT_OK = 0
EXIT_REGRESSION = 1
# 2 is argparse's own usage error and is left to it.
EXIT_USAGE = 2
EXIT_INFRASTRUCTURE = 3
EXIT_INTERRUPTED = 130

_END_SENTINEL = "END"


# --- prompt helpers ---------------------------------------------------------


def _ask_multiline(label: str) -> str:
    """Read a multi-line value, terminated by a lone END or Ctrl-D.

    Email bodies are the reason this exists: they contain newlines, and a
    single-line prompt would quietly flatten the formatting that makes a case
    realistic in the first place.
    """
    console.print(
        f"[bold]{label}[/bold] [dim](finish with a line containing only "
        f"{_END_SENTINEL}, or Ctrl-D)[/dim]"
    )
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == _END_SENTINEL:
            break
        lines.append(line)
    return "\n".join(lines).strip()


def _ask_nonempty(label: str, default: str | None = None) -> str:
    while True:
        value = (
            Prompt.ask(f"[bold]{label}[/bold]", default=default)
            if default
            else Prompt.ask(f"[bold]{label}[/bold]")
        )
        if value and value.strip():
            return value.strip()
        console.print("[red]This field is required.[/red]")


def _ask_optional(label: str, hint: str) -> str | None:
    """Read a field that is allowed to be absent, distinguishing blank from empty.

    Returns None rather than "" so the stored row says the value was never
    supplied, which is a different claim from supplying an empty one.
    """
    value = Prompt.ask(f"[bold]{label}[/bold] [dim]({hint})[/dim]", default="")
    return value.strip() or None


def _ask_category_list(label: str, default: Category) -> list[Category]:
    """Ask for the full set of labels that count as correct."""
    while True:
        raw = Prompt.ask(
            f"[bold]{label}[/bold] [dim](comma separated, from {', '.join(CATEGORIES)})[/dim]",
            default=default,
        )
        names = [part.strip() for part in raw.split(",") if part.strip()]
        unknown = [name for name in names if name not in CATEGORIES]
        if unknown:
            console.print(f"[red]Not registered categories: {', '.join(unknown)}[/red]")
            continue
        if default not in names:
            console.print(
                f"[red]{default!r} is the expected category, so it must be included.[/red]"
            )
            continue
        return cast("list[Category]", names)


def _ask_slices() -> list[Slice]:
    while True:
        raw = Prompt.ask(
            f"[bold]slices[/bold] [dim](comma separated from "
            f"{', '.join(SLICES)}; blank for none)[/dim]",
            default="",
        )
        names = [part.strip() for part in raw.split(",") if part.strip()]
        unknown = [name for name in names if name not in SLICES]
        if unknown:
            console.print(f"[red]Not registered slice tags: {', '.join(unknown)}[/red]")
            continue
        if len(set(names)) != len(names):
            console.print("[red]Duplicate slice tags.[/red]")
            continue
        return cast("list[Slice]", names)


def _preview(example: GoldenExample) -> Panel:
    table = Table(show_header=False, box=None)
    table.add_column(style="bold", no_wrap=True)
    table.add_column(overflow="fold")
    table.add_row("id", example.id)
    table.add_row("subject", example.email_subject or "[dim](none)[/dim]")
    table.add_row("body", example.email_body)
    table.add_row("expected_category", example.expected_category)
    table.add_row("acceptable", ", ".join(example.acceptable_categories))
    table.add_row(
        "reference_summary",
        example.reference_summary or "[dim](none - tier 1 only)[/dim]",
    )
    table.add_row("difficulty", example.difficulty)
    table.add_row("slices", ", ".join(example.slices) or "[dim](none)[/dim]")
    table.add_row("provenance", example.provenance)
    table.add_row("split", example.split)
    table.add_row("notes", example.notes or "[dim](none)[/dim]")
    table.add_row("annotator_id", example.annotator_id)
    return Panel(table, title="about to append", border_style="cyan")


# --- add --------------------------------------------------------------------


def _ask_judgement_fields(annotator_default: str | None) -> dict[str, Any]:
    """The fields that represent a human's opinion about an email."""
    expected = cast(
        "Category",
        Prompt.ask("[bold]expected_category[/bold]", choices=list(CATEGORIES)),
    )
    acceptable = _ask_category_list("acceptable_categories", expected)
    reference_summary = _ask_optional(
        "reference_summary", "blank to skip - the case is then graded on category only"
    )
    difficulty = cast(
        "Difficulty",
        Prompt.ask("[bold]difficulty[/bold]", choices=list(DIFFICULTIES), default="medium"),
    )
    slices = _ask_slices()
    notes = _ask_optional("notes", "why this case exists - blank if there is nothing to say")
    annotator_id = _ask_nonempty("annotator_id", default=annotator_default)
    return {
        "expected_category": expected,
        "acceptable_categories": acceptable,
        "reference_summary": reference_summary,
        "difficulty": difficulty,
        "slices": slices,
        "notes": notes,
        "annotator_id": annotator_id,
    }


def _add_primary(data_dir: Path | None, annotator_default: str | None) -> int:
    path = dataset_path(data_dir)
    existing = load_examples(path)
    new_id = next_id(existing)

    console.rule(f"[bold]new golden example {new_id}[/bold]")
    console.print(f"[dim]{len(existing)} example(s) already in {path}[/dim]\n")

    subject = Prompt.ask("[bold]email_subject[/bold] [dim](blank for none)[/dim]", default="")
    body = _ask_multiline("email_body")
    if not body:
        console.print("[red]email_body cannot be empty. Nothing was written.[/red]")
        return 1

    provenance = cast(
        "Provenance",
        Prompt.ask("[bold]provenance[/bold]", choices=list(PROVENANCES), default="authored"),
    )

    record: dict[str, Any] = {
        "id": new_id,
        "email_subject": subject.strip() or None,
        "email_body": body,
        "provenance": provenance,
        **_ask_judgement_fields(annotator_default),
    }
    return _confirm_and_write(path, record)


def _add_secondary(data_dir: Path | None, annotator_default: str | None) -> int:
    """Record a second annotator's independent label for an existing email.

    Inter-annotator agreement only means something if both people labelled the
    same email, so the id is chosen from the primary dataset and the email text
    is copied from it rather than retyped. The primary annotator's category and
    summary are deliberately NOT shown: seeing them would anchor the second
    judgement and inflate the agreement number this file exists to measure.
    """
    primary = load_examples(dataset_path(data_dir))
    if not primary:
        console.print("[red]The primary dataset is empty - author a case there first.[/red]")
        return 1

    path = secondary_path(data_dir)
    done = {example.id for example in load_examples(path)}
    pending = [example for example in primary if example.id not in done]
    if not pending:
        console.print("[green]Every primary example already has a secondary annotation.[/green]")
        return 0

    target_id = Prompt.ask(
        f"[bold]which id to annotate[/bold] [dim]({len(pending)} pending)[/dim]",
        choices=[example.id for example in pending],
        default=pending[0].id,
        show_choices=False,
    )
    source = next(example for example in pending if example.id == target_id)

    console.rule(f"[bold]secondary annotation for {source.id}[/bold]")
    console.print(
        Panel(
            source.email_body,
            title=f"subject: {source.email_subject or '(none)'}",
            border_style="dim",
        )
    )
    console.print("[dim]The first annotator's label is hidden on purpose - judge it fresh.[/dim]\n")

    record: dict[str, Any] = {
        "id": source.id,
        "email_subject": source.email_subject,
        "email_body": source.email_body,
        "provenance": source.provenance,
        **_ask_judgement_fields(annotator_default),
    }
    return _confirm_and_write(path, record)


def _confirm_and_write(path: Path, record: dict[str, Any]) -> int:
    try:
        example = GoldenExample.model_validate(record)
    except ValueError as exc:
        console.print(f"[red]That does not validate, so nothing was written:[/red]\n{exc}")
        return 1

    console.print()
    console.print(_preview(example))
    if not Confirm.ask("append this to the dataset?", default=True):
        console.print("[yellow]Discarded. Nothing was written.[/yellow]")
        return 1

    try:
        append_example(path, example)
    except DatasetError as exc:
        console.print(f"[red]{exc}[/red]")
        return 1

    console.print(f"[green]Wrote {example.id} to {path}[/green]")
    return 0


# --- validate ---------------------------------------------------------------


def _counts_table(title: str, counts: dict[str, int], total: int) -> Table:
    table = Table(title=title, title_justify="left", header_style="bold")
    table.add_column("key")
    table.add_column("count", justify="right")
    table.add_column("share", justify="right")
    for key, value in counts.items():
        share = f"{(value / total * 100):.0f}%" if total else "-"
        style = "dim" if value == 0 else ""
        table.add_row(key, str(value), share, style=style)
    return table


def _print_report(report: ValidationReport) -> None:
    console.rule(f"[bold]{report.path}[/bold]")
    console.print(f"{report.total} example(s)\n")

    if report.total:
        console.print(_counts_table("per category", report.per_category, report.total))
        console.print()
        console.print(_counts_table("per slice", report.per_slice, report.total))
        console.print(f"[dim]{report.unsliced} example(s) carry no slice tag.[/dim]\n")
        console.print(_counts_table("per difficulty", report.per_difficulty, report.total))
        console.print()
        console.print(_counts_table("per annotator", report.per_annotator, report.total))
        console.print()
        console.print(_counts_table("per split", report.per_split, report.total))
        share = report.with_summary / report.total * 100
        console.print(
            f"[dim]{report.with_summary} example(s) carry a reference summary "
            f"({share:.0f}%) and are scored by tier 2.[/dim]"
        )
        console.print(
            f"[dim]{report.with_notes} example(s) carry a note explaining why "
            f"the case exists.[/dim]\n"
        )

    if report.errors:
        table = Table(title="errors", title_justify="left", header_style="bold red")
        table.add_column("problem", overflow="fold")
        for message in report.errors:
            table.add_row(message)
        console.print(table)
    else:
        console.print("[green]No problems found.[/green]")


def _validate(data_dir: Path | None, include_secondary: bool) -> int:
    primary_path = dataset_path(data_dir)
    if not primary_path.exists():
        console.print(f"[red]{primary_path} does not exist.[/red]")
        return 1

    report = validate_file(primary_path)
    _print_report(report)
    ok = report.ok

    secondary = secondary_path(data_dir)
    if include_secondary:
        console.print()
        if not secondary.exists():
            console.print(f"[yellow]{secondary} does not exist yet - skipping.[/yellow]")
        else:
            primary_ids = [example.id for example in load_examples(primary_path)]
            secondary_report = validate_file(secondary, known_ids=primary_ids)
            _print_report(secondary_report)
            ok = ok and secondary_report.ok

    console.print()
    if ok:
        console.print("[bold green]Dataset valid.[/bold green]")
        return 0
    console.print("[bold red]Dataset invalid.[/bold red]")
    return 1


# --- run --------------------------------------------------------------------

SPLIT_CHOICES = ("dev", "holdout", "all")

_UNIT_LABEL = {"ratio": "", "points_1_5": "/5", "ms": "ms", "usd": "usd"}


def _format_score(unit: str, value: float) -> str:
    """Render a score in its own unit.

    The scores table stores one REAL column for every grader, so a figure is
    meaningless without the unit its grader declared. Formatting from the
    registry is what stops 3400 milliseconds from being printed next to 0.91
    as though both were accuracies.
    """
    if unit == "ratio":
        return f"{value * 100:.1f}%"
    if unit == "points_1_5":
        return f"{value:.2f} / 5"
    if unit == "ms":
        return f"{value:,.0f} ms"
    if unit == "usd":
        return f"${value:.4f}"
    return f"{value:.3f}"


def _select_examples(
    data_dir: Path | None, split: str, limit: int | None
) -> tuple[GoldenExample, ...]:
    """The cases to evaluate, filtered by split.

    `dev` is the default everywhere this is called from. The holdout is a
    budget that does not refill: its only job is to tell a real prompt
    improvement from a score that rose because the dev cases have been read too
    many times, and it can answer that exactly once.
    """
    examples = load_examples(dataset_path(data_dir))
    if split != "all":
        examples = tuple(example for example in examples if example.split == split)
    if limit is not None:
        examples = examples[:limit]
    return examples


def _judge_for(args: argparse.Namespace) -> JudgeConfig | None:
    if args.no_judge:
        return None
    if args.judge_snapshot:
        return JudgeConfig(model_snapshot=args.judge_snapshot)
    return JudgeConfig.from_env()


def _plan_panel(
    *,
    config: PromptConfig,
    examples: tuple[GoldenExample, ...],
    judge: JudgeConfig | None,
    settings: RunnerConfig,
    split: str,
    db_path: Path,
) -> Panel:
    judged = sum(1 for example in examples if example.reference_summary is not None)
    estimate = estimate_run_cost_usd(examples, config, judge=judge, samples=settings.samples)

    table = Table(show_header=False, box=None)
    table.add_column(style="bold", no_wrap=True)
    table.add_column(overflow="fold")
    table.add_row("prompt", f"{config.prompt_id} ({config.content_hash[:12]})")
    table.add_row("model", config.model_snapshot)
    table.add_row("temperature", f"{config.temperature}")
    table.add_row(
        "judge",
        f"{judge.model_snapshot} (rubric {judge.rubric_version}/{judge.rubric_hash[:12]})"
        if judge
        else "[dim]off - tier 1 only[/dim]",
    )
    table.add_row("split", f"{split} ({len(examples)} case(s), {judged} with a reference summary)")
    table.add_row("samples", str(settings.samples))
    table.add_row("concurrency", str(settings.concurrency))
    table.add_row("cache", "on" if settings.use_cache else "[yellow]bypassed (--no-cache)[/yellow]")
    table.add_row(
        "budget",
        f"${settings.budget_usd:.2f}" if settings.budget_usd is not None else "[dim]none[/dim]",
    )
    table.add_row(
        "estimated spend",
        f"~${estimate:.4f} if nothing is cached"
        if estimate is not None
        else "[yellow]unknown - no price on file for this model[/yellow]",
    )
    table.add_row("database", str(db_path))
    return Panel(table, title="about to run", border_style="cyan")


def _aggregate_table(
    title: str, pairs: list[tuple[GraderSpec, GraderAggregate]], *, show_pass_rate: bool
) -> Table:
    table = Table(title=title, title_justify="left", header_style="bold")
    table.add_column("grader")
    table.add_column("n", justify="right")
    table.add_column("mean", justify="right")
    if show_pass_rate:
        table.add_column("passed", justify="right")
    table.add_column("p50", justify="right")
    table.add_column("p95", justify="right")
    for spec_entry, agg in pairs:
        row = [
            spec_entry.name,
            str(agg.n),
            _format_score(spec_entry.unit, agg.mean_score),
        ]
        if show_pass_rate:
            row.append(f"{agg.passed}/{agg.n} ({agg.pass_rate * 100:.1f}%)")
        row.extend(
            [_format_score(spec_entry.unit, agg.p50), _format_score(spec_entry.unit, agg.p95)]
        )
        table.add_row(*row)
    return table


def _print_results(store: Store, summary: RunSummary, judged_available: int) -> None:
    """Print the two tiers separately, then the recorded measurements.

    The separation is the project's central rule, and it is enforced here by
    construction rather than by remembering: the tables are built from the
    registry's `tier` and `gated` metadata, so there is no code path that could
    average a judged score into a deterministic one.
    """
    aggregates = {agg.grader_name: agg for agg in store.aggregate(summary.run_id)}
    tier1: list[tuple[GraderSpec, GraderAggregate]] = []
    tier2: list[tuple[GraderSpec, GraderAggregate]] = []
    measured: list[tuple[GraderSpec, GraderAggregate]] = []
    for name, agg in sorted(aggregates.items()):
        entry = REGISTRY.get(name)
        if entry is None:
            continue
        if not entry.gated:
            measured.append((entry, agg))
        elif entry.tier == 1:
            tier1.append((entry, agg))
        else:
            tier2.append((entry, agg))

    console.print()
    if tier1:
        console.print(_aggregate_table("tier 1 - deterministic", tier1, show_pass_rate=True))
        console.print()
    if tier2:
        console.print(_aggregate_table("tier 2 - judged", tier2, show_pass_rate=False))
        judged = tier2[0][1].n
        console.print(
            f"[dim]{judged} of {judged_available} case-sample(s) with a reference summary "
            f"were judged.[/dim]"
        )
        if summary.judge_failures:
            console.print(
                f"[yellow]{summary.judge_failures} judge call(s) failed and are excluded "
                f"from the judged mean, so tier-2 coverage is lower than it looks. A judge "
                f"outage is not evidence about the prompt.[/yellow]"
            )
        if summary.tier2_skipped_for_budget:
            console.print(
                f"[yellow]{summary.tier2_skipped_for_budget} case(s) kept their tier-1 "
                f"score but were not judged, because the budget stopped the judge. The "
                f"judged mean below covers fewer cases than the tier-1 figure above.[/yellow]"
            )
        console.print(
            "[dim]No pass threshold is applied: what counts as a tier-2 regression is a "
            "delta against a baseline, justified against measured judge noise.[/dim]"
        )
        console.print()
    if measured:
        console.print(_aggregate_table("recorded, not gated", measured, show_pass_rate=False))
        console.print()

    totals = store.totals(summary.run_id)
    judge_note = (
        f", {summary.judge_cache_hits} judge verdict(s) replayed"
        if summary.judge_cache_hits
        else ""
    )
    # Spend comes from the run summary, not from the rows: the budget guard
    # books each call as it happens, so it is the only figure that knows a
    # replayed verdict was free. A row-derived total has to attribute a whole
    # unit to one side of the cache, which is what previously let a judged
    # re-run report spending nothing while the judge was called again.
    console.print(
        f"[dim]{totals.calls} case-sample(s), {totals.cache_hits} needed no provider call "
        f"({totals.cache_hit_rate * 100:.0f}%){judge_note}, {summary.retries} retry(ies). "
        f"Cold cost ${totals.cost_usd:.4f}, spent this run ${summary.spent_usd:.4f}, "
        f"{totals.total_prompt_tokens:,} prompt + {totals.total_completion_tokens:,} "
        f"completion tokens.[/dim]"
    )


def _run(args: argparse.Namespace) -> int:
    # Credentials live in a gitignored .env; loaded here rather than at import
    # so that importing the CLI in a test never reaches for the filesystem.
    load_dotenv(override=False)

    prompt_id = args.prompt
    pointer = None
    if args.from_baseline:
        pointer = load_pointer(_baseline_path(args))
        if pointer is None:
            raise BaselineError(
                f"--from-baseline needs a pinned baseline, and {_baseline_path(args)} does not "
                f"exist. Promote a run with `regressor promote <run_id>` first"
            )
        prompt_id = pointer.prompt_id

    try:
        config = load_prompt_by_id(prompt_id, args.prompts_dir)
    except PromptError as exc:
        console.print(f"[red]{exc}[/red]")
        return 1

    if pointer is not None:
        # The whole point of re-running from the pointer is that the fresh run
        # stands in for the pinned one, and it can only do that if it is the
        # same configuration. Without this check, editing prompts/ without
        # re-promoting would silently compare a candidate against a different
        # prompt while reporting it as the baseline - a regression measured
        # against the wrong thing, which is worse than no measurement.
        drift = []
        if config.content_hash != pointer.prompt_hash:
            drift.append(
                f"prompt {prompt_id} now hashes to {config.content_hash[:12]}, but "
                f"{pointer.prompt_hash[:12]} was promoted"
            )
        if config.model_snapshot != pointer.model_snapshot:
            drift.append(
                f"model is {config.model_snapshot}, but {pointer.model_snapshot} was promoted"
            )
        if drift:
            raise BaselineError(
                "the pinned baseline's configuration has changed since it was promoted: "
                + "; ".join(drift)
                + ". Re-promote deliberately, or compare against a recorded run instead"
            )

    examples = _select_examples(args.data_dir, args.split, args.limit)
    if not examples:
        console.print(
            f"[red]No cases to evaluate: split {args.split!r} selected nothing from "
            f"{dataset_path(args.data_dir)}.[/red]"
        )
        return 1

    if args.split in {"holdout", "all"}:
        console.print(
            Panel(
                "This run reads the locked holdout. Those cases can distinguish a real "
                "prompt improvement from a score that rose because the dev cases were read "
                "too many times - and only while they stay unread. Treat this as spending a "
                "budget that does not refill.",
                title="holdout",
                border_style="yellow",
            )
        )

    try:
        judge = _judge_for(args)
        settings = RunnerConfig(
            concurrency=args.concurrency,
            samples=args.samples,
            use_cache=not args.no_cache,
            budget_usd=args.budget_usd,
            judge=judge,
            note=args.note,
        )
    except (PromptError, RunnerError) as exc:
        console.print(f"[red]{exc}[/red]")
        return 1

    db_path = args.db if args.db is not None else None
    console.print(
        _plan_panel(
            config=config,
            examples=examples,
            judge=judge,
            settings=settings,
            split=args.split,
            db_path=db_path if db_path is not None else default_db_path(),
        )
    )
    if args.dry_run:
        console.print("[yellow]--dry-run: nothing was called and nothing was recorded.[/yellow]")
        return 0

    return _execute(config, examples, settings, db_path, args.emit_run_id)


def _execute(
    config: PromptConfig,
    examples: tuple[GoldenExample, ...],
    settings: RunnerConfig,
    db_path: Path | None,
    emit_run_id: Path | None = None,
) -> int:
    """Run the eval and print what came out of it.

    Split from `_run` so that argument validation and the part that spends
    money are separate things to read.
    """
    judged_available = (
        sum(1 for example in examples if example.reference_summary is not None) * settings.samples
        if settings.judge is not None
        else 0
    )

    with open_store(db_path) as store:
        with Progress(
            TextColumn("[bold]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
            transient=True,
        ) as progress:
            task = progress.add_task("evaluating", total=len(examples) * settings.samples)

            def advance(done: int, total: int) -> None:
                progress.update(task, completed=done, total=total)

            try:
                summary = asyncio.run(
                    run_eval(
                        examples,
                        config,
                        store=store,
                        settings=settings,
                        on_progress=advance,
                    )
                )
            except (PricingError, RunnerError) as exc:
                console.print(f"[red]{exc}[/red]")
                return 1

        _print_results(store, summary, judged_available)

    console.print()
    console.print(f"[dim]run {summary.run_id} recorded as {summary.status}.[/dim]")
    if emit_run_id is not None:
        # Written to a file rather than left to be scraped off stdout: a
        # workflow parsing a rendered line would break the first time the
        # wording changed, and silently, by comparing against nothing.
        emit_run_id.parent.mkdir(parents=True, exist_ok=True)
        emit_run_id.write_text(f"{summary.run_id}\n", encoding="utf-8")

    if summary.provider_failures:
        console.print(
            f"[bold red]{summary.provider_failures} of {summary.units_planned} call(s) never "
            f"completed.[/bold red]\n"
            f"[yellow]That is the provider, not the prompt: an outage fails every case at "
            f"once and would be scored as a total quality collapse. Exiting "
            f"{EXIT_INFRASTRUCTURE} so a build can tell this apart from a regression.[/yellow]"
        )
        return EXIT_INFRASTRUCTURE

    if summary.aborted_reason is not None:
        console.print(
            f"[bold red]Run aborted: {summary.aborted_reason}[/bold red]\n"
            f"[yellow]{summary.units_completed} of {summary.units_planned} case-sample(s) "
            f"were graded. The rows already produced are on disk, but a partial run is not "
            f"comparable to a full baseline.[/yellow]"
        )
        return EXIT_INFRASTRUCTURE

    console.print("[bold green]Run complete.[/bold green]")
    return EXIT_OK


# --- calibrate --------------------------------------------------------------
#
# These commands measure the instruments rather than the feature. Nothing here
# reports a quality number; it reports how much a quality number can be
# trusted, which is what makes a later threshold defensible instead of chosen.


def _resolve_run(
    store: Store, run_id: str | None, *, judged: bool, prefer_judged: bool = False
) -> RunRecord:
    """The run to calibrate against: the one named, or the latest usable one.

    Only completed runs qualify. An aborted run graded a subset of the cases,
    so its aggregates describe a different evaluation and calibrating against
    them would attribute the sample change to the instrument.

    Only `kind = 'eval'` runs qualify, for the same reason
    `Store.latest_complete_run` requires it, and the failure here is worse. A
    noise-floor repeat is a deliberate duplicate, so which repeat happens to be
    newest is itself a draw from the noise the floor just measured: the MDE's
    baseline would move with nothing changed. Worse, `calibrate judge` and
    `label` would read summaries no eval run produced, and every human label
    whose fingerprint no longer matched would be dropped as stale - discarding
    hours of irreplaceable human work to a default nobody chose. Measured on
    this repository: 16 of 41 labels.

    A legacy row whose kind is NULL is excluded too, exactly as the store
    excludes it - some of those rows were calibration repeats, and assuming
    otherwise readmits what the column exists to keep out.

    `prefer_judged` falls back to an unjudged eval run when no judged one
    exists, so a tier-1-only baseline reports "tier 2 has no sensitivity"
    rather than refusing to compute a tier-1 MDE at all.
    """
    if run_id is not None:
        record = store.fetch_run(run_id)
        if record is None:
            raise CalibrationError(f"no run recorded with id {run_id!r}")
        if record.status != STATUS_COMPLETE:
            raise CalibrationError(
                f"run {run_id} is {record.status}, not complete: a partial run graded a "
                f"different subset of cases and is not a calibration baseline"
            )
        if record.kind != KIND_EVAL:
            # Named explicitly, so it is honoured - but a number derived from one
            # repeat of an instrument describes that repeat, not the feature.
            console.print(
                f"[yellow]Run {run_id} is kind={record.kind or 'unknown'}, not an eval run. "
                f"Calibration repeats are deliberate duplicates, so anything derived from "
                f"this one is a single draw from the instrument's own noise.[/yellow]"
            )
        return record

    usable = [
        record
        for record in store.list_runs(limit=100)
        if record.status == STATUS_COMPLETE and record.kind == KIND_EVAL
    ]
    for record in usable:
        if (judged or prefer_judged) and record.judge_snapshot is None:
            continue
        return record
    if prefer_judged and usable:
        return usable[0]
    raise CalibrationError(
        "no completed judged eval run is recorded yet - run `regressor run --prompt <id>` "
        "first. Noise-floor repeats do not qualify: they are recorded as "
        "kind='calibration' because a deliberate duplicate of a baseline is not one"
        if judged
        else "no completed eval run is recorded yet - run `regressor run --prompt <id>` first"
    )


def _report_path(args: argparse.Namespace) -> Path:
    return args.report if args.report is not None else default_report_path()


def _print_sections(report: dict[str, Any], highlight: str, path: Path) -> None:
    """Summarise the calibration record, named by the file actually written.

    The title was hardcoded to the default path, so `--report somewhere/else`
    printed the name of a file it had not touched - and the thing it named is the
    committed record every threshold in the project derives from.

    Shown relative to the working directory where it sits inside it, which is
    the ordinary case and the form a reader can paste: an absolute path is long
    enough to wrap, and a wrapped path is harder to read than the one the
    hardcoded title used to print.
    """
    try:
        shown = path.relative_to(Path.cwd())
    except ValueError:
        shown = path
    table = Table(title=str(shown), title_justify="left", header_style="bold")
    table.add_column("section")
    table.add_column("status")
    table.add_column("measured")
    for name in SECTIONS:
        payload = report["sections"].get(name)
        status = payload.get("status", "?") if payload else "[dim]absent[/dim]"
        measured = payload.get("measured_at", "-") if payload else "-"
        style = "bold" if name == highlight else ""
        table.add_row(name, str(status), str(measured), style=style)
    console.print(table)


def _print_interval(interval: dict[str, Any] | None) -> None:
    """The interval, and whether this sample can settle the usual decision.

    Printed immediately under the coefficient because the two are one fact. A
    kappa whose interval straddles the conventional bar has not told you which
    side of it you are on, and acting on the point estimate there - relabelling
    a whole subset, say - spends hours on the outcome of a coin flip.
    """
    if interval is None or interval.get("low") is None:
        if interval is not None and interval.get("note"):
            console.print(f"  [yellow]{interval['note']}[/yellow]")
        return

    low, high = interval["low"], interval["high"]
    console.print(
        f"  {interval['confidence']:.0%} interval: [bold]{low:.3f} to {high:.3f}[/bold] "
        f"[dim]({interval['resamples']:,} bootstrap resamples of the items)[/dim]"
    )
    point = interval["decision_point"]
    if interval["spans_decision_point"]:
        console.print(
            f"  [yellow]This interval straddles {point:.2f}, so {interval['n']} item(s) "
            f"cannot settle whether the agreement clears the conventional bar. Read the "
            f"confusion matrix for the shape of the disagreement, and treat a rubric "
            f"rewrite as a judgement call rather than something the number decided.[/yellow]"
        )
    elif low > point:
        console.print(f"  [green]The whole interval is above {point:.2f}.[/green]")
    else:
        console.print(
            f"  [red]The whole interval is below {point:.2f}, so the disagreement is "
            f"real rather than a small-sample artifact.[/red]"
        )
    if interval.get("note"):
        console.print(f"  [yellow]{interval['note']}[/yellow]")


def _print_kappa(
    payload: dict[str, Any],
    *,
    title: str,
    labels: Sequence[str],
    rows: str,
    columns: str,
) -> None:
    kappa = payload.get("kappa")
    console.print(f"[bold]{title}[/bold]")
    if kappa is None:
        console.print(f"  kappa: [yellow]undefined[/yellow] - {payload.get('undefined_reason')}")
    else:
        console.print(
            f"  kappa ({payload['weighting']}): [bold]{kappa:.3f}[/bold] "
            f"- {payload['interpretation']} [dim]({payload['interpretation_scale']})[/dim]"
        )
    _print_interval(payload.get("kappa_ci"))
    console.print(
        f"  raw agreement: {payload['raw_agreement'] * 100:.1f}% of {payload['n']} item(s)"
    )
    if payload.get("within_one_point") is not None:
        console.print(f"  within one point: {payload['within_one_point'] * 100:.1f}%")

    matrix = Table(
        title=f"confusion: {rows} down, {columns} across",
        title_justify="left",
        header_style="bold",
        show_lines=False,
    )
    matrix.add_column("")
    for label in labels:
        matrix.add_column(str(label), justify="right")
    for row_label, row in zip(labels, payload["confusion"], strict=True):
        cells = ["[dim]0[/dim]" if value == 0 else str(value) for value in row]
        matrix.add_row(f"[bold]{row_label}[/bold]", *cells)
    console.print(matrix)


def _resolve_labeller(labels: Sequence[HumanLabel], requested: str | None) -> str | None:
    """Whose labels the judge is being compared against.

    Refused rather than guessed when the file holds more than one person and no
    `--labeller` was given. Pooling two labellers would enter a double-labelled
    summary twice and weight it against whichever ones happen to be scored by
    both - and quietly, since the coefficient would still look like a
    coefficient. One labeller on file needs no flag: there is nothing to choose.
    """
    present = labellers_in(labels)
    if requested is not None:
        if present and requested not in present:
            raise CalibrationError(f"no labels from {requested!r}. On file: {', '.join(present)}")
        return requested
    if len(present) <= 1:
        return present[0] if present else None
    raise CalibrationError(
        f"{len(present)} labellers have scored summaries ({', '.join(present)}), so this "
        f"has to say whose agreement with the judge it is measuring. Pass --labeller, and "
        f"see `regressor calibrate summaries` for how the two humans compare with each other"
    )


def _calibrate_judge(args: argparse.Namespace) -> int:
    with open_store(args.db) as store:
        record = _resolve_run(store, args.run, judged=True)
        judged = collect_judged_summaries(store, record.run_id)
        labels = load_human_labels(human_labels_path(args.calibration_dir))
        payload = judge_section(
            judged,
            labels,
            run_id=record.run_id,
            judge_snapshot=record.judge_snapshot,
            rubric_hash=record.rubric_hash,
            labeller=_resolve_labeller(labels, args.labeller),
        )

    console.rule("[bold]judge calibration[/bold]")
    if payload["status"] == STATUS_UNMEASURED:
        console.print(f"[yellow]Unmeasured: {payload['reason']}.[/yellow]")
        console.print(
            f"[dim]{payload['judged_in_run']} judged summary(ies) in {record.run_id} are "
            f"waiting for a label.[/dim]"
        )
        console.print(f"\n{payload['next_step']}")
    else:
        _print_kappa(
            payload["agreement"],
            title=f"judge vs human, {payload['matched']} matched summary(ies)",
            labels=[str(score) for score in SCORE_CATEGORIES],
            rows="human label",
            columns="judge score",
        )
        drift = payload["mean_judge_minus_human"]
        counts = (
            f"({payload['judge_higher']} higher, {payload['exact']} exact, "
            f"{payload['judge_lower']} lower)"
        )
        if drift == 0:
            console.print(f"  the judge and the labeller agree on average {counts}")
        else:
            direction = "above" if drift > 0 else "below"
            console.print(
                f"  the judge scores [bold]{abs(drift):.2f}[/bold] points {direction} the "
                f"labeller on average {counts}"
            )
        console.print(f"[dim]{payload['note']}[/dim]")
    for key, message in (
        ("stale_labels", "label(s) are for summaries this run did not produce"),
        ("labels_under_a_different_rubric", "label(s) were written under a different rubric"),
    ):
        if payload.get(key):
            console.print(f"[yellow]{len(payload[key])} {message}; excluded.[/yellow]")

    report_path = _report_path(args)
    report = write_section(report_path, SECTION_JUDGE, payload)
    console.print()
    _print_sections(report, SECTION_JUDGE, report_path)
    return 0


def _calibrate_summaries(args: argparse.Namespace) -> int:
    """Human-human agreement on summary quality - the judge coefficient's scale.

    Needs no store and no provider: the labels carry the summary text they were
    written against, so this is arithmetic over one file.
    """
    labels = load_human_labels(human_labels_path(args.calibration_dir))
    pair: tuple[str, str] | None = None
    if args.labellers is not None:
        names = [part.strip() for part in args.labellers.split(",") if part.strip()]
        if len(names) != RATERS_PER_KAPPA:
            raise CalibrationError("--labellers takes exactly two ids, comma separated")
        pair = (names[0], names[1])
    payload = summary_annotator_section(labels, labellers=pair)

    console.rule("[bold]human-human summary calibration[/bold]")
    if payload["status"] == STATUS_UNMEASURED:
        console.print(f"[yellow]Unmeasured: {payload['reason']}.[/yellow]")
        if payload.get("consequence"):
            console.print(f"[dim]{payload['consequence']}[/dim]")
        console.print(f"\n{payload['next_step']}")
    else:
        first, second = payload["labellers"]
        _print_kappa(
            payload["agreement"],
            title=f"{first} vs {second}, {payload['overlap']} summary(ies) both scored",
            labels=[str(score) for score in SCORE_CATEGORIES],
            rows=f"{first}'s score",
            columns=f"{second}'s score",
        )
        console.print(
            "[dim]This is the scale the judge coefficient is read against: a judge below "
            "this is the weak link, a judge at it is scoring an irreducibly fuzzy task.[/dim]"
        )
    if payload.get("pairs_under_different_rubrics"):
        console.print(
            f"[yellow]{len(payload['pairs_under_different_rubrics'])} summary(ies) were "
            f"scored under different rubrics by the two labellers; excluded.[/yellow]"
        )

    report_path = _report_path(args)
    report = write_section(report_path, SECTION_SUMMARY_ANNOTATORS, payload)
    console.print()
    _print_sections(report, SECTION_SUMMARY_ANNOTATORS, report_path)
    return 0


def _calibrate_annotators(args: argparse.Namespace) -> int:
    primary, secondary = load_dataset_pair(
        dataset_path(args.data_dir), secondary_path(args.data_dir)
    )
    payload = annotator_section(primary, secondary)

    console.rule("[bold]annotator calibration[/bold]")
    if payload["status"] == STATUS_UNMEASURED:
        console.print(f"[yellow]Unmeasured: {payload['reason']}.[/yellow]")
        console.print(f"[dim]{payload['consequence']}[/dim]")
        console.print(f"\n{payload['next_step']}")
    else:
        _print_kappa(
            payload["agreement"],
            title=f"primary vs secondary annotator, {payload['overlap']} overlapping case(s)",
            labels=list(CATEGORIES),
            rows="primary annotator",
            columns="secondary annotator",
        )
        console.print(
            "[dim]This is the ceiling on tier 1: a model cannot be shown to be more "
            "accurate than the ground truth is reproducible.[/dim]"
        )

    report_path = _report_path(args)
    report = write_section(report_path, SECTION_ANNOTATORS, payload)
    console.print()
    _print_sections(report, SECTION_ANNOTATORS, report_path)
    return 0


def _noise_plan_panel(
    *,
    runs: int,
    cases: int,
    total: float | None,
    per_repeat_budget: float | None,
    budget_usd: float | None,
) -> Panel:
    ceiling = (
        f"\nPer-repeat ceiling: ${per_repeat_budget:.4f} (${budget_usd:.2f} total / {runs} repeats)"
        if per_repeat_budget is not None and budget_usd is not None
        else "\nNo ceiling set."
    )
    estimate = f"~${total:.4f}" if total is not None else "unknown - no price on file"
    return Panel(
        f"{runs} repeats of {cases} case(s), cache bypassed.\n"
        f"Estimated total spend: {estimate}"
        f"{ceiling}\n\n"
        "The cache is off on purpose: replayed responses are identical, so a cached "
        "repeat would report a noise floor of exactly zero and license a threshold of "
        "any size.",
        title="noise floor",
        border_style="yellow",
    )


def _print_noise_table(payload: dict[str, Any], *, repeats: int, spent: float) -> None:
    table = Table(title="spread of an unchanged config", title_justify="left", header_style="bold")
    table.add_column("grader")
    table.add_column("tier", justify="right")
    table.add_column("mean", justify="right")
    table.add_column("sd", justify="right")
    table.add_column("p5-p95", justify="right")
    table.add_column("span", justify="right")
    for name, entry in payload["graders"].items():
        unit = entry["unit"]
        tier = REGISTRY[name].tier if name in REGISTRY else "-"
        table.add_row(
            name,
            str(tier),
            _format_score(unit, entry["mean"]),
            _format_score(unit, entry["sd"]),
            f"{_format_score(unit, entry['p5'])} - {_format_score(unit, entry['p95'])}",
            _format_score(unit, entry["span"]),
        )
    console.print(table)
    console.print(
        f"[dim]{repeats} repeat(s), spent ${spent:.4f}. Any threshold inside a grader's "
        f"span cannot distinguish a regression from the instrument.[/dim]"
    )
    if payload.get("caveat"):
        console.print(f"[yellow]{payload['caveat']}.[/yellow]")


def _calibrate_noise_floor(args: argparse.Namespace) -> int:
    load_dotenv(override=False)
    config = load_prompt_by_id(args.prompt, args.prompts_dir)

    examples = _select_examples(args.data_dir, args.split, args.limit)
    if not examples:
        raise CalibrationError(f"no cases to evaluate for split {args.split!r}")

    judge = _judge_for(args)
    # A ceiling typed once means do not spend more than this, not do not spend
    # more than this per repeat. The guard is per run, so the total is divided
    # here, and the division is stated rather than left for an invoice to show.
    per_repeat_budget = args.budget_usd / args.runs if args.budget_usd is not None else None
    settings = RunnerConfig(
        concurrency=args.concurrency,
        use_cache=False,
        budget_usd=per_repeat_budget,
        judge=judge,
        note=f"noise floor repeat ({args.runs} requested)",
    )

    cold = estimate_run_cost_usd(examples, config, judge=judge)
    console.print(
        _noise_plan_panel(
            runs=args.runs,
            cases=len(examples),
            total=cold * args.runs if cold is not None else None,
            per_repeat_budget=per_repeat_budget,
            budget_usd=args.budget_usd,
        )
    )
    if args.dry_run:
        console.print("[yellow]--dry-run: nothing was called and nothing was recorded.[/yellow]")
        return 0

    with open_store(args.db) as store:
        with Progress(
            TextColumn("[bold]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
            transient=True,
        ) as progress:
            task = progress.add_task("repeats", total=args.runs)

            def advance(done: int, _total: int, _run_id: str) -> None:
                progress.update(task, completed=done)

            measurement = asyncio.run(
                measure_noise_floor(
                    examples,
                    config,
                    store=store,
                    settings=settings,
                    repeats=args.runs,
                    on_repeat=advance,
                )
            )

        payload = noise_floor_section(
            run_ids=measurement.run_ids,
            per_grader=measurement.per_grader,
            units=measurement.units,
            cases=measurement.cases,
            judged_cases=measurement.judged_cases,
            cached=False,
        )

    console.rule("[bold]noise floor[/bold]")
    if measurement.aborted:
        console.print(
            f"[yellow]A repeat aborted ({', '.join(measurement.aborted)}), so it scored a "
            f"different subset and was excluded. {len(measurement.run_ids)} usable "
            f"repeat(s).[/yellow]"
        )
    if not measurement.run_ids:
        console.print("[red]No repeat completed, so there is no floor to report.[/red]")
        return 1

    _print_noise_table(payload, repeats=len(measurement.run_ids), spent=measurement.spent_usd)

    if args.check_drift:
        # Compared against the committed record and deliberately not written
        # over it. A scheduled job that silently refreshed the floor would move
        # every derived threshold without anyone reading a diff - the same
        # ratchet automatic promotion would be.
        drifts = compare_noise_floor(
            load_report(_report_path(args)),
            per_grader=measurement.per_grader,
            units=measurement.units,
        )
        return _print_drift(drifts)

    report_path = _report_path(args)
    report = write_section(report_path, SECTION_NOISE_FLOOR, payload)
    console.print()
    _print_sections(report, SECTION_NOISE_FLOOR, report_path)
    return EXIT_OK


def _print_drift(drifts: Sequence[FloorDrift]) -> int:
    """Report drift against the committed floor. Warns; never fails a build.

    Drift means the thresholds are derived from a stale measurement, which is
    a reason for a person to re-calibrate and commit it. It is not a quality
    regression, and a nightly job that went red for it would train everyone to
    ignore the nightly job.
    """
    console.rule("[bold]drift against the committed floor[/bold]")
    table = Table(show_header=True, header_style="bold", title_justify="left")
    table.add_column("grader")
    table.add_column("committed mean", justify="right")
    table.add_column("committed p5-p95", justify="right")
    table.add_column("fresh mean", justify="right")
    table.add_column("committed span", justify="right")
    table.add_column("fresh span", justify="right")
    table.add_column("")
    for drift in drifts:
        flags = []
        if drift.mean_outside_band:
            flags.append("[bold yellow]mean outside band[/bold yellow]")
        if drift.span_wider:
            flags.append("[yellow]span wider[/yellow]")
        band = (
            "-"
            if drift.calibrated_p5 is None or drift.calibrated_p95 is None
            else f"{drift.calibrated_p5:.4f} - {drift.calibrated_p95:.4f}"
        )
        table.add_row(
            drift.grader,
            _threshold(drift.calibrated_mean),
            band,
            f"{drift.fresh_mean:.5f}",
            _threshold(drift.calibrated_span),
            f"{drift.fresh_span:.5f}",
            " ".join(flags),
        )
    console.print(table)
    for drift in drifts:
        if drift.note:
            console.print(f"[yellow]{drift.grader}:[/yellow] [dim]{drift.note}[/dim]")

    if any(drift.drifted for drift in drifts):
        console.print(
            "\n[bold yellow]The committed noise floor no longer describes this "
            "provider.[/bold yellow]\n"
            "[dim]Every threshold in policy.json is derived from it, so they are being "
            "computed from a stale measurement. Re-run `regressor calibrate noise-floor` "
            "without --check-drift and commit the result, deliberately. Nothing was "
            "overwritten here.[/dim]"
        )
    else:
        console.print(
            "\n[green]The committed floor still describes this provider.[/green] "
            "[dim]Nothing was overwritten.[/dim]"
        )
    return EXIT_OK


def _stored_judge_sd(report: dict[str, Any]) -> float | None:
    """The judged-score run-to-run sd, if a noise floor has been measured."""
    section = report["sections"].get(SECTION_NOISE_FLOOR)
    if not section or section.get("status") != STATUS_MEASURED:
        return None
    grader = section.get("graders", {}).get("summary_quality")
    return float(grader["sd"]) if grader else None


def _calibrate_mde(args: argparse.Namespace) -> int:
    report_path = _report_path(args)
    report = load_report(report_path)

    with open_store(args.db) as store:
        record = _resolve_run(store, args.run, judged=False, prefer_judged=True)
        tier1 = store.aggregate_grader(record.run_id, "category_match")
        tier2_rows = store.fetch_results(record.run_id, "summary_quality")

    tier1_n = args.n if args.n is not None else tier1.n
    pass_rate = args.pass_rate if args.pass_rate is not None else tier1.pass_rate
    if tier1_n <= 0:
        console.print(
            f"[red]Run {record.run_id} recorded no tier-1 results, so there is no baseline "
            f"to compute an MDE from.[/red]"
        )
        return 1

    judge_sd = args.judge_sd if args.judge_sd is not None else _stored_judge_sd(report)
    scores = [row.score for row in tier2_rows]

    payload = mde_section(
        tier1_n=tier1_n,
        tier1_pass_rate=pass_rate,
        tier2_n=len(scores),
        tier2_scores=scores or None,
        judge_run_sd=judge_sd,
        discordant_rate=args.discordant_rate,
        alpha=args.alpha,
        power=args.power,
        source_run_id=record.run_id,
    )

    console.rule("[bold]minimum detectable effect[/bold]")
    console.print(
        f"[dim]from {record.run_id}, at alpha={args.alpha}, power={args.power:.0%}. "
        f"Reported per tier, in each tier's own units.[/dim]\n"
    )

    first = payload["tier1_category"]
    console.print("[bold]tier 1 - category, exact McNemar on discordant pairs[/bold]")
    console.print(f"  baseline: {first['observed_pass_rate'] * 100:.1f}% over n={first['n']}")
    if first["mde_pass_rate_points"] is None:
        console.print(f"  [yellow]{first['note']}[/yellow]")
    else:
        console.print(
            f"  smallest detectable change: [bold]"
            f"{first['mde_pass_rate_points'] * 100:.1f} percentage points[/bold] "
            f"(about {first['mde_cases']:.1f} cases)"
        )
    console.print(
        f"  floor: fewer than [bold]{first['min_flips_for_significance']}[/bold] "
        f"one-directional flips can never reach significance, at any n"
    )
    console.print(
        f"  [dim]discordant rate {first['discordant_rate']:.3f}, "
        f"{first['discordant_rate_source']}[/dim]\n"
    )

    second = payload["tier2_summary"]
    console.print("[bold]tier 2 - summary, paired bootstrap on the mean judged score[/bold]")
    if second["mde_rubric_points"] is None:
        console.print(f"  [yellow]{second['note']}[/yellow]")
    else:
        console.print(
            f"  smallest detectable change: [bold]{second['mde_rubric_points']:.3f} "
            f"rubric points[/bold] on a 1-5 scale, over n={second['n']}"
        )
        console.print(
            f"  [dim]case sampling se {second['case_se']:.4f}"
            + (
                f", judge run-to-run sd {second['judge_run_sd']:.4f}"
                if second["judge_run_sd"] is not None
                else ", judge noise NOT included - no noise floor measured yet"
            )
            + "[/dim]"
        )
    console.print(f"  [dim]{second['assumptions']}[/dim]")
    if second["judge_run_sd"] is None:
        console.print(
            "[yellow]Run `regressor calibrate noise-floor` first: without it this figure "
            "counts case sampling only and understates how small a change the judge can "
            "actually resolve.[/yellow]"
        )

    console.print(f"\n[dim]{payload['note']}[/dim]")
    written = write_section(report_path, SECTION_MDE, payload)
    console.print()
    _print_sections(written, SECTION_MDE, report_path)
    return 0


# --- label ------------------------------------------------------------------


def _rubric_reminder() -> Panel:
    """The scale, shown to the labeller - and nothing about the judge's answer."""
    return Panel(
        "5  faithful, every actionable detail present, tight single sentence\n"
        "4  faithful and actionable, but wordy or missing a minor detail\n"
        "3  broadly right, yet omits an identifier or an ask an agent would need\n"
        "2  misleading emphasis, or omits the main ask\n"
        "1  states something the email does not support, or is unusable\n\n"
        "Judge against the email. The reference is one good answer, not the only one - "
        "do not mark a summary down for wording differently.",
        title="scale",
        border_style="dim",
    )


def _show_for_labelling(example: GoldenExample, item: JudgedSummary) -> None:
    """Everything the judge saw, and nothing it said.

    The email, the human reference and the candidate - the same three inputs the
    judge was given, so the two opinions are formed on the same evidence. The
    case's own `notes` and `difficulty` are withheld as well: both are hints a
    labeller would lean on and the judge never had.
    """
    console.print(
        Panel(
            example.email_body,
            title=f"email - subject: {example.email_subject or '(none)'}",
            border_style="dim",
        )
    )
    console.print(
        Panel(
            example.reference_summary or "[dim](none)[/dim]",
            title="reference summary (human-written)",
            border_style="dim",
        )
    )
    console.print(Panel(item.candidate_summary, title="summary to score", border_style="cyan"))


def _label_loop(
    pending: Sequence[JudgedSummary],
    *,
    examples: dict[str, GoldenExample],
    labeller: str,
    record: RunRecord,
    labels_path: Path,
) -> int:
    """Walk the pending summaries, writing each label as it is given.

    Written one at a time rather than batched at the end: labelling fifty
    summaries is a long sitting, and a crash or a Ctrl-C two thirds through
    must not throw away the judgements already made.
    """
    written = 0
    for position, item in enumerate(pending, start=1):
        example = examples.get(item.example_id)
        if example is None:
            console.print(
                f"[yellow]{item.example_id} is not in the dataset any more - skipping.[/yellow]"
            )
            continue

        console.rule(f"[bold]{item.example_id}[/bold] [dim]({position} of {len(pending)})[/dim]")
        _show_for_labelling(example, item)

        answer = Prompt.ask(
            "[bold]score[/bold] [dim](1-5, s to skip, q to stop)[/dim]",
            choices=["1", "2", "3", "4", "5", "s", "q"],
            show_choices=False,
        )
        if answer == "q":
            console.print("[yellow]Stopped.[/yellow]")
            break
        if answer == "s":
            continue

        note = _ask_optional("note", "optional - why this score")
        label = HumanLabel(
            example_id=item.example_id,
            summary_sha256=item.summary_sha256,
            candidate_summary=item.candidate_summary,
            score=int(answer),
            labeller_id=labeller,
            labelled_at=calibration_now(),
            run_id=record.run_id,
            rubric_hash=record.rubric_hash,
            notes=note,
        )
        try:
            append_human_label(labels_path, label)
        except CalibrationError as exc:
            console.print(f"[red]{exc}[/red]")
            continue
        written += 1
    return written


def _label(args: argparse.Namespace) -> int:
    """Score judged summaries by hand, blind to what the judge said.

    The judge's score and reason are deliberately never printed. Seeing either
    would anchor the label, and an anchored label cannot measure whether the
    judge is right - it would measure how persuasive its output is, and inflate
    the agreement figure the file exists to produce.
    """
    labels_path = human_labels_path(args.calibration_dir)
    examples = {example.id: example for example in load_examples(dataset_path(args.data_dir))}

    with open_store(args.db) as store:
        record = _resolve_run(store, args.run, judged=True)
        judged = collect_judged_summaries(store, record.run_id)

    existing = load_human_labels(labels_path)

    # Who is labelling is asked first because pending is per person: a second
    # labeller scoring the same summaries is the whole point of the human-human
    # baseline, and asking afterwards would mean telling them there was nothing
    # to do before finding out they are not the person who did it.
    console.rule(f"[bold]labelling summaries from {record.run_id}[/bold]")
    labeller = _ask_nonempty("labeller_id", default=args.labeller)
    pending = pending_for_labelling(judged, existing, labeller)
    if args.limit is not None:
        pending = pending[: args.limit]

    mine = sum(1 for label in existing if label.labeller_id == labeller)
    console.print(
        f"[dim]{len(judged)} judged summary(ies) in this run, {mine} already labelled by "
        f"{labeller}, {len(pending)} to go. The judge's score is hidden on purpose, and so "
        f"is every other labeller's.[/dim]"
    )
    others = [name for name in labellers_in(existing) if name != labeller]
    if others:
        console.print(
            f"[dim]{len(existing) - mine} label(s) from {', '.join(others)} are in the file "
            f"and are not shown: an anchored second opinion measures nothing.[/dim]"
        )
    if not pending:
        console.print(f"[green]{labeller} has already labelled every judged summary here.[/green]")
        return 0

    console.print(_rubric_reminder())

    written = _label_loop(
        pending,
        examples=examples,
        labeller=labeller,
        record=record,
        labels_path=labels_path,
    )

    console.print(
        f"\n[green]Wrote {written} label(s) to {labels_path}[/green]"
        if written
        else "\n[yellow]No labels were written.[/yellow]"
    )
    if written:
        console.print(
            f"[dim]Next: regressor calibrate judge --labeller {labeller} - compares these "
            f"against the judge's scores for the same summaries.[/dim]"
        )
        if len(labellers_in(load_human_labels(labels_path))) > 1:
            console.print(
                "[dim]Two labellers are now on file, so regressor calibrate summaries can "
                "measure human-human agreement - the scale the judge figure is read "
                "against.[/dim]"
            )
    return 0


# --- entry point ------------------------------------------------------------


# --- compare ----------------------------------------------------------------
#
# This command reports and does not decide. It prints effects beside p-values,
# the measured thresholds they should be read against, and every reason a
# number here might not mean what it looks like - and then exits 0 either way.
# Turning a delta into a build failure needs a policy, and a policy invented
# at render time is exactly the threshold-by-feel the two-tier rule forbids.


def _print_caveats(comparison: Comparison) -> None:
    if not comparison.caveats:
        return
    for caveat in comparison.caveats:
        colour = "bold red" if caveat.blocking else "yellow"
        scope = "" if caveat.scope == "both" else f" [{caveat.scope}]"
        console.print(f"[{colour}]{caveat.code}{scope}:[/{colour}] [dim]{caveat.message}[/dim]")
    console.print()


def _print_overall(comparison: Comparison) -> None:
    thresholds = comparison.thresholds
    for item in comparison.category:
        result = item.result
        console.print(
            f"[bold]tier {item.tier} - {item.grader_name}[/bold] "
            f"({result.test}, n={result.n_pairs})"
        )
        console.print(
            f"  {result.baseline_pass_rate * 100:.1f}% -> "
            f"{result.candidate_pass_rate * 100:.1f}%   effect "
            f"[bold]{result.delta_pass_rate * 100:+.2f}pp[/bold] "
            f"({result.delta_cases:+d} case(s))   p={result.p_value:.4f}"
        )
        console.print(
            f"  discordant: b={result.newly_broken} newly broken, "
            f"c={result.newly_fixed} newly fixed "
            f"(rate {result.discordant_rate:.4f}, measured from this pair)"
        )
        if result.discordant == 0:
            console.print("  [dim]no case changed verdict.[/dim]")
        elif result.underpowered:
            console.print(
                f"  [yellow]{result.discordant} discordant pair(s): fewer than the "
                f"{result.min_flips_for_significance} needed to reach significance at "
                f"all.[/yellow]"
            )
        if item.newly_broken:
            console.print(f"  [yellow]newly broken:[/yellow] {', '.join(item.newly_broken)}")
        if item.remeasured_mde is not None and item.remeasured_mde.note:
            console.print(f"  [dim]{item.remeasured_mde.note}[/dim]")
        if item.grader_name == GRADER_CATEGORY and thresholds.tier1_noise_span is not None:
            inside = comparison.exceeds_tier1_noise() is False
            verdict = "inside" if inside else "outside"
            console.print(
                f"  [dim]measured noise floor spans "
                f"{thresholds.tier1_noise_span * 100:.2f}pp: this effect is {verdict} "
                f"it.[/dim]"
            )
        console.print()

    summary = comparison.summary
    if summary is None:
        return
    if summary.result is None:
        console.print(f"[bold]tier {summary.tier} - {summary.grader_name}[/bold]")
        console.print(f"  [yellow]not compared: {summary.absent_reason}[/yellow]\n")
        return
    tier2 = summary.result
    console.print(
        f"[bold]tier {summary.tier} - {summary.grader_name}[/bold] "
        f"(paired bootstrap, {tier2.resamples:,} resamples, n={tier2.n})"
    )
    console.print(
        f"  {tier2.baseline_mean:.3f} -> {tier2.candidate_mean:.3f}   effect "
        f"[bold]{tier2.mean_difference:+.3f}[/bold] points   "
        f"{tier2.confidence:.0%} CI [{tier2.ci_low:+.3f}, {tier2.ci_high:+.3f}]   "
        f"p={tier2.p_value:.4f}"
    )
    console.print(f"  {summary.cases_worse} case(s) worse, {summary.cases_better} better")
    if summary.largest_drops:
        drops = ", ".join(f"{name} {delta:+.1f}" for name, delta in summary.largest_drops)
        console.print(f"  [yellow]largest drops:[/yellow] {drops}")
    if comparison.thresholds.tier2_noise_span is not None:
        inside = comparison.exceeds_tier2_noise() is False
        console.print(
            f"  [dim]judge's own run-to-run span is "
            f"{comparison.thresholds.tier2_noise_span:.3f} points: this effect is "
            f"{'inside' if inside else 'outside'} it.[/dim]"
        )
    console.print()


def _print_slice_tier(analysis: SliceAnalysis, tier: int, unit: str) -> None:
    rows = [
        (outcome, item) for outcome in analysis.outcomes if (item := outcome.tier(tier)) is not None
    ]
    if not any(item.tested for _, item in rows):
        console.print(f"[dim]tier {tier}: no slice could be tested.[/dim]\n")
        return
    correction = analysis.tier1_correction if tier == 1 else analysis.tier2_correction
    table = Table(
        title=f"tier {tier} by slice - Benjamini-Hochberg across {correction.m} hypothesis(es)",
        title_justify="left",
        header_style="bold",
    )
    table.add_column("slice")
    table.add_column("n", justify="right")
    table.add_column(f"effect ({unit})", justify="right")
    table.add_column("p", justify="right")
    table.add_column("q", justify="right")
    table.add_column("")
    for outcome, item in rows:
        name = outcome.hypothesis.name
        if outcome.hypothesis.aliases:
            name += f" [dim](= {', '.join(outcome.hypothesis.aliases)})[/dim]"
        if not item.tested:
            table.add_row(name, str(item.n), "-", "-", "-", "[dim]not tested[/dim]")
            continue
        flags = []
        if item.underpowered_by_size:
            flags.append(f"[bold red]n<{analysis.min_n}[/bold red]")
        if item.underpowered_by_flips:
            flags.append("[yellow]few flips[/yellow]")
        if item.q_value is not None and item.q_value <= analysis.fdr_alpha:
            flags.append("[bold]SIGNIFICANT[/bold]")
        effect = "-" if item.effect is None else f"{item.effect:+.3f}"
        table.add_row(
            name,
            str(item.n),
            effect,
            f"{item.p_value:.4f}" if item.p_value is not None else "-",
            f"{item.q_value:.4f}" if item.q_value is not None else "-",
            " ".join(flags),
        )
    console.print(table)


def _print_slice_warnings(analysis: SliceAnalysis) -> None:
    messages = analysis.warnings()
    if not messages:
        return
    console.print()
    underpowered = [item for item in messages if "UNDERPOWERED" in item]
    other = [item for item in messages if "UNDERPOWERED" not in item]
    for message in underpowered:
        console.print(Panel(message, title="[bold red]UNDERPOWERED[/bold red]", border_style="red"))
    for message in other:
        console.print(f"[yellow]note:[/yellow] [dim]{message}[/dim]")


_VERDICT_STYLE = {
    VERDICT_PASS: ("bold green", "green"),
    VERDICT_WARN: ("bold yellow", "yellow"),
    VERDICT_BLOCK: ("bold red", "red"),
}


def _policy_path(args: argparse.Namespace) -> Path:
    return args.policy if args.policy is not None else Path.cwd() / POLICY_RELPATH


def _threshold(value: float | None) -> str:
    return "-" if value is None else f"{value:.5f}"


def _print_policy(policy: PolicyConfig) -> None:
    table = Table(title="thresholds in force", title_justify="left", header_style="bold")
    table.add_column("tier")
    table.add_column("warn drop", justify="right")
    table.add_column("block drop", justify="right")
    table.add_column("measured floor", justify="right")
    table.add_column("unit")
    for number, thresholds in ((1, policy.tier1), (2, policy.tier2)):
        table.add_row(
            str(number),
            _threshold(thresholds.warn_drop),
            _threshold(thresholds.block_drop),
            _threshold(thresholds.noise_floor),
            thresholds.unit,
        )
    console.print(table)
    # Printed as prose rather than squeezed into a table cell: the derivation
    # is the justification for the whole gate, and a column narrow enough to
    # elide it would hide exactly the part a reviewer needs to check.
    for number, thresholds in ((1, policy.tier1), (2, policy.tier2)):
        console.print(f"[dim]tier {number}: {thresholds.source}[/dim]")
    console.print(
        f"[dim]alpha={policy.alpha}, significance required to block="
        f"{policy.require_significance_to_block}, slice findings capped at "
        f"{policy.slice_max_verdict}.[/dim]"
    )
    source = f"read from {policy.path}" if policy.path is not None else "derived defaults only"
    console.print(f"[dim]{source}.[/dim]")
    for override in policy.overrides:
        console.print(f"[yellow]override:[/yellow] [dim]{override}[/dim]")


def _print_decision(decision: Decision) -> None:
    style, border = _VERDICT_STYLE[decision.verdict]
    lines = [f"[{style}]{decision.verdict}[/{style}]"]
    for verdict in (VERDICT_BLOCK, VERDICT_WARN):
        for reason in decision.of(verdict):
            tier = f"tier {reason.tier} " if reason.tier is not None else ""
            lines.append(f"  [{_VERDICT_STYLE[verdict][0]}]{verdict}[/] {tier}{reason.message}")
    if not decision.reasons:
        lines.append(
            "  [dim]no tier dropped past its measured threshold, and nothing made the "
            "comparison hard to read.[/dim]"
        )
    console.print(Panel("\n".join(lines), title="verdict", border_style=border))
    for clamp in decision.clamped:
        console.print(f"[bold]noise floor held:[/bold] [dim]{clamp}[/dim]")


def _policy(args: argparse.Namespace) -> int:
    """Show the policy in force, or write the derived defaults down."""
    policy = load_policy(_policy_path(args), load_report(_report_path(args)))
    console.rule("[bold]decision policy[/bold]")
    _print_policy(policy)
    if args.write:
        target = _policy_path(args)
        write_policy(target, policy)
        console.print(f"\n[bold green]Wrote {target}.[/bold green]")
        console.print(
            "[dim]Commit it: the thresholds become a reviewed artefact rather than whatever "
            "the last calibration implied. A drop at or inside the measured noise floor can "
            "still never BLOCK, however this file is edited.[/dim]"
        )
    return 0


# Hashes are abbreviated in the header table; a full one is 64 hex characters
# and six of them side by side would push the two output columns off screen.
_SHA256_HEX_LENGTH = 64


def _print_diff_header(comparison: Comparison) -> None:
    """What produced the two sides, so the diff is attributable."""
    before, after = comparison.baseline, comparison.candidate
    table = Table(show_header=True, header_style="bold", title_justify="left")
    table.add_column("")
    table.add_column("baseline")
    table.add_column("candidate")
    table.add_row("run", before.run_id, after.run_id)
    table.add_row("prompt", before.prompt_id, after.prompt_id)
    for label, left, right in (
        ("prompt hash", before.prompt_hash, after.prompt_hash),
        ("model", before.model_snapshot, after.model_snapshot),
        ("judge", before.judge_snapshot or "-", after.judge_snapshot or "-"),
        ("rubric", before.rubric_hash or "-", after.rubric_hash or "-"),
        ("dataset", before.dataset_hash, after.dataset_hash),
        ("git", before.git_sha or "-", after.git_sha or "-"),
    ):
        shorten = _SHA256_HEX_LENGTH in (len(left), len(right))
        changed = left != right
        style = "bold yellow" if changed else "dim"
        cells = [value[:12] if shorten else value for value in (left, right)]
        table.add_row(label, f"[{style}]{cells[0]}[/{style}]", f"[{style}]{cells[1]}[/{style}]")
    console.print(table)


def _judged(score: float | None) -> str:
    """A 1-5 judged score, or a dash when the case carried no reference."""
    return "-" if score is None else f"{score:.0f} / 5"


def _diff_panel(diff: OutputDiff) -> Panel:
    """One case, before and after, with the label it was scored against."""
    titles = {
        CHANGE_BROKEN: "[bold red]BROKE[/bold red]",
        CHANGE_FIXED: "[bold green]FIXED[/bold green]",
        CHANGE_SCORE_DROP: "[bold yellow]SCORE DOWN[/bold yellow]",
        CHANGE_SCORE_GAIN: "[green]score up[/green]",
    }
    lines: list[str] = []
    if diff.expected_category is not None:
        acceptable = (
            f" (also acceptable: {', '.join(diff.acceptable_categories)})"
            if len(diff.acceptable_categories) > 1
            else ""
        )
        lines.append(f"[dim]expected category:[/dim] {diff.expected_category}{acceptable}")
    if diff.category_changed:
        lines.append(
            f"[dim]category:[/dim] [red]{diff.before_category}[/red] -> "
            f"[green]{diff.after_category}[/green]"
        )
    else:
        lines.append(f"[dim]category:[/dim] {diff.before_category} [dim](unchanged)[/dim]")
    if diff.before_score is not None or diff.after_score is not None:
        lines.append(
            f"[dim]judged score:[/dim] {_judged(diff.before_score)} -> {_judged(diff.after_score)}"
        )
    if diff.summary_changed:
        lines.append(f"\n[dim]summary before:[/dim]\n  {diff.before_summary}")
        lines.append(f"[dim]summary after:[/dim]\n  {diff.after_summary}")
    else:
        lines.append(f"\n[dim]summary (unchanged):[/dim]\n  {diff.before_summary}")
    if diff.after_reason:
        lines.append(f"\n[dim]judge on the candidate:[/dim] {diff.after_reason}")
    if diff.in_holdout:
        lines.append("\n[bold yellow]this case is in the locked holdout.[/bold yellow]")
    return Panel(
        "\n".join(lines),
        title=f"{titles[diff.change]}  {diff.example_id}",
        title_align="left",
        border_style="red" if diff.change == CHANGE_BROKEN else "dim",
    )


def _print_flipped(diffs: Sequence[OutputDiff], *, shown: int, total: int) -> None:
    if not diffs:
        console.print("[dim]No case changed verdict or judged score.[/dim]")
        return
    for diff in diffs:
        console.print(_diff_panel(diff))
    if shown < total:
        console.print(
            f"[dim]{shown} of {total} changed case(s) shown; raise --flips to see more.[/dim]"
        )
    holdout = sum(1 for diff in diffs if diff.in_holdout)
    if holdout:
        console.print(
            f"[bold yellow]{holdout} of these are holdout cases.[/bold yellow] [dim]Reading "
            f"them spends a budget that does not refill - the holdout can only tell a real "
            f"improvement from a score that rose on re-read cases while it stays "
            f"unread.[/dim]"
        )


def _tier1_baseline_rate(comparison: Comparison) -> float | None:
    """The baseline's tier-1 pass rate, which the trend band is centred on.

    Centred on the baseline rather than on the latest run: the question a
    reader brings to a trend line is whether a run differs from what is
    pinned, and a band that followed the newest point would answer a different
    question every time it was drawn.
    """
    for item in comparison.category:
        if item.grader_name == GRADER_CATEGORY:
            return item.result.baseline_pass_rate
    return None


def _compare(args: argparse.Namespace) -> int:
    report = load_report(_report_path(args))
    policy = load_policy(_policy_path(args), report)
    with open_store(args.db) as store:
        baseline_id = args.baseline_run
        if baseline_id is None:
            baseline_id = resolve_baseline(store, _baseline_path(args)).run_id
        comparison = compare_runs(
            store,
            baseline_id=baseline_id,
            candidate_id=args.candidate,
            report=report,
            alpha=args.alpha,
            power=args.power,
        )
        examples = _select_examples(args.data_dir, args.split, args.limit)
        analysis = None
        if not args.no_slices:
            analysis = analyse_slices(
                store,
                baseline_id=baseline_id,
                candidate_id=args.candidate,
                examples=examples,
                alpha=args.alpha,
                power=args.power,
                fdr_alpha=args.fdr,
                min_n=args.min_slice_n,
            )
        all_diffs = () if args.no_flips else flipped_outputs(store, comparison, examples=examples)
        # The trend is the one part of the document that is not a function of
        # these two runs, so it is read here, while the store is open. The band
        # drawn around it is the policy's own measured floor rather than a
        # number computed for the chart: a chart that disagreed with the gate
        # about where the floor is would be worse than no chart.
        trend = trend_payload(
            trend_series(
                store,
                limit=args.trend_runs,
                dataset_hash=comparison.candidate.dataset_hash,
                baseline_run_id=baseline_id,
                candidate_run_id=args.candidate,
            ),
            centre=_tier1_baseline_rate(comparison),
            half_width=policy.tier1.noise_floor,
            limit=args.trend_runs,
        )

    diffs = all_diffs[: args.flips]
    decision = decide(comparison, analysis, policy=policy)

    # One document, five renderings. The terminal view, the JSON, the pull
    # request comment, the published HTML page and the Slack alert all read
    # from this, so none of them can disagree with another about what happened
    # - which they would within a release of each other if any of them
    # recomputed a figure.
    document: dict[str, Any] = {
        "verdict": decision.verdict,
        "reasons": [
            {
                "code": reason.code,
                "verdict": reason.verdict,
                "tier": reason.tier,
                "message": reason.message,
            }
            for reason in decision.reasons
        ],
        "noise_floor_held": list(decision.clamped),
        "policy": policy_payload(policy),
        "comparison": comparison_payload(comparison, diffs),
        "slices": None if analysis is None else slice_payload(analysis),
        # The instruments, carried in the document so the page that leads with
        # them is rendering the same record the thresholds were derived from
        # rather than re-reading the calibration file itself.
        "calibration": panel_payload(calibration_panel(report)),
        "trend": trend,
    }
    # `--json-out` writes the document to a file rather than to stdout, and the
    # reason is not convenience. `--json` prints through rich, which wraps to
    # the terminal width and will happily put a newline inside a long string
    # value - producing output that reads fine and is not valid JSON. Anything
    # downstream of this document (`regressor alert`, a workflow step) reads
    # the file.
    for target, render in (
        (args.html, render_report),
        (args.markdown, markdown_diff),
        (args.json_out, lambda payload: json.dumps(payload, indent=2, sort_keys=True) + "\n"),
    ):
        if target is not None:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(render(document), encoding="utf-8")
            console.print(f"[dim]wrote {target}[/dim]")

    if args.json:
        console.print_json(json.dumps(document))
        return EXIT_OK if args.no_gate else decision.exit_code

    # The order is the order a reviewer reads in: the answer, then why, then
    # where. Statistics before the verdict would bury the one line that
    # decides whether to keep reading.
    console.rule("[bold]1. verdict[/bold]")
    _print_decision(decision)
    if args.show_policy:
        console.print()
        _print_policy(policy)
    console.print()
    _print_diff_header(comparison)
    console.print()
    _print_caveats(comparison)

    console.rule("[bold]2. per-tier statistics[/bold]")
    _print_overall(comparison)
    for absent in comparison.thresholds.absent:
        console.print(f"[yellow]no threshold:[/yellow] [dim]{absent}[/dim]")

    if analysis is not None:
        console.rule("[bold]3. per-slice[/bold]")
        # "proportion", not "pp": the column carries `delta_pass_rate`.
        _print_slice_tier(analysis, 1, "proportion")
        console.print()
        _print_slice_tier(analysis, 2, "points")
        _print_slice_warnings(analysis)

    if not args.no_flips:
        console.rule("[bold]4. changed cases[/bold]")
        _print_flipped(diffs, shown=len(diffs), total=len(all_diffs))

    if args.no_gate:
        console.print(
            f"\n[dim]--no-gate: exiting 0 despite {decision.verdict}. The verdict above "
            f"is still the verdict.[/dim]"
        )
        return 0
    return decision.exit_code


# --- alert ------------------------------------------------------------------
#
# Reads the document `compare --json-out` wrote; never recomputes it. The alert
# is the fifth rendering of that one document, and a rendering that recomputed
# a figure could tell Slack something the pull request comment denies.
#
# This command exits 0 when it deliberately sends nothing. A quiet day is the
# normal case, and an alerter that failed the build on it would be a second,
# noisier gate. The only non-zero exits are a document that cannot be read
# (usage) and an alert that was warranted and could not be delivered
# (infrastructure - the measurement happened, the telling did not).

_ACTION_STYLE = {ACTION_FIRED: "bold red", ACTION_DELIVERY_FAILED: "bold red"}


def _print_alert_decision(decision: AlertDecision) -> None:
    style = _ACTION_STYLE.get(decision.action, "yellow")
    console.print(
        f"[{style}]{decision.action}[/{style}] [dim]({decision.verdict})[/dim]  {decision.reason}"
    )
    if not decision.findings:
        console.print("[dim]no measured drop in either tier.[/dim]")
        return
    table = Table(title="findings", title_justify="left", header_style="bold")
    table.add_column("scope")
    table.add_column("effect", justify="right")
    table.add_column("n", justify="right")
    table.add_column("floor", justify="right")
    table.add_column("bucket")
    table.add_column("fires")
    for finding in decision.findings:
        table.add_row(
            finding.scope,
            f"{finding.effect:+.4f} {finding.effect_unit}",
            str(finding.n),
            "-" if finding.floor is None else f"{finding.floor:.4f}",
            finding.bucket,
            "yes" if finding.eligible else f"[dim]no - {finding.ineligible_reason}[/dim]",
        )
    console.print(table)


def _alerts_path(args: argparse.Namespace) -> Path:
    return args.alerts_log if args.alerts_log is not None else default_alerts_path()


def _print_alert_history(path: Path) -> int:
    history = load_alert_log(path)
    if not history:
        console.print(f"[dim]no alert has been evaluated yet ({path} does not exist).[/dim]")
        return 0
    console.print(f"[bold]{len(history)} evaluation(s)[/bold] [dim]{path}[/dim]\n")
    for line in suppression_lines(history):
        console.print(line, highlight=False)
    return 0


def _emit_json(payload: dict[str, Any]) -> None:
    """Print JSON exactly as written.

    `soft_wrap` and `markup=False` on purpose: rich would otherwise wrap a long
    string value onto the next line, which stops the output being parseable,
    and would read square brackets in the text as its own markup.
    """
    console.print(
        json.dumps(payload, indent=2, sort_keys=True), soft_wrap=True, markup=False, highlight=False
    )


def _alert(args: argparse.Namespace) -> int:
    path = _alerts_path(args)
    if args.history:
        return _print_alert_history(path)
    if args.document is None:
        console.print("[red]--document is required (or --history to read the log).[/red]")
        return EXIT_USAGE

    document = load_document(args.document)
    decision = decide_alert(document, load_alert_log(path), window_hours=args.window_hours)
    _print_alert_decision(decision)

    if args.dry_run:
        # Nothing is recorded by a dry run. A recorded dry run would count as
        # an earlier run and could satisfy the two-consecutive-runs rule by
        # itself, which is the opposite of what a rehearsal is for.
        _emit_json(
            {
                "decision": decision_payload(decision),
                "message": slack_message(document, decision, url=report_url(args.report_url)),
            }
        )
        console.print(
            f"\n[dim]--dry-run: nothing was posted and nothing was recorded in {path}.[/dim]"
        )
        return EXIT_OK

    return _deliver_alert(args, document, decision, path)


def _deliver_alert(
    args: argparse.Namespace,
    document: dict[str, Any],
    decision: AlertDecision,
    path: Path,
) -> int:
    # The webhook lives in a gitignored .env locally and in a CI secret
    # otherwise. Loaded here rather than at import, like the provider key, so
    # that importing the CLI in a test never reaches for the filesystem - and
    # only on the delivery path, so a dry run cannot touch it at all.
    load_dotenv(override=False)

    if not decision.should_send:
        append_alert_record(path, record_for(document, decision))
        console.print(f"[dim]recorded in {path}; nothing was posted.[/dim]")
        return EXIT_OK

    if webhook_from_env() is None:
        console.print(
            f"[red]{ENV_WEBHOOK} is not set, and this comparison warrants an alert.[/red]\n"
            f"[dim]The webhook is read from the environment only - there is no flag and no "
            f"config key for it - so set it in the gitignored .env or as a CI secret. "
            f"--dry-run prints the message instead.[/dim]"
        )
        return EXIT_USAGE

    try:
        body = send_alert(document, decision, url=report_url(args.report_url))
    except AlertError as exc:
        # Recorded as a failed delivery rather than as an alert, so the next
        # run is free to say the same thing instead of being deduplicated
        # against a message nobody received.
        append_alert_record(path, record_for(document, decision, action=ACTION_DELIVERY_FAILED))
        console.print(f"[red]{exc}[/red]")
        return EXIT_INFRASTRUCTURE

    append_alert_record(path, record_for(document, decision))
    console.print(f"[green]posted to Slack[/green] [dim]({body or 'no body'})[/dim]")
    return EXIT_OK


# --- baseline pointer -------------------------------------------------------
#
# Reading the pointer and moving it are separate commands on purpose. A single
# command that shows the baseline when given no argument and overwrites it when
# given one puts a destructive action one typo away from an informational one.


def _baseline_path(args: argparse.Namespace) -> Path:
    return args.baseline if args.baseline is not None else default_baseline_path()


def _pointer_panel(pointer: BaselinePointer, *, title: str) -> Panel:
    lines = [
        f"[bold]{pointer.run_id}[/bold]",
        f"prompt     {pointer.prompt_id}  [dim]{pointer.prompt_hash[:12]}[/dim]",
        f"model      {pointer.model_snapshot}",
        f"judge      {pointer.judge_snapshot or '[dim]none - tier 1 only[/dim]'}",
        f"rubric     [dim]{(pointer.rubric_hash or 'none')[:12]}[/dim]",
        f"dataset    [dim]{pointer.dataset_hash[:12]}[/dim]",
        f"git        {pointer.git_sha or '[dim]unknown[/dim]'}",
        f"promoted   {pointer.promoted_at} by {pointer.promoted_by}",
    ]
    if pointer.note:
        lines.append(f"note       {pointer.note}")
    return Panel("\n".join(lines), title=title, title_align="left")


def _baseline(args: argparse.Namespace) -> int:
    """Show the pinned baseline, or say that nothing is pinned."""
    path = _baseline_path(args)
    pointer = load_pointer(path)
    console.rule("[bold]baseline[/bold]")
    if pointer is None:
        console.print(
            f"[yellow]No baseline is pinned ({path} does not exist).[/yellow]\n"
            f"[dim]Promote a run deliberately with `regressor promote <run_id>`. There is no "
            f"automatic baseline: one that moved on its own could not tell a regression from "
            f"a ratchet.[/dim]"
        )
        return 0
    console.print(_pointer_panel(pointer, title=f"pinned in {path}"))

    with open_store(args.db) as store:
        record = store.fetch_run(pointer.run_id)
        if record is None:
            console.print(
                "[yellow]This run is not in the local run log.[/yellow] [dim]Expected on a "
                "fresh clone: the pointer is committed and the log is not. Re-run the pinned "
                "configuration and promote the result, or point --db at the log that holds "
                "it.[/dim]"
            )
            return 0
        drift = pointer.disagreements(record)
        if drift:
            console.print("[bold red]The pointer disagrees with the log:[/bold red]")
            for item in drift:
                console.print(f"  {item}")
            return 1
        _print_grader_tables(store, record)
    return 0


def _print_grader_tables(store: Store, record: RunRecord) -> None:
    """Aggregates for one run, recomputed from its rows."""
    table = Table(title="scores, recomputed from rows", title_justify="left", header_style="bold")
    table.add_column("grader")
    table.add_column("tier", justify="right")
    table.add_column("n", justify="right")
    table.add_column("value", justify="right")
    for aggregate in store.aggregate(record.run_id):
        spec_for = REGISTRY.get(aggregate.grader_name)
        if spec_for is None or spec_for.kind != "quality":
            continue
        value = (
            f"{aggregate.pass_rate * 100:.1f}%"
            if spec_for.unit == "ratio"
            else f"{aggregate.mean_score:.2f} / 5"
        )
        table.add_row(aggregate.grader_name, str(spec_for.tier), str(aggregate.n), value)
    console.print(table)


def _promotion_delta(store: Store, outgoing: str, incoming: str) -> None:
    """What the promoter is accepting, measured rather than asserted.

    This is the whole reason `promote` is interactive. "Deliberate" means the
    person saw the tier-1 and tier-2 movement they are about to make
    production; a confirmation prompt with no numbers behind it is a formality.
    """
    try:
        comparison = compare_runs(store, baseline_id=outgoing, candidate_id=incoming)
    except ComparisonError as exc:
        console.print(f"[yellow]No comparison against the outgoing baseline: {exc}[/yellow]")
        return

    for item in comparison.category:
        result = item.result
        console.print(
            f"  tier {item.tier} {item.grader_name}: "
            f"{result.baseline_pass_rate * 100:.1f}% -> {result.candidate_pass_rate * 100:.1f}% "
            f"([bold]{result.delta_pass_rate * 100:+.1f}pp[/bold], "
            f"{result.delta_cases:+d} case(s)), "
            f"b={result.newly_broken} c={result.newly_fixed}, p={result.p_value:.4f}"
        )
        if result.discordant == 0:
            console.print("    [dim]no case changed verdict.[/dim]")
        elif result.underpowered:
            # "Underpowered" and "nothing moved" are different findings and the
            # phrasing has to keep them apart: zero flips is not a dataset that
            # was too small to see a change, it is the absence of one.
            console.print(
                f"    [dim]{result.discordant} discordant pair(s): fewer than the "
                f"{result.min_flips_for_significance} needed to reach significance at "
                f"all, so 'not significant' describes the dataset here, not the "
                f"change.[/dim]"
            )
        if item.newly_broken:
            console.print(f"    [yellow]newly broken: {', '.join(item.newly_broken)}[/yellow]")

    summary = comparison.summary
    if summary is not None and summary.result is not None:
        tier2 = summary.result
        console.print(
            f"  tier {summary.tier} {summary.grader_name}: "
            f"{tier2.baseline_mean:.2f} -> {tier2.candidate_mean:.2f} "
            f"([bold]{tier2.mean_difference:+.3f}[/bold] points, 95% CI "
            f"[{tier2.ci_low:+.3f}, {tier2.ci_high:+.3f}]), "
            f"{summary.cases_worse} worse / {summary.cases_better} better"
        )
    elif summary is not None and summary.absent_reason is not None:
        console.print(f"  [dim]tier 2: {summary.absent_reason}[/dim]")

    for caveat in comparison.caveats:
        console.print(f"  [yellow]{caveat.code}:[/yellow] [dim]{caveat.message}[/dim]")


def _promote(args: argparse.Namespace) -> int:
    """Move the baseline pointer, deliberately and with attribution."""
    path = _baseline_path(args)
    current = load_pointer(path)

    with open_store(args.db) as store:
        record = assert_promotable(store, args.run_id)

        if current is not None and current.run_id == record.run_id:
            console.print(
                f"[green]{record.run_id} is already the pinned baseline.[/green] "
                f"[dim]Nothing was written.[/dim]"
            )
            return 0

        console.rule("[bold]promote[/bold]")
        if current is None:
            console.print(
                "[dim]Nothing is pinned yet, so there is no outgoing baseline to compare "
                "against.[/dim]\n"
            )
        else:
            console.print(_pointer_panel(current, title="outgoing"))
        console.print(
            _pointer_panel(
                BaselinePointer.from_run(record, promoted_by="(pending)"), title="incoming"
            )
        )

        if current is not None:
            console.print("[bold]what this promotion accepts[/bold]")
            _promotion_delta(store, current.run_id, record.run_id)
            console.print()

        promoted_by = args.by or git_user_name() or ""
        if not promoted_by:
            promoted_by = Prompt.ask("[bold]promoted_by[/bold]")
        note = args.note
        if note is None and not args.yes:
            note = _ask_optional("note", "blank for none")

        if not args.yes and not Confirm.ask(f"pin {record.run_id} as production?", default=False):
            console.print("[yellow]Nothing was written.[/yellow]")
            return 1

        pointer = promote(
            store,
            record.run_id,
            path=path,
            promoted_by=promoted_by,
            note=note,
        )

    console.print(f"[bold green]Pinned {pointer.run_id} in {path}.[/bold green]")
    console.print(
        "[dim]Commit this file: the pointer is the reviewable record of what production "
        "is, and it is only useful to anyone else once it is pushed.[/dim]"
    )
    return 0


def _add_report_flag(target: argparse.ArgumentParser) -> None:
    target.add_argument(
        "--report",
        type=Path,
        default=None,
        help=f"where to merge the result (default: ./{REPORT_RELPATH})",
    )


def _add_db_flag(target: argparse.ArgumentParser) -> None:
    target.add_argument(
        "--db",
        type=Path,
        default=None,
        help=f"run database to read (default: ./{DEFAULT_DB_RELPATH})",
    )


def _add_calibration_dir_flag(target: argparse.ArgumentParser) -> None:
    target.add_argument(
        "--calibration-dir",
        type=Path,
        default=None,
        help="directory holding human_labels.jsonl (default: ./data/calibration)",
    )


def _add_dataset_commands(
    subparsers: "argparse._SubParsersAction[argparse.ArgumentParser]",
) -> None:
    dataset_parser = subparsers.add_parser("dataset", help="author and check the golden dataset")
    dataset_sub = dataset_parser.add_subparsers(dest="dataset_command")

    validate_parser = dataset_sub.add_parser("validate", help="check the golden dataset")
    validate_parser.add_argument(
        "--secondary",
        action="store_true",
        help="also validate the secondary annotation file",
    )

    add_parser = dataset_sub.add_parser("add", help="author one new example interactively")
    add_parser.add_argument(
        "--secondary",
        action="store_true",
        help="record a second annotator's independent label for an existing example",
    )
    add_parser.add_argument(
        "--annotator",
        default=None,
        help="pre-fill annotator_id",
    )
    add_parser.add_argument(
        "--count",
        type=int,
        default=1,
        help=(
            "author this many cases in one sitting (default: 1). Stops early on a "
            "declined preview, on Ctrl-C, or when nothing is left to annotate"
        ),
    )


def _add_run_command(subparsers: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    run_parser = subparsers.add_parser("run", help="evaluate a prompt over the golden dataset")
    source = run_parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--prompt",
        help="prompt id to evaluate, i.e. the basename of a file in prompts/",
    )
    source.add_argument(
        "--from-baseline",
        action="store_true",
        help=(
            "re-run the configuration the pinned baseline names, verifying that it still "
            "hashes to what was promoted"
        ),
    )
    run_parser.add_argument(
        "--emit-run-id",
        type=Path,
        default=None,
        help="write this run's id to a file, for a later `compare --baseline-run`",
    )
    _add_baseline_flag(run_parser)
    run_parser.add_argument(
        "--prompts-dir",
        type=Path,
        default=None,
        help="directory holding prompt YAML (default: ./prompts)",
    )
    run_parser.add_argument(
        "--split",
        choices=SPLIT_CHOICES,
        default="dev",
        help=(
            "which cases to evaluate (default: dev). The holdout is locked and answers its "
            "one question only while it stays unread"
        ),
    )
    run_parser.add_argument(
        "--samples",
        type=int,
        default=1,
        help=(
            "times to run each case (default: 1). More than one measures run-to-run "
            "variance, which is what a tier-2 threshold has to be justified against"
        ),
    )
    run_parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=f"concurrent cases in flight (default: {DEFAULT_CONCURRENCY})",
    )
    run_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "evaluate only the first N cases of the split, for a cheap smoke run. A limited "
            "run records a different dataset hash and is not comparable to a full one"
        ),
    )
    run_parser.add_argument(
        "--no-cache",
        action="store_true",
        help="ignore stored responses and call the provider for every case",
    )
    run_parser.add_argument(
        "--budget-usd",
        type=float,
        default=None,
        help="abort the run once projected spend would pass this ceiling",
    )
    run_parser.add_argument(
        "--no-judge",
        action="store_true",
        help="skip tier 2 entirely and record only the deterministic graders",
    )
    run_parser.add_argument(
        "--judge-snapshot",
        default=None,
        help="pinned judge snapshot, separate from the model under test",
    )
    run_parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help=f"where to record the run (default: ./{DEFAULT_DB_RELPATH})",
    )
    run_parser.add_argument(
        "--note",
        default=None,
        help="free-text note recorded on the run, e.g. what this run was testing",
    )
    run_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the plan and the cost estimate, then exit without calling anything",
    )


def _add_calibrate_commands(
    subparsers: "argparse._SubParsersAction[argparse.ArgumentParser]",
) -> None:
    calibrate_parser = subparsers.add_parser(
        "calibrate", help="measure how much the measurements themselves can be trusted"
    )
    calibrate_sub = calibrate_parser.add_subparsers(dest="calibrate_command")

    judge_parser = calibrate_sub.add_parser(
        "judge", help="agreement between the LLM judge and human labels"
    )
    judge_parser.add_argument(
        "--run",
        default=None,
        help="run to calibrate against (default: the latest completed judged run)",
    )
    judge_parser.add_argument(
        "--labeller",
        default=None,
        help=(
            "whose labels to compare the judge against. Required once more than one person "
            "has scored summaries: pooling two would weight the double-labelled ones"
        ),
    )
    _add_db_flag(judge_parser)
    _add_calibration_dir_flag(judge_parser)
    _add_report_flag(judge_parser)

    summaries_parser = calibrate_sub.add_parser(
        "summaries", help="agreement between two people scoring the same summaries"
    )
    summaries_parser.add_argument(
        "--labellers",
        default=None,
        help=(
            "the two ids to compare, comma separated. Optional while exactly two people "
            "have scored summaries; required once there are more"
        ),
    )
    _add_calibration_dir_flag(summaries_parser)
    _add_report_flag(summaries_parser)

    annotators_parser = calibrate_sub.add_parser(
        "annotators", help="agreement between the primary and secondary annotator"
    )
    _add_report_flag(annotators_parser)

    noise_parser = calibrate_sub.add_parser(
        "noise-floor", help="spread of an unchanged config over repeated runs"
    )
    noise_parser.add_argument("--prompt", required=True, help="prompt id to repeat")
    noise_parser.add_argument(
        "--prompts-dir", type=Path, default=None, help="directory holding prompt YAML"
    )
    noise_parser.add_argument(
        "--runs",
        type=int,
        default=10,
        help="how many times to repeat the unchanged config (default: 10)",
    )
    noise_parser.add_argument(
        "--split", choices=SPLIT_CHOICES, default="dev", help="which cases to evaluate"
    )
    noise_parser.add_argument(
        "--limit", type=int, default=None, help="first N cases only, for a cheaper floor"
    )
    noise_parser.add_argument(
        "--concurrency", type=int, default=DEFAULT_CONCURRENCY, help="cases in flight per repeat"
    )
    noise_parser.add_argument(
        "--budget-usd",
        type=float,
        default=None,
        help="total ceiling across every repeat, divided evenly between them",
    )
    noise_parser.add_argument(
        "--no-judge", action="store_true", help="measure the tier-1 floor only"
    )
    noise_parser.add_argument("--judge-snapshot", default=None, help="pinned judge snapshot")
    noise_parser.add_argument(
        "--dry-run", action="store_true", help="print the plan and the estimate, then stop"
    )
    noise_parser.add_argument(
        "--check-drift",
        action="store_true",
        help=(
            "compare the fresh floor against the committed one and report drift, without "
            "overwriting it"
        ),
    )
    _add_db_flag(noise_parser)
    _add_report_flag(noise_parser)

    mde_parser = calibrate_sub.add_parser(
        "mde", help="smallest change each tier could actually detect"
    )
    mde_parser.add_argument(
        "--run", default=None, help="run supplying the baseline (default: the latest completed)"
    )
    mde_parser.add_argument(
        "--n", type=int, default=None, help="override the case count for tier 1"
    )
    mde_parser.add_argument(
        "--pass-rate", type=float, default=None, help="override the observed tier-1 pass rate"
    )
    mde_parser.add_argument(
        "--discordant-rate",
        type=float,
        default=None,
        help="measured proportion of cases that flip between two runs; defaults to "
        "2p(1-p), which describes an unrelated system rather than the next revision "
        "of this prompt",
    )
    mde_parser.add_argument(
        "--judge-sd",
        type=float,
        default=None,
        help="override the judged-score run-to-run sd (default: the measured noise floor)",
    )
    mde_parser.add_argument("--alpha", type=float, default=ALPHA, help="significance level")
    mde_parser.add_argument("--power", type=float, default=POWER, help="target power")
    _add_db_flag(mde_parser)
    _add_report_flag(mde_parser)


def _add_label_command(subparsers: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    label_parser = subparsers.add_parser(
        "label", help="score judged summaries by hand, blind to the judge's score"
    )
    label_parser.add_argument(
        "--run", default=None, help="run whose summaries to label (default: the latest judged)"
    )
    label_parser.add_argument("--labeller", default=None, help="pre-fill labeller_id")
    label_parser.add_argument(
        "--limit", type=int, default=None, help="label at most N summaries this sitting"
    )
    _add_db_flag(label_parser)
    _add_calibration_dir_flag(label_parser)


def _add_compare_command(
    subparsers: "argparse._SubParsersAction[argparse.ArgumentParser]",
) -> None:
    parser = subparsers.add_parser(
        "compare", help="paired comparison of a candidate run against the baseline"
    )
    parser.add_argument("candidate", help="the candidate run id")
    parser.add_argument(
        "--baseline-run",
        default=None,
        help="compare against this run instead of the pinned baseline",
    )
    parser.add_argument(
        "--split",
        choices=("dev", "holdout", "all"),
        default="dev",
        help="which cases define the slices",
    )
    parser.add_argument("--limit", type=int, default=None, help="first N cases only")
    parser.add_argument(
        "--alpha", type=float, default=ALPHA, help="significance level for each test"
    )
    parser.add_argument("--power", type=float, default=POWER, help="power target for the MDE")
    parser.add_argument(
        "--fdr",
        type=float,
        default=FDR_ALPHA,
        help="false discovery rate for the across-slice correction",
    )
    parser.add_argument(
        "--min-slice-n",
        type=int,
        default=MIN_SLICE_N,
        help="below this many paired cases a slice is flagged underpowered",
    )
    parser.add_argument("--no-slices", action="store_true", help="whole-dataset comparison only")
    parser.add_argument(
        "--no-gate",
        action="store_true",
        help="always exit 0, whatever the verdict (the verdict is still printed)",
    )
    parser.add_argument("--show-policy", action="store_true", help="print the thresholds in force")
    parser.add_argument(
        "--flips",
        type=int,
        default=20,
        help="how many changed cases to show before and after (default: 20)",
    )
    parser.add_argument(
        "--no-flips", action="store_true", help="omit the per-case before/after section"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit the whole diff as one JSON document instead of rendering it",
    )
    parser.add_argument(
        "--markdown",
        type=Path,
        default=None,
        help="also write the diff as markdown, for a pull request comment",
    )
    parser.add_argument(
        "--html",
        type=Path,
        nargs="?",
        const=HTML_REPORT_RELPATH,
        default=None,
        help=(
            f"also write the full report as a self-contained HTML page "
            f"(bare --html writes ./{HTML_REPORT_RELPATH.as_posix()})"
        ),
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="also write the whole diff as one JSON file, for `regressor alert` to read",
    )
    parser.add_argument(
        "--trend-runs",
        type=int,
        default=TREND_RUNS,
        help=f"how many past runs the HTML report's trend chart plots (default: {TREND_RUNS})",
    )
    _add_policy_flag(parser)
    _add_db_flag(parser)
    _add_report_flag(parser)
    _add_baseline_flag(parser)


def _add_alert_command(
    subparsers: "argparse._SubParsersAction[argparse.ArgumentParser]",
) -> None:
    parser = subparsers.add_parser(
        "alert",
        help="post a confirmed regression to Slack (BLOCK, or WARN twice in a row)",
    )
    parser.add_argument(
        "--document",
        type=Path,
        default=None,
        help="the comparison document written by `compare --json-out`",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the decision and the Block Kit message to stdout; post nothing, record nothing",
    )
    parser.add_argument(
        "--history",
        action="store_true",
        help="print every past evaluation and why it sent or did not send",
    )
    parser.add_argument(
        "--window-hours",
        type=float,
        default=DEFAULT_SUPPRESSION_HOURS,
        help=(
            f"suppress repeats of the same finding for this long "
            f"(default: {DEFAULT_SUPPRESSION_HOURS:g}). Unlike the thresholds this is a "
            f"convention, not a measurement"
        ),
    )
    parser.add_argument(
        "--report-url",
        default=None,
        help="link to put in the message (default: the GitHub Actions run, when in CI)",
    )
    parser.add_argument(
        "--alerts-log",
        type=Path,
        default=None,
        help=f"where past evaluations are recorded (default: ./{ALERTS_RELPATH.as_posix()})",
    )
    # There is deliberately no flag for the webhook URL. It is a credential and
    # comes from $SLACK_WEBHOOK_URL only: an option would put it in shell
    # history, in a CI log's command echo, and in the process table. A test
    # greps the package to keep it that way.


def _add_policy_flag(target: argparse.ArgumentParser) -> None:
    target.add_argument(
        "--policy",
        type=Path,
        default=None,
        help=f"decision policy file (default: ./{POLICY_RELPATH.as_posix()})",
    )


def _add_policy_command(
    subparsers: "argparse._SubParsersAction[argparse.ArgumentParser]",
) -> None:
    parser = subparsers.add_parser(
        "policy", help="show the decision thresholds, derived from the measured noise floor"
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="write the effective policy to the config file so it can be reviewed",
    )
    _add_report_flag(parser)
    _add_policy_flag(parser)


def _add_baseline_commands(
    subparsers: "argparse._SubParsersAction[argparse.ArgumentParser]",
) -> None:
    show = subparsers.add_parser("baseline", help="show the pinned production baseline")
    _add_db_flag(show)
    _add_baseline_flag(show)

    promote_parser = subparsers.add_parser(
        "promote", help="pin a run as the production baseline (never automatic)"
    )
    promote_parser.add_argument("run_id", help="the run to pin")
    promote_parser.add_argument(
        "--by", default=None, help="who is promoting (default: git config user.name)"
    )
    promote_parser.add_argument("--note", default=None, help="why this run is being promoted")
    promote_parser.add_argument(
        "--yes",
        action="store_true",
        help="skip the confirmation prompt - for scripts, not for people",
    )
    _add_db_flag(promote_parser)
    _add_baseline_flag(promote_parser)


def _add_baseline_flag(target: argparse.ArgumentParser) -> None:
    target.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help=f"baseline pointer file (default: ./{BASELINE_RELPATH.as_posix()})",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="regressor", description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="directory holding the golden JSONL files (default: ./data/golden)",
    )
    # Not required: the container smoke check runs `python -m regressor` with no
    # arguments and must exit 0, so a bare invocation prints status instead.
    subparsers = parser.add_subparsers(dest="command")

    # Grouped under `dataset` so later sessions can add sibling groups - `run`,
    # `baseline`, `report` - without the top level becoming a flat pile of verbs.
    _add_dataset_commands(subparsers)
    _add_run_command(subparsers)
    _add_calibrate_commands(subparsers)
    _add_label_command(subparsers)
    _add_baseline_commands(subparsers)
    _add_compare_command(subparsers)
    _add_policy_command(subparsers)
    _add_alert_command(subparsers)
    return parser


def _print_status() -> None:
    console.print(f"[bold]regressor {__version__}[/bold]")
    console.print("golden dataset tooling is available:\n")
    console.print("  regressor dataset validate [--secondary]   check the dataset")
    console.print("  regressor dataset add [--secondary]        author one example")
    console.print("  regressor run --prompt <id>                evaluate a prompt")
    console.print("  regressor calibrate judge|annotators       check the graders")
    console.print("  regressor calibrate noise-floor|mde        check the sensitivity")
    console.print("  regressor label                            score summaries by hand")
    console.print("  regressor baseline                         show the pinned baseline")
    console.print("  regressor promote <run_id>                 pin a run as production")
    console.print("  regressor policy [--write]                 show the decision thresholds")
    console.print("  regressor compare <run_id>                 diff against the baseline")
    console.print("  regressor alert --document <path>          post a confirmed regression")
    console.print(
        "\n[dim]`compare` exits 1 on BLOCK and 0 otherwise; --json emits the whole diff as "
        "one document. Promotion is never automatic: the pointer moves only when a person "
        "runs `promote`. `alert` fires on BLOCK, or on a WARN two consecutive runs agree "
        "on, and reads $SLACK_WEBHOOK_URL from the environment only.[/dim]"
    )


def _target_file(args: argparse.Namespace) -> Path:
    """The file a sitting appends to, named so a stopped sitting says where its work went."""
    return secondary_path(args.data_dir) if args.secondary else dataset_path(args.data_dir)


def _add_repeatedly(args: argparse.Namespace) -> int:
    """Author `--count` cases in one sitting.

    Thirty secondary annotations used to mean typing the command thirty times,
    which is the kind of friction that makes a second annotator stop at twelve -
    and an agreement figure over twelve cases is not worth the favour asked.

    Each case is written as it is confirmed, so stopping early keeps everything
    already entered. A declined preview ends the sitting rather than skipping to
    the next case: it usually means the annotator wants to stop, and anyone who
    only wanted to discard one case can simply run the command again.

    Stopping is handled here rather than at the top level, because only this loop
    knows how much of the sitting survived. The generic handler used to answer an
    interrupt with "Nothing was written", which is true of the case in progress
    and false of every case already appended - the most alarming possible way to
    be wrong at the moment somebody stops a long sitting.

    EOFError is caught beside KeyboardInterrupt because Ctrl-D is the other way
    a person leaves a prompt, and `_ask_multiline` already treats it as an
    ordinary terminator. Uncaught, it ended a sitting with a rich traceback -
    which looks like the tool losing the work rather than keeping it.
    """
    count = max(1, args.count)
    written = 0
    interrupted = False
    for position in range(1, count + 1):
        if count > 1:
            console.print(f"\n[dim]case {position} of {count} this sitting[/dim]")
        try:
            code = (
                _add_secondary(args.data_dir, args.annotator)
                if args.secondary
                else _add_primary(args.data_dir, args.annotator)
            )
        except (KeyboardInterrupt, EOFError):
            interrupted = True
            break
        if code != 0:
            break
        written += 1

    if interrupted:
        console.print("\n[yellow]Interrupted. The case in progress was discarded.[/yellow]")
    if count > 1 or interrupted:
        console.print(f"[bold]Wrote {written} of {count} requested.[/bold]")
        if written:
            console.print(f"[dim]They are in {_target_file(args)}.[/dim]")
        if args.secondary and written:
            console.print(
                "[dim]Next: regressor calibrate annotators - measures how often the two "
                "annotators agree, which is the ceiling on every tier-1 number.[/dim]"
            )
    if interrupted:
        return EXIT_INTERRUPTED
    return 0 if written else 1


def _dispatch_dataset(args: argparse.Namespace) -> int:
    if args.dataset_command == "validate":
        return _validate(args.data_dir, include_secondary=args.secondary)
    if args.dataset_command == "add":
        return _add_repeatedly(args)
    console.print("[red]Pick a dataset command: validate or add.[/red]")
    return 2


def _dispatch_calibrate(args: argparse.Namespace) -> int:
    if args.calibrate_command == "judge":
        return _calibrate_judge(args)
    if args.calibrate_command == "annotators":
        return _calibrate_annotators(args)
    if args.calibrate_command == "summaries":
        return _calibrate_summaries(args)
    if args.calibrate_command == "noise-floor":
        return _calibrate_noise_floor(args)
    if args.calibrate_command == "mde":
        return _calibrate_mde(args)
    console.print(
        "[red]Pick a calibration: judge, summaries, annotators, noise-floor or mde.[/red]"
    )
    return 2


# A table rather than a chain of ifs: the top level now has six verbs, and a
# chain long enough to trip the return-count lint is also long enough that a
# missing branch stops being obvious.
_COMMANDS: dict[str, Callable[[argparse.Namespace], int]] = {
    "dataset": _dispatch_dataset,
    "run": _run,
    "calibrate": _dispatch_calibrate,
    "label": _label,
    "baseline": _baseline,
    "promote": _promote,
    "compare": _compare,
    "policy": _policy,
    "alert": _alert,
}


def _dispatch(args: argparse.Namespace) -> int:
    handler = _COMMANDS.get(args.command)
    if handler is None:
        console.print(f"[red]Unknown command {args.command!r}[/red]")
        return 2
    return handler(args)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command is None:
        _print_status()
        return 0

    try:
        return _dispatch(args)
    except (
        DatasetError,
        CalibrationError,
        PromptError,
        PricingError,
        RunnerError,
        BaselineError,
        ComparisonError,
        PolicyError,
        AlertError,
    ) as exc:
        # Every one of these means an input was wrong - a missing prompt file, an
        # unpriced model under a ceiling, a run id that is not there. They are
        # reported identically because the user's next move is the same: fix the
        # argument. Only unexpected failures are left to raise.
        console.print(f"[red]{exc}[/red]")
        return 1
    except MissingCredentialsError as exc:
        # Raised before any call is made and before a run row is written, so
        # nothing is recorded. Exit 3 rather than 1: the measurement did not
        # happen, which is the same answer CI gets from a fork pull request
        # that is withheld the secret, and `.github/exit-triage.sh` already
        # reports that as infrastructure rather than as a regression.
        console.print(f"[red]{exc}[/red]")
        return EXIT_INFRASTRUCTURE
    except (KeyboardInterrupt, EOFError):
        # Deliberately makes no claim about what was written. It is not true of
        # every command: a sitting appends each case as it is confirmed and a run
        # commits its rows as they are produced, both so that stopping half way
        # keeps what was already paid for. A handler this far from the work
        # cannot know what survived, and guessing wrong in the reassuring
        # direction is how somebody re-enters an hour of labelling.
        console.print("\n[yellow]Interrupted.[/yellow]")
        return EXIT_INTERRUPTED


if __name__ == "__main__":
    sys.exit(main())
