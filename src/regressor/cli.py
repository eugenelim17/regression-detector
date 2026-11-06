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
import sys
from pathlib import Path
from typing import Any, cast

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.prompt import Confirm, Prompt
from rich.table import Table

from regressor import __version__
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
from regressor.pricing import PricingError
from regressor.prompts import PromptError, load_prompt_by_id
from regressor.runner import (
    DEFAULT_CONCURRENCY,
    RunnerConfig,
    RunnerError,
    RunSummary,
    estimate_run_cost_usd,
    run_eval,
)
from regressor.store import (
    DEFAULT_DB_RELPATH,
    GraderAggregate,
    Store,
    default_db_path,
    open_store,
)

console = Console()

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

    try:
        config = load_prompt_by_id(args.prompt, args.prompts_dir)
    except PromptError as exc:
        console.print(f"[red]{exc}[/red]")
        return 1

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

    return _execute(config, examples, settings, db_path)


def _execute(
    config: PromptConfig,
    examples: tuple[GoldenExample, ...],
    settings: RunnerConfig,
    db_path: Path | None,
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
    if summary.aborted_reason is not None:
        console.print(
            f"[bold red]Run aborted: {summary.aborted_reason}[/bold red]\n"
            f"[yellow]{summary.units_completed} of {summary.units_planned} case-sample(s) "
            f"were graded. The rows already produced are on disk, but a partial run is not "
            f"comparable to a full baseline.[/yellow]"
        )
        return 1

    console.print("[bold green]Run complete.[/bold green]")
    return 0


# --- entry point ------------------------------------------------------------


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

    run_parser = subparsers.add_parser("run", help="evaluate a prompt over the golden dataset")
    run_parser.add_argument(
        "--prompt",
        required=True,
        help="prompt id to evaluate, i.e. the basename of a file in prompts/",
    )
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
    return parser


def _print_status() -> None:
    console.print(f"[bold]regressor {__version__}[/bold]")
    console.print("golden dataset tooling is available:\n")
    console.print("  regressor dataset validate [--secondary]   check the dataset")
    console.print("  regressor dataset add [--secondary]        author one example")
    console.print("  regressor run --prompt <id>                evaluate a prompt")
    console.print(
        "\n[dim]Baseline comparison, the run report and Slack alerting arrive in a "
        "later session.[/dim]"
    )


def _dispatch_dataset(args: argparse.Namespace) -> int:
    if args.dataset_command == "validate":
        return _validate(args.data_dir, include_secondary=args.secondary)
    if args.dataset_command == "add":
        if args.secondary:
            return _add_secondary(args.data_dir, args.annotator)
        return _add_primary(args.data_dir, args.annotator)
    console.print("[red]Pick a dataset command: validate or add.[/red]")
    return 2


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "dataset":
        return _dispatch_dataset(args)
    if args.command == "run":
        return _run(args)
    console.print(f"[red]Unknown command {args.command!r}[/red]")
    return 2


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command is None:
        _print_status()
        return 0

    try:
        return _dispatch(args)
    except DatasetError as exc:
        console.print(f"[red]{exc}[/red]")
        return 1
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted. Nothing was written.[/yellow]")
        return 130


if __name__ == "__main__":
    sys.exit(main())
