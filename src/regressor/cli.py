"""Command line tools for authoring and checking the golden dataset.

Two commands, both operating on the JSONL files in `data/golden/`:

    uv run regressor dataset validate
    uv run regressor dataset add

The `add` flow exists so that cases are entered against the schema rather than
hand-written into JSONL, where a mistyped field name or an unregistered slice
tag would only surface much later as an unexplained score movement.
"""

import argparse
import sys
from pathlib import Path
from typing import Any, cast

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table

from regressor import __version__
from regressor.contracts import CATEGORIES, Category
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
    return parser


def _print_status() -> None:
    console.print(f"[bold]regressor {__version__}[/bold]")
    console.print("golden dataset tooling is available:\n")
    console.print("  regressor dataset validate [--secondary]   check the dataset")
    console.print("  regressor dataset add [--secondary]        author one example")
    console.print("\n[dim]The eval runner arrives in a later session.[/dim]")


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
