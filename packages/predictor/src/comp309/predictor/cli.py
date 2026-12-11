"""Run the predictor pipeline stages from the repository root."""

import argparse
import logging
from collections.abc import Sequence

from comp309.lib.logging import console, setup_logging
from comp309.predictor.stages import STAGES, Stage
from rich.table import Table

__all__ = ("main",)

log = logging.getLogger(__name__)


def main(argv: Sequence[str] | None = None, *, stages: Sequence[Stage] = STAGES) -> None:
    """Run one stage by name, run the chain with ``--all``, or list the stages."""
    setup_logging(root_level=logging.INFO, project_level=logging.DEBUG)

    parser = _parser()
    args = parser.parse_args(argv)

    if args.all:
        for stage in stages:
            _run_stage(stage)
        return

    if args.stage is None:
        _list_stages(stages)
        return

    selected = next((stage for stage in stages if stage.name == args.stage), None)
    if selected is None:
        parser.error(f"unknown stage: {args.stage}")

    _run_stage(selected)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    stage_group = parser.add_mutually_exclusive_group()
    stage_group.add_argument(
        "stage",
        nargs="?",
        metavar="STAGE",
        help="stage to run (or list stages if not passed)",
    )
    stage_group.add_argument(
        "--all",
        action="store_true",
        help="run every stage in order",
    )
    return parser


def _list_stages(stages: Sequence[Stage]) -> None:
    if not stages:
        console.print("No stages registered.")
        return

    table = Table(title="Available pipeline stages:", title_justify="left")
    table.add_column("Stage", style="green", no_wrap=True)
    table.add_column("Description")
    for stage in stages:
        table.add_row(stage.name, stage.description)
    console.print(table)
    console.print("To run one stage, type in the name of that stage.")
    console.print("To run all stages in order, use the [yellow]--all[/] flag.")
    console.print(
        "Keep in mind the [yellow]train[/] stage runs on [red]all physical CPU cores[/] "
        "and may use [red]3GiB+[/] of RAM.",
    )


def _run_stage(stage: Stage) -> None:
    log.info("Running %s...", stage.name)
    stage.run()
