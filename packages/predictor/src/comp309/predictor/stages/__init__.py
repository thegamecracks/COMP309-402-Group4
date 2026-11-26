"""The ordered stage registry.

Each stage lives in its own module and is added here with its registry entry.
This tuple is the only place stage order is defined; ``cli.py`` reads it.
"""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Stage:
    """One runnable pipeline stage."""

    name: str
    """The command-line name used to run this stage."""
    description: str
    """A one line description of the stage."""
    run: Callable[[], None]
    """The stage's entry point."""


STAGES: tuple[Stage, ...] = ()
"""Stages 1-6 in pipeline order. Stage 7 (serve) is the API, not a stage."""
