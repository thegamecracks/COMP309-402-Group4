"""The ordered stage registry.

Each stage lives in its own module and is added here with its registry entry.
This tuple is the only place stage order is defined; ``cli.py`` reads it.
"""

from collections.abc import Callable
from dataclasses import dataclass

from comp309.predictor.stages.clean import run as run_clean
from comp309.predictor.stages.evaluate import run as run_evaluate
from comp309.predictor.stages.explore import run as run_explore
from comp309.predictor.stages.features import run as run_features
from comp309.predictor.stages.split import run as run_split
from comp309.predictor.stages.train import run as run_train

__all__ = ("STAGES", "Stage")


@dataclass(frozen=True)
class Stage:
    """One runnable pipeline stage."""

    name: str
    """The command-line name used to run this stage."""
    description: str
    """A one line description of the stage."""
    run: Callable[[], None]
    """The stage's entry point."""


STAGES: tuple[Stage, ...] = (
    Stage(
        name="explore",
        description="Statistics and figures from the raw snapshot into figures/.",
        run=run_explore,
    ),
    Stage(
        name="clean",
        description="The frozen modelling frame into data/processed/.",
        run=run_clean,
    ),
    Stage(
        name="features",
        description="The model inputs, both labels, and the row key into data/processed/.",
        run=run_features,
    ),
    Stage(
        name="split",
        description="The stratified training and locked test partitions into data/processed/.",
        run=run_split,
    ),
    Stage(
        name="train",
        description="The fitted model bundles and training-side validation scores into models/.",
        run=run_train,
    ),
    Stage(
        name="evaluate",
        description="Every bundle's locked-test scores, the report, and the served registry.",
        run=run_evaluate,
    ),
)
"""Stages 1-6 in pipeline order. Stage 7 (serve) is the API, not a stage."""
