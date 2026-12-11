"""The figure style both figure-writing stages share.

Stage 1 and stage 6 draw the same kind of chart, so the style lives here rather than
in whichever stage needed it first: a reader comparing an exploration figure with an
evaluation figure should not be able to tell which stage drew it.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

__all__ = ("apply_style", "save")


def apply_style() -> None:
    """Set the figure style both stages draw with."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "savefig.dpi": 200,
        },
    )


def save(figure: Figure, path: Path) -> Path:
    """Write one figure to ``path`` and close it, so a long run does not leak figures."""
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path
