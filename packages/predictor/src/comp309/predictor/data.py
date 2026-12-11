"""Locate and load the committed raw snapshot.

The pipeline runs from the repository root (``docs/build/layout.md``), so the
snapshot directory is resolved from the working directory rather than from this
module's location: the workspace installs its members editable, but a built
wheel would silently point somewhere else.
"""

from pathlib import Path
from typing import Final

import pandas as pd

__all__ = ("SNAPSHOT_GLOB", "load_raw", "raw_dir")

SNAPSHOT_GLOB: Final = "Traffic_Collisions_Open_Data_*.csv*"
"""Matches the committed snapshot gzipped or plain (``dataset.md`` §1)."""


def raw_dir() -> Path:
    """Return ``data/raw``, failing with a pointer to the layout contract."""
    candidate = Path.cwd() / "data" / "raw"
    if not candidate.is_dir():
        raise RuntimeError(
            f"data/raw not found at {candidate}; run from the repository root "
            "(docs/build/layout.md)",
        )
    return candidate


def load_raw() -> pd.DataFrame:
    """Load the collision snapshot as pandas reads it, without dtype hints.

    The dtypes this read produces are ``dataset.md`` §3.1's, and the loader
    leaves them to pandas' inference on purpose. Reading in chunks, which is
    what pandas does by default, is a third faster than the whole-file read that
    ``low_memory=False`` forces and returns the same frame; the test that pins
    the dtypes is what keeps that true.
    """
    matches = sorted(raw_dir().glob(SNAPSHOT_GLOB))
    if not matches:
        raise RuntimeError(f"no snapshot matching {SNAPSHOT_GLOB} in {raw_dir()}")
    return pd.read_csv(matches[0])
