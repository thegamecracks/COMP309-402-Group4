"""Artifact locations and the deterministic writer the stages share.

Stages address their output relative to the repository root (``docs/build/layout.md``)
and a rerun must reproduce it byte for byte (C5), so both rules live here rather
than in whichever stage module happened to need them first.
"""

import gzip
from pathlib import Path
from typing import Final

import pandas as pd

PROCESSED_DIR: Final = Path("data", "processed")
"""Stage output, ignored by git and rebuilt by ``--all`` (`docs/build/pipeline.md`)."""


def write_gzip_csv(frame: pd.DataFrame, path: Path) -> None:
    """Write gzip with a fixed mtime and no embedded name, so reruns are identical.

    ``data/raw/`` uses ``gzip -9 -n`` for the same reason (`dataset.md` §1); an
    archive that stores the time it was written cannot be compared byte for byte.

    Level 3 rather than 9: the level does not affect reproducibility, and
    compressing the 700k-row frame at 9 costs 7.7s to save 3 MiB of a 15 MiB
    file, against 3.5s at 3.
    """
    with (
        path.open("wb") as handle,
        gzip.GzipFile(filename="", mode="wb", fileobj=handle, compresslevel=3, mtime=0) as archive,
    ):
        frame.to_csv(archive, index=False, date_format="%Y-%m-%d", lineterminator="\n")
