"""Artifact locations and the deterministic writer the stages share.

Stages address their output relative to the repository root (``docs/build/layout.md``),
and a rerun of a data artifact must reproduce it byte for byte (C5), so both rules live
here rather than in whichever stage module happened to need them first. Fitted artifacts
under ``models/`` pass through this writer too, but only their scores are deterministic
(``docs/adr/0006-fitted-artifacts-are-not-byte-stable.md``).
"""

import gzip
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final

import pandas as pd

PROCESSED_DIR: Final = Path("data", "processed")
"""Stage output, ignored by git and rebuilt by ``--all`` (`docs/build/pipeline.md`)."""

MODELS_DIR: Final = Path("models")
"""The fitted bundles and derived documents; committed (C4, `docs/build/layout.md`)."""

FIGURES_DIR: Final = Path("figures")
"""Stages 1 and 6's figures; ignored by git and rebuilt by a rerun (`docs/build/layout.md`)."""


@contextmanager
def staging_dir(out_dir: Path) -> Generator[Path]:
    """Yield a directory inside ``out_dir`` to write an artifact in before publishing it.

    Staging beside the destination keeps the final rename on one filesystem, so
    a published artifact is never half-written and an interrupted stage leaves
    only its temporary directory behind.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir) as directory:
        yield Path(directory)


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
