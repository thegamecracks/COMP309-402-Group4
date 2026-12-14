"""Artifact locations, the document base, and the deterministic writer stages share.

A stage addresses its output relative to the repository root (``docs/build/layout.md``),
and a rerun of a data artifact must reproduce it byte for byte (C5), so both rules live
here rather than in whichever stage module happened to need them first. Each file name
sits beside the root it is joined to, so one module answers where an artifact lives
instead of six stage and document modules each owning a fragment of the answer.

Every document that describes an artifact inherits :class:`Artifact`, so a document is
closed to keys its schema does not name and a misspelled key is a schema error at the
seam rather than a ``KeyError`` at report time. Fitted artifacts under ``models/`` pass
through the writer too, but only their scores are deterministic
(``docs/adr/0006-fitted-artifacts-are-not-byte-stable.md``).
"""

import gzip
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Final

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

__all__ = (
    "CLEAN_FILE",
    "CLEAN_STATS_FILE",
    "COMPARISON_FILE",
    "EVALUATION_FILE",
    "FEATURES_FILE",
    "FIGURES_DIR",
    "MANIFEST_FILE",
    "METRICS_FILE",
    "MODELS_DIR",
    "PROCESSED_DIR",
    "SPLIT_STATS_FILE",
    "TEST_FILE",
    "TEST_ROWS_FILE",
    "TRAIN_FILE",
    "Artifact",
    "Count",
    "Rate",
    "Sha256",
    "staging_dir",
    "write_gzip_csv",
)

PROCESSED_DIR: Final = Path("data", "processed")
"""Stage output, ignored by git and rebuilt by ``--all`` (`docs/build/pipeline.md`)."""

MODELS_DIR: Final = Path("models")
"""The fitted bundles and derived documents; committed (C4, `docs/build/layout.md`)."""

FIGURES_DIR: Final = Path("figures")
"""Stages 1 and 6's figures; ignored by git and rebuilt by a rerun (`docs/build/layout.md`)."""

CLEAN_FILE: Final = "clean.csv.gz"
"""Stage 2's cleaned frame, an inspection snapshot rather than a fitted input."""

CLEAN_STATS_FILE: Final = "clean_stats.json"
"""The counts beside the cleaned frame, which `docs/data/cleaning.md` cites."""

FEATURES_FILE: Final = "features.csv.gz"
"""Stage 3's feature frame, the input stage 4 splits."""

TRAIN_FILE: Final = "train.csv.gz"
"""Stage 4's locked training partition, the only rows stages 5 and 6 fit on."""

TEST_FILE: Final = "test.csv.gz"
"""Stage 4's locked test partition, touched only for final scoring."""

SPLIT_STATS_FILE: Final = "split_stats.json"
"""The lock recording the split's parameters and each partition's digest."""

METRICS_FILE: Final = "metrics.json"
"""Stage 5's record of the candidate matrix, which stage 6 reads instead of refitting."""

EVALUATION_FILE: Final = "evaluation.json"
"""Stage 6's own record of every candidate, including the ones the manifest omits."""

MANIFEST_FILE: Final = "manifest.json"
"""The registry the API serves, in the shape `docs/build/api.md` fixes."""

COMPARISON_FILE: Final = "comparison.md"
"""The measured report, generated from `EVALUATION_FILE` rather than hand-written."""

TEST_ROWS_FILE: Final = "test-rows.json"
"""Stage 6's sample of the locked test partition, which `GET /api/test-rows` serves."""

type Count = Annotated[int, Field(ge=0)]
type Rate = Annotated[float, Field(ge=0, le=1)]
type Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class Artifact(BaseModel):
    """An artifact document: immutable, and closed to keys the schema does not name."""

    model_config = ConfigDict(frozen=True, extra="forbid")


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
