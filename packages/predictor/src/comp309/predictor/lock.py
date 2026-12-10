"""The split lock stage 4 writes and stages 4-6 verify against.

Stage 4 publishes ``train.*`` and ``test.*`` and records their digests in
``split_stats.json``; the stages that read either partition refuse to run when the
bytes no longer match the document. That rule lives here rather than in each stage,
so the digest, the comparison, and the repair a failure names cannot drift apart
(`docs/build/pipeline.md` §Conventions).

The lock is addressed relative to the directory a stage was given, never a
module-level root, so a test can verify a lock and a partition in two temporary
files.
"""

from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from typing import Annotated, Final, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

TRAIN_FILE: Final = "train.csv.gz"
TEST_FILE: Final = "test.csv.gz"
PARTITION_FILES: Final = (TRAIN_FILE, TEST_FILE)
"""The two partitions stage 4 locks, one digest each."""
SPLIT_STATS_FILE: Final = "split_stats.json"

RUN_SPLIT_HINT: Final = "Run `uv run comp309-predictor split` first."
REBUILD_PARTITION_HINT: Final = (
    "Delete it and rerun `uv run comp309-predictor split` to restore the partition."
)
REBUILD_SPLIT_HINT: Final = (
    "Delete the lock and both partitions, then rerun `uv run comp309-predictor split`."
)

type Count = Annotated[int, Field(ge=0)]
type Rate = Annotated[float, Field(ge=0, le=1)]
type Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class LockError(RuntimeError):
    """A lock, a partition, or a proposed split that the lock does not describe."""


class _StatsModel(BaseModel):
    """A stats document: immutable, and closed to keys the schema does not name."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class PartitionLabels(_StatsModel):
    """The VRU positives in one partition, the share `dataset.md` §3.8 promises to keep."""

    vru_positive: Count
    vru_rate: Rate


class SplitStats(_StatsModel):
    """The split's parameters, its row counts, and each partition's digest.

    The lock is the only record of what stage 4 wrote, and a rerun verifies the
    partitions against it, so it has to reconcile with itself here: a lock whose
    counts disagree with its own fractions cannot verify anything.
    """

    method: str
    n_splits: Annotated[int, Field(ge=1)]
    random_state: int
    stratify_columns: Annotated[tuple[str, ...], Field(min_length=1)]
    train_fraction: Rate
    test_fraction: Rate
    rows: Count
    train_rows: Count
    test_rows: Count
    train_labels: PartitionLabels
    test_labels: PartitionLabels
    sha256: dict[str, Sha256]

    @property
    def vru_positive(self) -> int:
        """VRU positives across both partitions, the share the split must not move."""
        return self.train_labels.vru_positive + self.test_labels.vru_positive

    @model_validator(mode="after")
    def _counts_reconcile(self) -> Self:
        if abs(self.train_fraction + self.test_fraction - 1) > 1e-9:
            raise ValueError(
                f"train {self.train_fraction} plus test {self.test_fraction} is not 1",
            )
        if self.train_rows + self.test_rows != self.rows:
            raise ValueError(
                f"train {self.train_rows} plus test {self.test_rows} is not {self.rows} rows",
            )
        for name, count, fraction in (
            ("train", self.train_rows, self.train_fraction),
            ("test", self.test_rows, self.test_fraction),
        ):
            if abs(count - fraction * self.rows) > 1:
                raise ValueError(
                    f"{count} {name} rows is not the {fraction:.0%} of {self.rows} "
                    "rows the fraction claims",
                )
        return self

    @model_validator(mode="after")
    def _labels_reconcile_with_the_partitions(self) -> Self:
        for name, labels, rows, fraction in (
            ("train", self.train_labels, self.train_rows, self.train_fraction),
            ("test", self.test_labels, self.test_rows, self.test_fraction),
        ):
            if labels.vru_positive > rows:
                raise ValueError(
                    f"{name} holds {labels.vru_positive} VRU positives in {rows} rows",
                )
            if rows and abs(labels.vru_rate - labels.vru_positive / rows) > 1e-6:
                raise ValueError(
                    f"{name}'s {labels.vru_positive} of {rows} rows is not {labels.vru_rate}",
                )
            if abs(labels.vru_positive - fraction * self.vru_positive) > 1:
                raise ValueError(
                    f"{name} holds {labels.vru_positive} of {self.vru_positive} VRU "
                    f"positives, not the {fraction:.0%} the split promises",
                )
        return self

    @model_validator(mode="after")
    def _digests_name_the_partitions(self) -> Self:
        if set(self.sha256) != set(PARTITION_FILES):
            raise ValueError(
                f"sha256 names {sorted(self.sha256)}, not the partitions {list(PARTITION_FILES)}",
            )
        return self


@dataclass(frozen=True)
class LockedPartition:
    """One partition the lock names, with the digest it was verified against."""

    stats: SplitStats
    path: Path
    sha256: str


def verify(partition: str, directory: Path) -> LockedPartition:
    """Read the lock, digest ``partition``, and fail unless the two agree."""
    stats = _read(directory)
    path = directory / partition
    if not path.is_file():
        raise LockError(f"{path} is missing. {RUN_SPLIT_HINT}")
    locked = stats.sha256[partition]
    if digest(path) != locked:
        raise LockError(
            f"{path} does not match the digest locked in {directory / SPLIT_STATS_FILE}. "
            f"{REBUILD_PARTITION_HINT}",
        )
    return LockedPartition(stats=stats, path=path, sha256=locked)


def require(proposed: SplitStats, directory: Path) -> None:
    """Fail unless the lock is a valid document describing ``proposed``."""
    if _read(directory) != proposed:
        raise LockError(
            f"The proposed split differs from the locked split in "
            f"{directory / SPLIT_STATS_FILE}. {REBUILD_SPLIT_HINT}",
        )


def digest(path: Path) -> str:
    """Return the sha256 a partition is locked to."""
    with path.open("rb") as artifact:
        return file_digest(artifact, "sha256").hexdigest()


def _read(directory: Path) -> SplitStats:
    """Read and validate the lock in ``directory``, or fail naming its repair."""
    path = directory / SPLIT_STATS_FILE
    if not path.is_file():
        raise LockError(f"{path} is missing. {RUN_SPLIT_HINT}")
    try:
        return SplitStats.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as error:
        raise LockError(
            f"{path} is not a split stats document this stage can verify. {REBUILD_SPLIT_HINT}",
        ) from error
