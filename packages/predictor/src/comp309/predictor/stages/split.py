"""Stage 4 — write and lock the train and test partitions before fitting."""

import logging
from hashlib import file_digest
from pathlib import Path
from time import perf_counter
from typing import Annotated, Final, Self

import pandas as pd
from comp309.predictor.artifacts import PROCESSED_DIR, staging_dir, write_gzip_csv
from comp309.predictor.label import LABEL
from comp309.predictor.stages.clean import NATURAL_KEY
from comp309.predictor.stages.features import FEATURE_COLUMNS, FEATURES_FILE, SPLIT_COLUMNS
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)
from sklearn.model_selection import StratifiedShuffleSplit

log = logging.getLogger(__name__)

TRAIN_FILE: Final = "train.csv.gz"
TEST_FILE: Final = "test.csv.gz"
PARTITION_FILES: Final = (TRAIN_FILE, TEST_FILE)
"""The two partitions stage 4 locks, one digest each."""
SPLIT_STATS_FILE: Final = "split_stats.json"
TEST_FRACTION: Final = 0.1
RANDOM_STATE: Final = 42
STRATIFY_COLUMNS: Final = (LABEL,)


type Count = Annotated[int, Field(ge=0)]
type Rate = Annotated[float, Field(ge=0, le=1)]
type Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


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


def run() -> None:
    """Split the stage 3 feature frame and lock the partition statistics."""
    started = perf_counter()
    source = PROCESSED_DIR / FEATURES_FILE
    if not source.is_file():
        raise FileNotFoundError(
            f"{source} is missing. Run `uv run comp309-predictor features` first.",
        )

    log.info("split: reading %s", source)
    frame = pd.read_csv(source, dtype=str, keep_default_na=False)
    missing = {*FEATURE_COLUMNS, *SPLIT_COLUMNS} - set(frame.columns)
    if missing:
        raise ValueError(f"{source} is missing {sorted(missing)}. Rerun the features stage.")
    keys = frame[NATURAL_KEY].str.strip().str.upper()
    if keys.eq("").any() or keys.duplicated().any():
        raise ValueError(f"{source} must have one nonempty {NATURAL_KEY} per collision.")

    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=TEST_FRACTION,
        random_state=RANDOM_STATE,
    )
    log.debug(
        "split: %.0f%% train / %.0f%% test, stratified on %s, random_state %s",
        (1 - TEST_FRACTION) * 100,
        TEST_FRACTION * 100,
        ", ".join(STRATIFY_COLUMNS),
        RANDOM_STATE,
    )
    train_indices, test_indices = next(splitter.split(frame, frame.loc[:, list(STRATIFY_COLUMNS)]))
    train, test = frame.iloc[train_indices], frame.iloc[test_indices]

    with staging_dir(PROCESSED_DIR) as temporary:
        write_gzip_csv(train, temporary / TRAIN_FILE)
        write_gzip_csv(test, temporary / TEST_FILE)
        checksums = {filename: _digest(temporary / filename) for filename in PARTITION_FILES}
        # The lock records the full digests; the first characters are enough to tell two
        # runs' bytes apart by eye.
        log.debug(
            "split: sha256 %s",
            ", ".join(f"{name} {digest[:12]}" for name, digest in checksums.items()),
        )
        stats = SplitStats(
            method=type(splitter).__name__,
            n_splits=splitter.n_splits,
            random_state=RANDOM_STATE,
            stratify_columns=STRATIFY_COLUMNS,
            train_fraction=1 - TEST_FRACTION,
            test_fraction=TEST_FRACTION,
            rows=len(frame),
            train_rows=len(train),
            test_rows=len(test),
            train_labels=_partition_labels(train),
            test_labels=_partition_labels(test),
            sha256=checksums,
        )

        manifest = stats.model_dump_json(indent=2) + "\n"
        lock = PROCESSED_DIR / SPLIT_STATS_FILE

        if lock.exists():
            _compare_lock(lock, stats)
            log.info("split: verified the lock in %s", lock)
        else:
            if any((PROCESSED_DIR / name).exists() for name in PARTITION_FILES):
                raise RuntimeError(f"Existing partitions have no split stats in {lock}.")
            (temporary / SPLIT_STATS_FILE).write_text(manifest, encoding="utf-8")
            # Record the expected outputs before publishing either partition so a rerun
            # can complete an interrupted write without replacing the held-out file.
            (temporary / SPLIT_STATS_FILE).rename(lock)
            log.info("split: wrote %s", lock)

        published = [PROCESSED_DIR / filename for filename in PARTITION_FILES]
        _check_partitions(published, stats, lock)
        for path in published:
            if path.exists():
                log.info("split: kept %s, which already matches the lock", path)
            else:
                (temporary / path.name).rename(path)
                log.info("split: published %s", path)

    log.info(
        "split: %s train rows, %s test rows; %s in %.1fs",
        f"{len(train):,}",
        f"{len(test):,}",
        lock,
        perf_counter() - started,
    )


def _partition_labels(partition: pd.DataFrame) -> PartitionLabels:
    """Count one partition's VRU positives and the share of its rows they make up."""
    positive = int(partition[LABEL].astype(int).sum())
    return PartitionLabels(
        vru_positive=positive,
        vru_rate=round(positive / len(partition), 6),
    )


def _compare_lock(lock: Path, stats: SplitStats) -> None:
    """Fail unless ``lock`` is a valid document describing the split ``stats`` proposes."""
    try:
        locked = SplitStats.model_validate_json(lock.read_text(encoding="utf-8"))
    except ValidationError as error:
        raise RuntimeError(
            f"{lock} is not a split stats document this stage can verify. "
            "Delete it and both partitions, then rerun `uv run comp309-predictor split`.",
        ) from error
    if locked != stats:
        raise RuntimeError(f"The proposed split differs from the locked split in {lock}.")


def _check_partitions(published: list[Path], stats: SplitStats, lock: Path) -> None:
    """Fail when a partition on disk no longer matches the digest the lock records."""
    tampered = [
        path for path in published if path.exists() and _digest(path) != stats.sha256[path.name]
    ]
    if tampered:
        names = ", ".join(str(path) for path in tampered)
        raise RuntimeError(
            f"{names} does not match the locked split in {lock}. "
            "Delete it and rerun `uv run comp309-predictor split` to restore the partition.",
        )


def _digest(path: Path) -> str:
    """Return the sha256 a partition is locked to."""
    with path.open("rb") as artifact:
        return file_digest(artifact, "sha256").hexdigest()
