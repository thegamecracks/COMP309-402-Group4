"""Stage 4 — write and lock the train and test partitions before fitting."""

import logging
from pathlib import Path
from time import perf_counter
from typing import Final

import pandas as pd
from comp309.predictor.artifacts import PROCESSED_DIR, staging_dir, write_gzip_csv
from comp309.predictor.label import LABEL
from comp309.predictor.lock import (
    PARTITION_FILES,
    SPLIT_STATS_FILE,
    TEST_FILE,
    TRAIN_FILE,
    PartitionLabels,
    SplitStats,
    digest,
    require,
    verify,
)
from comp309.predictor.stages.clean import NATURAL_KEY
from comp309.predictor.stages.features import FEATURE_COLUMNS, FEATURES_FILE, SPLIT_COLUMNS
from sklearn.model_selection import StratifiedShuffleSplit

log = logging.getLogger(__name__)

TEST_FRACTION: Final = 0.1
RANDOM_STATE: Final = 42
STRATIFY_COLUMNS: Final = (LABEL,)


def run(*, processed_dir: Path = PROCESSED_DIR) -> None:
    """Split the stage 3 feature frame and lock the partition statistics."""
    started = perf_counter()
    source = processed_dir / FEATURES_FILE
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

    with staging_dir(processed_dir) as temporary:
        write_gzip_csv(train, temporary / TRAIN_FILE)
        write_gzip_csv(test, temporary / TEST_FILE)
        checksums = {filename: digest(temporary / filename) for filename in PARTITION_FILES}
        # The lock records the full digests; the first characters are enough to tell two
        # runs' bytes apart by eye.
        log.debug(
            "split: sha256 %s",
            ", ".join(f"{name} {checksum[:12]}" for name, checksum in checksums.items()),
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
        lock = processed_dir / SPLIT_STATS_FILE

        if lock.exists():
            require(stats, processed_dir)
            log.info("split: verified the lock in %s", lock)
        else:
            if any((processed_dir / name).exists() for name in PARTITION_FILES):
                raise RuntimeError(f"Existing partitions have no split stats in {lock}.")
            (temporary / SPLIT_STATS_FILE).write_text(manifest, encoding="utf-8")
            # Record the expected outputs before publishing either partition so a rerun
            # can complete an interrupted write without replacing the held-out file.
            (temporary / SPLIT_STATS_FILE).rename(lock)
            log.info("split: wrote %s", lock)

        published = [processed_dir / filename for filename in PARTITION_FILES]
        for path in published:
            if path.exists():
                verify(path.name, processed_dir)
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
