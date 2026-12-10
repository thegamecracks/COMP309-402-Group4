"""Stage 4 — write and lock the train and test partitions before fitting."""

import json
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final

import pandas as pd
from comp309.predictor.artifacts import PROCESSED_DIR, write_gzip_csv
from comp309.predictor.label import LABEL
from comp309.predictor.stages.clean import NATURAL_KEY
from comp309.predictor.stages.features import FEATURE_COLUMNS, FEATURES_FILE, SPLIT_COLUMNS
from sklearn.model_selection import StratifiedShuffleSplit

TRAIN_FILE: Final = "train.csv.gz"
TEST_FILE: Final = "test.csv.gz"
SPLIT_STATS_FILE: Final = "split_stats.json"
TEST_FRACTION: Final = 0.1
RANDOM_STATE: Final = 42
STRATIFY_COLUMNS: Final = (LABEL,)


def run() -> None:
    """Split the stage 3 feature frame and lock the partition statistics."""
    source = PROCESSED_DIR / FEATURES_FILE
    if not source.is_file():
        raise FileNotFoundError(
            f"{source} is missing. Run `uv run comp309-predictor features` first.",
        )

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
    train_indices, test_indices = next(splitter.split(frame, frame.loc[:, list(STRATIFY_COLUMNS)]))
    train, test = frame.iloc[train_indices], frame.iloc[test_indices]

    with TemporaryDirectory(dir=PROCESSED_DIR) as directory:
        temporary = Path(directory)
        write_gzip_csv(train, temporary / TRAIN_FILE)
        write_gzip_csv(test, temporary / TEST_FILE)
        checksums = {
            filename: _digest(temporary / filename) for filename in (TRAIN_FILE, TEST_FILE)
        }
        stats = {
            "method": type(splitter).__name__,
            "n_splits": splitter.n_splits,
            "random_state": RANDOM_STATE,
            "stratify_columns": STRATIFY_COLUMNS,
            "train_fraction": 1 - TEST_FRACTION,
            "test_fraction": TEST_FRACTION,
            "train_rows": len(train),
            "test_rows": len(test),
            "sha256": checksums,
        }

        manifest = json.dumps(stats, indent=2) + "\n"
        lock = PROCESSED_DIR / SPLIT_STATS_FILE

        if lock.exists():
            if lock.read_text(encoding="utf-8") != manifest:
                raise RuntimeError(f"The proposed split differs from the locked split in {lock}.")
        else:
            if any((PROCESSED_DIR / name).exists() for name in (TRAIN_FILE, TEST_FILE)):
                raise RuntimeError(f"Existing partitions have no split stats in {lock}.")
            (temporary / SPLIT_STATS_FILE).write_text(manifest, encoding="utf-8")
            # Record the expected outputs before publishing either partition so a rerun
            # can complete an interrupted write without replacing the held-out file.
            (temporary / SPLIT_STATS_FILE).rename(lock)

        published = [PROCESSED_DIR / filename for filename in (TRAIN_FILE, TEST_FILE)]
        tampered = [
            path for path in published if path.exists() and _digest(path) != checksums[path.name]
        ]
        if tampered:
            names = ", ".join(str(path) for path in tampered)
            raise RuntimeError(
                f"{names} does not match the locked split in {lock}. "
                "Delete it and rerun `uv run comp309-predictor split` to restore the partition.",
            )
        for path in published:
            if not path.exists():
                (temporary / path.name).rename(path)

    print(f"split: {len(train):,} train rows, {len(test):,} test rows; {lock}")


def _digest(path: Path) -> str:
    """Return the sha256 a partition is locked to."""
    with path.open("rb") as artifact:
        return file_digest(artifact, "sha256").hexdigest()
