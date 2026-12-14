"""A tiny servable registry that the test fixtures publish into a temporary directory."""

import pickle
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from comp309.predictor.artifacts import MANIFEST_FILE, TEST_ROWS_FILE
from comp309.predictor.evaluation import (
    Interval,
    LabelSummary,
    LockedTest,
    Manifest,
    ManifestModel,
    ModelMetrics,
)
from comp309.predictor.model import Bounds, CategoryValue, ModelBundle
from comp309.predictor.rows import SampleRow, TestRows
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

FEATURES = ("OCC_HOUR", "OCC_DOW", "OCC_MONTH", "LAT_WGS84", "LONG_WGS84")
CATEGORIES: dict[str, tuple[CategoryValue, ...]] = {
    "OCC_HOUR": (0, 1),
    "OCC_DOW": ("Monday", "Tuesday"),
    "OCC_MONTH": ("January",),
}
BOUNDS: dict[str, Bounds] = {"LAT_WGS84": (43.5, 43.7), "LONG_WGS84": (-79.6, -79.4)}
NODES = ((43.6, -79.5), (43.65, -79.45))
VRU = "vru-logistic_regression-smote"
CYCLIST = "bicycle-logistic_regression-smote"

SAMPLE = (
    SampleRow(
        index=0,
        OCC_HOUR=0,
        OCC_DOW="Monday",
        OCC_MONTH="January",
        LAT_WGS84=43.6,
        LONG_WGS84=-79.5,
        VRU=True,
        BICYCLE=False,
    ),
    SampleRow(
        index=1,
        OCC_HOUR=1,
        OCC_DOW="Monday",
        OCC_MONTH="January",
        LAT_WGS84=43.65,
        LONG_WGS84=-79.45,
        VRU=False,
        BICYCLE=False,
    ),
)
"""Two held-out rows whose values the fixture bundle accepts, one of each VRU outcome."""


def build_bundle() -> ModelBundle:
    """Fit a tiny bundle whose label is the hour, so a row scores above or below the threshold."""
    rows = pd.DataFrame(
        {
            "OCC_HOUR": [0] * 10 + [1] * 10,
            "OCC_DOW": ["Monday"] * 20,
            "OCC_MONTH": ["January"] * 20,
            "LAT_WGS84": [43.6] * 20,
            "LONG_WGS84": [-79.5] * 20,
        },
    )
    pipeline = Pipeline(
        [
            (
                "encode",
                ColumnTransformer(
                    [
                        ("time", OrdinalEncoder(), ["OCC_DOW", "OCC_MONTH"]),
                        ("hour", StandardScaler(), ["OCC_HOUR"]),
                        ("coordinates", StandardScaler(), ["LAT_WGS84", "LONG_WGS84"]),
                    ],
                ),
            ),
            ("model", LogisticRegression()),
        ],
    ).fit(rows, rows["OCC_HOUR"])
    return ModelBundle(pipeline, FEATURES, CATEGORIES, BOUNDS, NODES)


def build_manifest(ids: Sequence[str] = (VRU, CYCLIST)) -> Manifest:
    """Build a two-group manifest: the vulnerable-road-user candidates, then the cyclists."""
    labels = {VRU: "VRU", CYCLIST: "BICYCLE"}
    return Manifest(
        test=LockedTest(
            rows=20,
            sha256="a" * 64,
            labels={
                "VRU": LabelSummary(positives=10, rate=0.5),
                "BICYCLE": LabelSummary(positives=4, rate=0.2),
            },
        ),
        models=tuple(
            ManifestModel(
                id=candidate_id,
                label=labels[candidate_id],
                algorithm="logistic_regression",
                tier="smote",
                encoding="cyclic",
                threshold=0.2,
                metrics=ModelMetrics(
                    precision=0.5,
                    recall=0.5,
                    f1=0.5,
                    average_precision=0.5 if labels[candidate_id] == "VRU" else 0.3,
                    average_precision_ci=Interval(low=0.4, high=0.6),
                    roc_auc=0.7,
                ),
            )
            for candidate_id in ids
        ),
    )


def build_test_rows(manifest: Manifest, rows: Sequence[SampleRow] = SAMPLE) -> TestRows:
    """Build the row sample a servable directory carries, drawn from ``manifest``'s split."""
    return TestRows(test=manifest.test, seed=42, sampled=len(rows), rows=tuple(rows))


def publish(
    directory: Path,
    manifest: Manifest,
    bundle: ModelBundle | None = None,
    rows: TestRows | None = None,
) -> None:
    """Write the manifest, one pickle per candidate it names, and the row sample.

    :param bundle: The bundle to serve for every candidate, for a test that publishes a
        registry the app should refuse rather than one it should serve.
    :param rows: The sample to publish, for a test that publishes one from another split.
    """
    bundle = bundle or build_bundle()
    for model in manifest.models:
        with (directory / f"{model.id}.pkl").open("wb") as handle:
            pickle.dump(bundle, handle)
    (directory / MANIFEST_FILE).write_text(manifest.model_dump_json())
    (directory / TEST_ROWS_FILE).write_text((rows or build_test_rows(manifest)).model_dump_json())
