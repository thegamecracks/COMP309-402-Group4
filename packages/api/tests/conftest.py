"""A servable registry written into a temporary directory, and a client that serves it."""

import pickle
from collections.abc import Iterator, Sequence
from pathlib import Path

import pandas as pd
import pytest
from comp309.api.app import create_app
from comp309.predictor.evaluation import (
    MANIFEST_FILE,
    Interval,
    LabelSummary,
    LockedTest,
    Manifest,
    ManifestModel,
    ModelMetrics,
)
from comp309.predictor.model import Bounds, CategoryValue, ModelBundle
from fastapi.testclient import TestClient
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
VRU = "vru-logistic_regression-smote-unweighted"
CYCLIST = "bicycle_label-logistic_regression-smote-unweighted"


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
    labels = {VRU: "VRU", CYCLIST: "BICYCLE_LABEL"}
    return Manifest(
        test=LockedTest(
            rows=20,
            sha256="a" * 64,
            labels={
                "VRU": LabelSummary(positives=10, rate=0.5),
                "BICYCLE_LABEL": LabelSummary(positives=4, rate=0.2),
            },
        ),
        models=tuple(
            ManifestModel(
                id=candidate_id,
                label=labels[candidate_id],
                algorithm="logistic_regression",
                balance="smote",
                class_weight=None,
                encoding="cyclic",
                control=False,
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


def publish(directory: Path, manifest: Manifest) -> None:
    """Write the manifest and one pickle per candidate it names."""
    bundle = build_bundle()
    for model in manifest.models:
        with (directory / f"{model.id}.pkl").open("wb") as handle:
            pickle.dump(bundle, handle)
    (directory / MANIFEST_FILE).write_text(manifest.model_dump_json())


@pytest.fixture
def manifest() -> Manifest:
    """Return the registry the ``client`` fixture serves."""
    return build_manifest()


@pytest.fixture
def models_dir(tmp_path: Path, manifest: Manifest) -> Path:
    """Return a directory holding a manifest and the bundles it names."""
    publish(tmp_path, manifest)
    return tmp_path


@pytest.fixture
def client(models_dir: Path) -> Iterator[TestClient]:
    """Serve the app against a registry written into a temporary directory."""
    with TestClient(create_app(models_dir=models_dir), base_url="http://127.0.0.1") as client:
        yield client


@pytest.fixture
def empty_client(tmp_path: Path) -> Iterator[TestClient]:
    """Serve the app before stage 6 has written a manifest."""
    with TestClient(create_app(models_dir=tmp_path), base_url="http://127.0.0.1") as client:
        yield client
