"""The registry endpoints, which read the manifest stage 6 publishes."""

from pathlib import Path

import pytest
from comp309.api import registry
from comp309.api.app import create_app
from comp309.predictor.evaluation import (
    Interval,
    LabelSummary,
    LockedTest,
    Manifest,
    ManifestModel,
    ModelMetrics,
)
from fastapi.testclient import TestClient

MANIFEST = Manifest(
    test=LockedTest(
        rows=100,
        sha256="a" * 64,
        labels={"VRU": LabelSummary(positives=10, rate=0.1)},
    ),
    models=(
        ManifestModel(
            id="vru-decision_tree-smote-unweighted",
            label="VRU",
            algorithm="decision_tree",
            balance="smote",
            class_weight=None,
            encoding="cyclic",
            control=False,
            metrics=ModelMetrics(
                precision=0.07,
                recall=0.53,
                f1=0.12,
                average_precision=0.074,
                average_precision_ci=Interval(low=0.071, high=0.078),
                roc_auc=0.62,
            ),
        ),
        ManifestModel(
            id="vru-logistic_regression-control-onehot",
            label="VRU",
            algorithm="logistic_regression",
            balance="passthrough",
            class_weight=None,
            encoding="onehot",
            control=True,
            metrics=ModelMetrics(
                precision=0.0,
                recall=0.0,
                f1=0.0,
                average_precision=0.068,
                average_precision_ci=Interval(low=0.066, high=0.072),
                roc_auc=0.618,
            ),
        ),
    ),
)


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Serve the app against a manifest written into a temporary directory."""
    path = tmp_path / "manifest.json"
    path.write_text(MANIFEST.model_dump_json(indent=2), encoding="utf-8")
    monkeypatch.setattr(registry, "MANIFEST_PATH", path)
    registry.manifest.cache_clear()
    return TestClient(create_app(), base_url="http://127.0.0.1")


@pytest.fixture
def empty_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Serve the app before stage 6 has written a manifest."""
    monkeypatch.setattr(registry, "MANIFEST_PATH", tmp_path / "missing.json")
    registry.manifest.cache_clear()
    return TestClient(create_app(), base_url="http://127.0.0.1")


def test_models_returns_the_manifest_in_its_own_order(client: TestClient) -> None:
    """The registry's order is the artifact's, so a client need not re-sort to find the best."""
    response = client.get("/api/models")

    assert response.status_code == 200
    body = response.json()
    assert [model["id"] for model in body["models"]] == [model.id for model in MANIFEST.models]
    assert body["test"] == MANIFEST.test.model_dump(mode="json")
    assert "default" not in body
    assert body["models"][1]["control"] is True
    assert body["models"][0]["metrics"]["average_precision_ci"] == {"low": 0.071, "high": 0.078}


def test_health_counts_the_served_candidates(client: TestClient) -> None:
    """The demo's first request answers whether the registry loaded, and how big it is."""
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "models": len(MANIFEST.models)}


def test_models_reports_an_unbuilt_registry(empty_client: TestClient) -> None:
    """A missing manifest is a deployment state, not a crash and not an empty list."""
    response = empty_client.get("/api/models")

    assert response.status_code == 503
    assert "comp309-predictor evaluate" in response.json()["detail"]


def test_health_tolerates_an_unbuilt_registry(empty_client: TestClient) -> None:
    """Liveness still answers before the matrix has been evaluated."""
    assert empty_client.get("/api/health").json() == {"status": "ok", "models": 0}
