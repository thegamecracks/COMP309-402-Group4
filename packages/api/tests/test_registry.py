"""The registry endpoints, which read the manifest stage 6 publishes."""

from pathlib import Path

import pytest
from comp309.api.app import create_app
from comp309.predictor.evaluation import Manifest
from comp309.predictor.model import ModelBundle
from comp309.predictor.serving import RegistryError
from fastapi.testclient import TestClient
from support import build_bundle, publish


def test_models_returns_the_manifest_in_its_own_order(
    client: TestClient,
    manifest: Manifest,
) -> None:
    """The registry's order is the artifact's, so a client need not re-sort to find the best."""
    response = client.get("/api/models")

    assert response.status_code == 200
    body = response.json()
    assert [model["id"] for model in body["models"]] == [model.id for model in manifest.models]
    assert body["test"] == manifest.test.model_dump(mode="json")
    assert "default" not in body
    assert body["models"][1]["label"] == "BICYCLE"
    assert body["models"][0]["metrics"]["average_precision_ci"] == {"low": 0.4, "high": 0.6}


def test_health_counts_the_served_candidates(client: TestClient, manifest: Manifest) -> None:
    """The demo's first request answers whether the registry loaded, and how big it is."""
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "models": len(manifest.models)}


def test_models_reports_an_unbuilt_registry(empty_client: TestClient) -> None:
    """A missing manifest is a deployment state, not a crash and not an empty list."""
    response = empty_client.get("/api/models")

    assert response.status_code == 503
    assert "comp309-predictor evaluate" in response.json()["detail"]


def test_health_tolerates_an_unbuilt_registry(empty_client: TestClient) -> None:
    """Liveness still answers before the matrix has been evaluated."""
    assert empty_client.get("/api/health").json() == {"status": "ok", "models": 0}


def test_app_refuses_a_registry_missing_a_bundle(models_dir: Path, manifest: Manifest) -> None:
    """A half-served matrix is an environment fault, so startup stops instead of hiding it."""
    (models_dir / f"{manifest.models[0].id}.pkl").unlink()

    with (
        pytest.raises(RegistryError),
        TestClient(
            create_app(models_dir=models_dir),
            base_url="http://127.0.0.1",
        ),
    ):
        pass


def test_app_refuses_a_registry_without_a_coordinate_box(
    models_dir: Path,
    manifest: Manifest,
) -> None:
    """A bundle that bounds no coordinates has no box to draw, so startup stops.

    The map draws the box the API validates against, so a registry without one would
    fail the request that asks for it rather than a boot.
    """
    boxless = ModelBundle(build_bundle().pipeline, ("OCC_HOUR",), {"OCC_HOUR": (0, 1)}, {}, ())
    publish(models_dir, manifest, boxless)

    with (
        pytest.raises(RegistryError, match="does not bound"),
        TestClient(
            create_app(models_dir=models_dir),
            base_url="http://127.0.0.1",
        ),
    ):
        pass
