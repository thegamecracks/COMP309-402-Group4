"""Fixtures that serve a tiny registry written into a temporary directory."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from comp309.api.app import create_app
from comp309.predictor.evaluation import Manifest
from fastapi.testclient import TestClient
from support import build_manifest, publish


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
