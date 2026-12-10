"""The service endpoint that reports what the app loaded at startup."""

import logging
from functools import cache
from pathlib import Path
from typing import Final, Literal

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter(tags=["Metrics"])
log = logging.getLogger(__name__)

MANIFEST_PATH: Final = Path("models", "manifest.json")
"""The registry stage 6 writes, relative to the repository root (``docs/build/layout.md``)."""


class HealthResponse(BaseModel):
    """The app's liveness and the model registry it serves."""

    status: Literal["ok"] = "ok"
    models: int
    """The number of candidates the manifest serves."""
    default: str
    """The manifest's default candidate id, or ``""`` before stage 6 runs."""


class _Manifest(BaseModel):
    """The part of ``models/manifest.json`` that ``GET /health`` reports."""

    default: str
    models: list[object]


@cache
def _manifest() -> _Manifest:
    """Load the manifest once, treating an unbuilt registry as empty."""
    if not MANIFEST_PATH.is_file():
        log.warning(
            "Model manifest not found at %s; run `uv run comp309-predictor`.",
            MANIFEST_PATH,
        )
        return _Manifest(default="", models=[])
    return _Manifest.model_validate_json(MANIFEST_PATH.read_bytes())


@router.get("/health")
def health() -> HealthResponse:
    """Report the served model count and the manifest's default candidate."""
    manifest = _manifest()
    return HealthResponse(models=len(manifest.models), default=manifest.default)
