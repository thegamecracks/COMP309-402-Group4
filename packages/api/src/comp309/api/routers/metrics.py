"""The service endpoint that reports what the app loaded at startup."""

import logging
from typing import Literal

from comp309.api import registry
from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter(tags=["Metrics"])
log = logging.getLogger(__name__)


class HealthResponse(BaseModel):
    """The app's liveness and the size of the registry it serves."""

    status: Literal["ok"] = "ok"
    models: int
    """The number of candidates the manifest serves, or zero before stage 6 runs."""


@router.get("/health")
def health() -> HealthResponse:
    """Report the served model count."""
    manifest = registry.manifest()
    return HealthResponse(models=len(manifest.models) if manifest else 0)
