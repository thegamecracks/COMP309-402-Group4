"""The service endpoint that reports what the app loaded at startup."""

import logging
from typing import Literal

from comp309.api import registry
from fastapi import APIRouter, Request
from pydantic import BaseModel

__all__ = ("HealthResponse", "health", "router")

router = APIRouter(tags=["Metrics"])
log = logging.getLogger(__name__)


class HealthResponse(BaseModel):
    """The app's liveness and the size of the registry it serves."""

    status: Literal["ok"] = "ok"
    models: int
    """The number of candidates the manifest serves, or zero before stage 6 runs."""


@router.get("/health")
def health(request: Request) -> HealthResponse:
    """Report the served model count."""
    loaded = registry.loaded(request)
    return HealthResponse(models=len(loaded.models) if loaded else 0)
