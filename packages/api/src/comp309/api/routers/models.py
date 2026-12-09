"""The endpoints that describe the available classification models."""

import logging
from typing import Annotated

from fastapi import APIRouter, Query

router = APIRouter(tags=["Models"])
log = logging.getLogger(__name__)


@router.get("")
async def list_models(
    *,
    schemas: Annotated[
        bool,
        Query(description="Return input/output schemas for each model."),
    ] = False,
) -> None:
    """List the available classification models."""
