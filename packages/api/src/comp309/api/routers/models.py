"""The endpoints that describe the available classification models."""

import logging

from comp309.api import registry
from comp309.predictor.evaluation import Manifest
from fastapi import APIRouter, HTTPException, status

router = APIRouter(tags=["Models"])
log = logging.getLogger(__name__)


@router.get("")
def list_models() -> Manifest:
    """List the served candidates and the locked rows they were scored on.

    The response is the manifest itself, ordered the way stage 6 wrote it: the
    vulnerable-road-user group, then the cyclist group, each ranked by test average
    precision. Average precision is only comparable within a label, so the two
    groups never interleave and a client that wants the best candidate reads the
    first entry of the group it is showing.

    :raises HTTPException: With 503 when stage 6 has not written the manifest.
    """
    manifest = registry.manifest()
    if manifest is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model manifest not found; run `uv run comp309-predictor evaluate`.",
        )
    return manifest
