"""The registry the app loaded at startup, and the one error its absence raises."""

from typing import Final, cast

from comp309.predictor.serving import Registry
from fastapi import HTTPException, Request, status

__all__ = ("UNBUILT", "loaded", "required")

UNBUILT: Final = "Model manifest not found; run `uv run comp309-predictor evaluate`."
"""The message an unevaluated checkout gets, naming the stage that builds the manifest."""


def loaded(request: Request) -> Registry | None:
    """Return the registry this process loaded, or ``None`` when nothing was published."""
    return cast("Registry | None", request.app.state.registry)


def required(request: Request) -> Registry:
    """Return the registry, or refuse the request because the artifacts are not there.

    :raises HTTPException: With 503 when stage 6 has not written a servable registry.
    """
    registry = loaded(request)
    if registry is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=UNBUILT)
    return registry
