"""The training intersections a client may snap a map click onto, and the box around them."""

import logging

from comp309.api import registry
from comp309.predictor.serving import MapBounds
from fastapi import APIRouter, Request
from pydantic import BaseModel

__all__ = ("NodesResponse", "SnapNode", "list_nodes", "router")

router = APIRouter(tags=["Map"])
log = logging.getLogger(__name__)


class SnapNode(BaseModel):
    """One training intersection, named so a client cannot transpose the pair."""

    lat: float
    lng: float


class NodesResponse(BaseModel):
    """Everything the client's map needs: the nodes it snaps to, and the box it draws.

    Both travel with the bundle rather than being rebuilt by the client, so a click lands
    on an intersection the model was trained around and the map cannot draw a region the
    API would reject.
    """

    nodes: list[SnapNode]
    bounds: MapBounds


@router.get("")
def list_nodes(request: Request) -> NodesResponse:
    """List the training nodes that meet the snap threshold, and the trained bounding box.

    The list travels with the bundle rather than being rebuilt by the client, so a
    click lands on an intersection the model was trained around and the client
    posts coordinates the model has seen neighbours of (ADR 0003). The box is the one
    ``validate_row`` accepts a point inside, so the client's drawn region and the
    server's rule are one definition rather than a copy that can drift.

    :raises HTTPException: With 503 when no registry was published.
    """
    served = registry.required(request)
    return NodesResponse(
        nodes=[SnapNode(lat=latitude, lng=longitude) for latitude, longitude in served.nodes],
        bounds=served.bounds,
    )
