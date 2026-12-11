"""The training intersections a client may snap a map click onto."""

import logging

from comp309.api import registry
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
    """The nodes the client snaps to, which are the ones the bundles were fitted on."""

    nodes: list[SnapNode]


@router.get("")
def list_nodes(request: Request) -> NodesResponse:
    """List the training nodes that meet the snap threshold.

    The list travels with the bundle rather than being rebuilt by the client, so a
    click lands on an intersection the model was trained around and the client
    posts coordinates the model has seen neighbours of (ADR 0003).

    :raises HTTPException: With 503 when no registry was published.
    """
    served = registry.required(request)
    return NodesResponse(
        nodes=[SnapNode(lat=latitude, lng=longitude) for latitude, longitude in served.nodes],
    )
