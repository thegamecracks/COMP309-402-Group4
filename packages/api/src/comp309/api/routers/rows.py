"""The held-out rows a client can predict, and the labels each one answers to."""

import logging

from comp309.api import registry
from comp309.predictor.rows import TestRows
from fastapi import APIRouter, Request

__all__ = ("list_test_rows", "router")

router = APIRouter(tags=["Rows"])
log = logging.getLogger(__name__)


@router.get("")
def list_test_rows(request: Request) -> TestRows:
    """List the rows the registry's split holds out, with both of their true labels.

    The response is the artifact itself, so the client fills a prediction request by
    copying a row's five inputs and can compare every candidate's decision against the
    labels beside them. The rows are a sample drawn by stage 6 rather than the whole
    partition: enough to scroll through, small enough to send once at load.

    :raises HTTPException: With 503 when no registry was published.
    """
    return registry.required(request).test_rows
