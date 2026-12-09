"""The classification endpoints that turn features into predictions."""

import logging
import random

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter(tags=["Classification"])
log = logging.getLogger(__name__)


class DecisionResult(BaseModel):
    """A single model's prediction for one set of features."""

    value: float
    """An example value."""


@router.post("")
async def make_decision_with_model(model: str, features: list[object]) -> DecisionResult:
    """Make a prediction with the given model and input."""
    value = random.random()  # noqa: S311
    return DecisionResult(value=value)


@router.post("/all")
async def make_decision_with_all_models(features: list[object]) -> dict[str, DecisionResult]:
    """Make a prediction across all models with the given input."""
    value = random.random()  # noqa: S311
    return {"model_1": DecisionResult(value=value)}
