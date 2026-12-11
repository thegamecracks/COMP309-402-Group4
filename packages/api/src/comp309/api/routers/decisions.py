"""The classification endpoints that turn features into predictions."""

import logging
from collections.abc import Mapping

from comp309.api import registry
from comp309.predictor.model import ModelBundle
from comp309.predictor.serving import Registry, ServedModel, validate_row
from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, field_validator
from pydantic_core import PydanticCustomError

__all__ = (
    "ComparisonRequest",
    "DecisionBatch",
    "DecisionRequest",
    "DecisionResult",
    "FeatureRow",
    "make_decision_with_all_models",
    "make_decision_with_model",
    "router",
)

router = APIRouter(tags=["Classification"])
log = logging.getLogger(__name__)


class FeatureRow(BaseModel):
    """The five model inputs as one flat object of feature name to value.

    The field types are the request's shape, not its rules: ``docs/build/api.md``
    leaves the accepted values to the bundle, so a value the model never saw is a
    domain error the route reports, while a missing or mistyped field is this
    model's own 422.
    """

    model_config = ConfigDict(extra="forbid")

    OCC_HOUR: int
    OCC_DOW: str
    OCC_MONTH: str
    LAT_WGS84: float
    LONG_WGS84: float

    @field_validator("OCC_HOUR", mode="before")
    @classmethod
    def _reject_boolean_hour(cls, value: object) -> object:
        """Refuse ``true``, which pydantic would otherwise accept as the hour 1."""
        if isinstance(value, bool):
            raise PydanticCustomError("boolean", "must be an hour, not a boolean")
        return value

    @field_validator("LAT_WGS84", "LONG_WGS84", mode="before")
    @classmethod
    def _reject_boolean_coordinate(cls, value: object) -> object:
        """Refuse a boolean coordinate for the same reason as the hour."""
        if isinstance(value, bool):
            raise PydanticCustomError("boolean", "must be a number, not a boolean")
        return value


class DecisionRequest(FeatureRow):
    """One row and the candidate to ask."""

    model: str
    """The candidate to ask. Required, because no candidate is the default (ADR 0007)."""


class ComparisonRequest(FeatureRow):
    """One row, for every served candidate to answer."""


class DecisionResult(BaseModel):
    """One candidate's decision for one row, and the evidence behind it."""

    decision: str
    """The positive class name at or above the threshold, otherwise its negation."""
    probability: float
    """The pipeline's positive-class probability, unrounded."""
    threshold: float
    """The cutoff this candidate applied, so the decision reads without a second lookup."""
    model: str
    """The candidate that answered."""


class DecisionBatch(BaseModel):
    """Every served candidate's decision for the same row."""

    decisions: list[DecisionResult]


@router.post("")
def make_decision_with_model(request: Request, body: DecisionRequest) -> DecisionResult:
    """Score one row with the named candidate.

    The row is validated against that candidate's own bundle and scored by its
    pipeline; the app applies no transform of its own.

    :raises HTTPException: With 400 for an unknown candidate or a value the bundle
        does not accept, and 503 when no registry was published.
    """
    served = registry.required(request)
    model = _candidate(served, body.model)
    row = body.model_dump(exclude={"model"})
    _require_servable(model.bundle, row)
    return _score(model, row)


@router.post("/all")
def make_decision_with_all_models(request: Request, body: ComparisonRequest) -> DecisionBatch:
    """Score one row with every served candidate, in the manifest's order.

    The row is validated once against the first candidate's bundle, because the
    registry refuses a directory whose bundles disagree about the accepted values.

    :raises HTTPException: With 400 for a value the bundles do not accept, and 503
        when no registry was published.
    """
    served = registry.required(request)
    row = body.model_dump()
    _require_servable(served.models[0].bundle, row)
    return DecisionBatch(decisions=[_score(model, row) for model in served.models])


def _candidate(served: Registry, candidate_id: str) -> ServedModel:
    """Return the named candidate, or refuse the request listing the ones that exist."""
    model = served.get(candidate_id)
    if model is None:
        accepted = ", ".join(served_model.id for served_model in served.models)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"unknown model {candidate_id!r}; accepted: {accepted}",
        )
    return model


def _require_servable(bundle: ModelBundle, row: Mapping[str, object]) -> None:
    """Refuse a row the bundle cannot score, naming each field and what it accepts."""
    errors = validate_row(bundle, row)
    if errors:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=_message(errors),
        )


def _score(model: ServedModel, row: Mapping[str, object]) -> DecisionResult:
    """Ask one candidate for its decision and the probability behind it."""
    probability = model.probability(row)
    return DecisionResult(
        decision=model.decision(probability),
        probability=probability,
        threshold=model.threshold,
        model=model.id,
    )


def _message(errors: dict[str, str]) -> str:
    """Flatten the bundle's refusals into the one string ``detail`` carries."""
    return "; ".join(f"{name}: {reason}" for name, reason in errors.items())
