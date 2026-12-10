"""The classification endpoints, which score one row through the served bundles."""

from typing import Any

from fastapi.testclient import TestClient
from support import CYCLIST, VRU

ROW = {
    "OCC_HOUR": 1,
    "OCC_DOW": "Monday",
    "OCC_MONTH": "January",
    "LAT_WGS84": 43.6,
    "LONG_WGS84": -79.5,
}


def _post(client: TestClient, row: dict[str, Any], model: str = VRU) -> dict[str, Any]:
    response = client.post("/api/decisions", json={**row, "model": model})
    assert response.status_code == 200, response.text
    return response.json()


def test_decision_returns_the_probability_and_the_name_it_supports(client: TestClient) -> None:
    """One row scores through the candidate's pipeline, and both values come from it."""
    body = _post(client, ROW)

    assert body["model"] == VRU
    assert body["decision"] == "VRU"
    assert 0.5 <= body["probability"] <= 1.0


def test_decision_flips_when_the_row_does(client: TestClient) -> None:
    """The same candidate answers a row on the other side of the fitted boundary."""
    body = _post(client, {**ROW, "OCC_HOUR": 0})

    assert body["decision"] == "not VRU"
    assert 0.0 <= body["probability"] < 0.5


def test_decision_names_the_cyclist_label_as_bicycle(client: TestClient) -> None:
    """The manifest label is ``BICYCLE_LABEL``; the decision the client shows is ``BICYCLE``."""
    body = _post(client, ROW, model=CYCLIST)

    assert body["model"] == CYCLIST
    assert body["decision"] == ("BICYCLE" if body["probability"] >= 0.5 else "not BICYCLE")


def test_decision_rejects_an_unknown_candidate(client: TestClient) -> None:
    """A caller that invents an id is told which ids exist, because none is the default."""
    response = client.post("/api/decisions", json={**ROW, "model": "vru-nope"})

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "vru-nope" in detail
    assert VRU in detail
    assert CYCLIST in detail


def test_decision_rejects_an_unknown_category(client: TestClient) -> None:
    """A category the encoder was never fitted on is refused with the values it accepts."""
    response = client.post("/api/decisions", json={**ROW, "OCC_DOW": "Funday", "model": VRU})

    assert response.status_code == 400
    assert response.json()["detail"] == "OCC_DOW: must be one of Monday, Tuesday"


def test_decision_rejects_a_point_outside_the_trained_box(client: TestClient) -> None:
    """ADR 0003: the API refuses a point the model never saw a neighbour of."""
    response = client.post("/api/decisions", json={**ROW, "LAT_WGS84": 50.0, "model": VRU})

    assert response.status_code == 400
    assert response.json()["detail"] == "LAT_WGS84: must be within 43.500000 and 43.700000"


def test_decision_requires_every_feature(client: TestClient) -> None:
    """A missing field is a request-shape error, which FastAPI's own model reports."""
    response = client.post(
        "/api/decisions",
        json={key: value for key, value in ROW.items() if key != "OCC_MONTH"} | {"model": VRU},
    )

    assert response.status_code == 422
    assert [error["loc"] for error in response.json()["detail"]] == [["body", "OCC_MONTH"]]


def test_decision_requires_a_candidate(client: TestClient) -> None:
    """There is no default candidate, because one would rank two labels against each other."""
    response = client.post("/api/decisions", json=ROW)

    assert response.status_code == 422
    assert [error["loc"] for error in response.json()["detail"]] == [["body", "model"]]


def test_decision_rejects_a_boolean_hour(client: TestClient) -> None:
    """JSON ``true`` is an int to Python, and an hour of 1 is not what the caller sent."""
    response = client.post("/api/decisions", json={**ROW, "OCC_HOUR": True, "model": VRU})

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "OCC_HOUR"]


def test_decision_rejects_a_field_the_model_never_saw(client: TestClient) -> None:
    """A3: a post-occurrence field must not be accepted just because the body carries it."""
    response = client.post("/api/decisions", json={**ROW, "PERSONS_INVOLVED": 1, "model": VRU})

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "PERSONS_INVOLVED"]


def test_decision_reports_an_unbuilt_registry(empty_client: TestClient) -> None:
    """Scoring before stage 6 runs is a missing deployment artifact, not a 500."""
    response = empty_client.post("/api/decisions", json={**ROW, "model": VRU})

    assert response.status_code == 503
    assert "comp309-predictor evaluate" in response.json()["detail"]
