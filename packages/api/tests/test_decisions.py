"""The classification endpoints, which score one row through the served bundles."""

from typing import Any

from comp309.predictor.evaluation import Manifest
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
    """One row scores through the candidate's pipeline, and every value comes from it."""
    body = _post(client, ROW)

    assert body["model"] == VRU
    assert body["threshold"] == 0.2
    assert body["decision"] == ("VRU" if body["probability"] >= body["threshold"] else "not VRU")
    assert body["decision"] == "VRU"


def test_decision_echoes_the_cutoff_the_manifest_published(
    client: TestClient,
    manifest: Manifest,
) -> None:
    """A caller can reproduce the decision from the response alone (ADR 0010)."""
    served = {model.id: model.threshold for model in manifest.models}

    body = _post(client, ROW)

    assert body["threshold"] == served[VRU]


def test_decision_flips_when_the_row_does(client: TestClient) -> None:
    """The same candidate answers a row on the other side of the fitted boundary."""
    body = _post(client, {**ROW, "OCC_HOUR": 0})

    assert body["decision"] == "not VRU"
    assert 0.0 <= body["probability"] < 0.5


def test_decision_names_the_cyclist_label_as_bicycle(client: TestClient) -> None:
    """The manifest label and the decision the client shows agree on ``BICYCLE``."""
    body = _post(client, ROW, model=CYCLIST)

    assert body["model"] == CYCLIST
    assert body["decision"] == (
        "BICYCLE" if body["probability"] >= body["threshold"] else "not BICYCLE"
    )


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


def _compare(client: TestClient, row: dict[str, Any]) -> dict[str, Any]:
    response = client.post("/api/decisions/all", json=row)
    assert response.status_code == 200, response.text
    return response.json()


def test_compare_all_answers_with_every_candidate_in_manifest_order(
    client: TestClient,
    manifest: Manifest,
) -> None:
    """The comparison is the matrix, not a re-sorted subset of it."""
    decisions = _compare(client, ROW)["decisions"]

    assert [decision["model"] for decision in decisions] == [model.id for model in manifest.models]
    assert [decision["threshold"] for decision in decisions] == [
        model.threshold for model in manifest.models
    ]
    assert all(0.0 <= decision["probability"] <= 1.0 for decision in decisions)


def test_compare_all_names_each_label_in_its_own_vocabulary(client: TestClient) -> None:
    """The same probability reads as ``VRU`` for one candidate and ``BICYCLE`` for the other."""
    decisions = _compare(client, ROW)["decisions"]

    assert decisions[0]["probability"] == decisions[1]["probability"]
    assert decisions[0]["decision"] == "VRU"
    assert decisions[1]["decision"] == "BICYCLE"


def test_compare_all_rejects_a_value_the_bundles_do_not_accept(client: TestClient) -> None:
    """The row is validated once, against the values every candidate was fitted on."""
    response = client.post("/api/decisions/all", json={**ROW, "LAT_WGS84": 50.0})

    assert response.status_code == 400
    assert response.json()["detail"] == "LAT_WGS84: must be within 43.500000 and 43.700000"


def test_compare_all_requires_every_feature(client: TestClient) -> None:
    """A missing field is refused before any candidate is asked."""
    response = client.post("/api/decisions/all", json={"OCC_HOUR": 1})

    assert response.status_code == 422
    assert {error["loc"][-1] for error in response.json()["detail"]} == {
        "OCC_DOW",
        "OCC_MONTH",
        "LAT_WGS84",
        "LONG_WGS84",
    }


def test_compare_all_reports_an_unbuilt_registry(empty_client: TestClient) -> None:
    """A comparison needs the matrix, which an unevaluated checkout does not have."""
    response = empty_client.post("/api/decisions/all", json=ROW)

    assert response.status_code == 503
    assert "comp309-predictor evaluate" in response.json()["detail"]
