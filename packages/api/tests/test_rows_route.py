"""The test-row endpoint, which offers the split the registry was scored on."""

from typing import Any

from comp309.predictor.columns import FEATURE_COLUMNS
from fastapi.testclient import TestClient
from support import SAMPLE


def test_rows_serves_the_sample_with_both_true_labels(client: TestClient) -> None:
    """A client fills a request from these five fields and compares both labels beside it.

    The first row is spelled out rather than read back from ``SAMPLE``: the field names
    on the wire are what a copied request depends on, and this is the route that could
    rename or reorder them.
    """
    response = client.get("/api/test-rows")

    assert response.status_code == 200
    body = response.json()
    assert body["sampled"] == len(SAMPLE)
    assert body["rows"][0] == {
        "index": 0,
        "OCC_HOUR": 0,
        "OCC_DOW": "Monday",
        "OCC_MONTH": "January",
        "LAT_WGS84": 43.6,
        "LONG_WGS84": -79.5,
        "VRU": True,
        "BICYCLE": False,
    }
    assert [row["index"] for row in body["rows"]] == sorted(row["index"] for row in body["rows"])


def test_rows_describes_the_split_the_models_endpoint_reports(client: TestClient) -> None:
    """The table's caption and the scores' caption are one summary, not two that can drift."""
    rows = client.get("/api/test-rows").json()
    models = client.get("/api/models").json()

    assert rows["test"] == models["test"]


def test_every_served_row_can_be_predicted(client: TestClient) -> None:
    """A row the client offers is a request the API accepts, which is the whole point."""
    rows = client.get("/api/test-rows").json()["rows"]

    for row in rows:
        request: dict[str, Any] = {name: row[name] for name in FEATURE_COLUMNS}
        response = client.post("/api/decisions/all", json=request)
        assert response.status_code == 200, response.text


def test_rows_reports_an_unbuilt_registry(empty_client: TestClient) -> None:
    """There are no rows without the split the registry was measured on."""
    response = empty_client.get("/api/test-rows")

    assert response.status_code == 503
    assert "comp309-predictor evaluate" in response.json()["detail"]
