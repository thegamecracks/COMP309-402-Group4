"""The snap-node endpoint, which reads the nodes the bundle carries."""

from fastapi.testclient import TestClient
from support import NODES


def test_nodes_returns_the_bundles_snap_nodes(client: TestClient) -> None:
    """The client snaps a click to these, so the shape and the order are both the contract."""
    response = client.get("/api/nodes")

    assert response.status_code == 200
    assert response.json() == {
        "nodes": [{"lat": latitude, "lng": longitude} for latitude, longitude in NODES],
    }


def test_nodes_reports_an_unbuilt_registry(empty_client: TestClient) -> None:
    """There is no node list without a bundle to take it from."""
    response = empty_client.get("/api/nodes")

    assert response.status_code == 503
    assert "comp309-predictor evaluate" in response.json()["detail"]
