"""The map endpoint, which reads the nodes and the bounding box the bundle carries."""

from fastapi.testclient import TestClient
from support import NODES


def test_nodes_returns_the_bundles_snap_nodes_and_box(client: TestClient) -> None:
    """The client snaps a click to these and draws this box, so both shapes are the contract.

    The box's edges are spelled out rather than read back from ``support.BOUNDS``: the
    fixture's box is a ``(low, high)`` pair per column, and naming the compass edges is
    exactly the mapping this route can get wrong.
    """
    response = client.get("/api/nodes")

    assert response.status_code == 200
    assert response.json() == {
        "nodes": [{"lat": latitude, "lng": longitude} for latitude, longitude in NODES],
        "bounds": {"south": 43.5, "north": 43.7, "west": -79.6, "east": -79.4},
    }


def test_nodes_reports_an_unbuilt_registry(empty_client: TestClient) -> None:
    """There is no node list, and no box, without a bundle to take them from."""
    response = empty_client.get("/api/nodes")

    assert response.status_code == 503
    assert "comp309-predictor evaluate" in response.json()["detail"]
