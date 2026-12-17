import pytest
from fastapi.testclient import TestClient
from backend.main import app
from backend.ml.spatial_clusterer import spatial_clusterer, haversine_distance_km

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c

def test_ml_status_endpoint(client):
    res = client.get("/api/ml/status")
    assert res.status_code == 200
    data = res.json()
    assert "configured_backend" in data
    assert "status_label" in data
    assert "device" in data
    assert "ood_confidence_threshold" in data
    assert data["ood_confidence_threshold"] == 0.60
    assert data["is_real_model"] is True
    assert data["status_label"] == "REAL MODEL"

def test_ml_predict_endpoint(client):
    res = client.post("/api/ml/predict", data={
        "threshold": 0.65,
        "viewpoint": "Top",
        "forced_species": "Tuta absoluta"
    })
    assert res.status_code == 200
    data = res.json()
    assert "inference_engine" in data
    assert "detection" in data
    assert "classification" in data
    assert "risk_assessment" in data
    assert data["classification"]["species"] == "Tuta absoluta"
    assert data["detection"]["bbox"] is not None
    assert len(data["detection"]["bbox"]) == 4

def test_ood_unknown_rejection_high_threshold(client):
    # Forcing high threshold 0.99 should trigger OOD rejection
    res = client.post("/api/ml/predict", data={
        "threshold": 0.99,
        "viewpoint": "Bottom",
        "forced_species": "Tuta absoluta"
    })
    assert res.status_code == 200
    data = res.json()
    # Should be rejected to Unknown because confidence < 0.99
    assert data["classification"]["is_ood_rejected"] is True
    assert data["classification"]["species"] == "Unknown / Other Insect"
    assert "insufficient" in data["classification"]["rejection_reason"]

def test_haversine_distance():
    # Bengaluru (12.9716, 77.5946) to Kolar (13.1362, 78.1291) is ~60-70 km
    d = haversine_distance_km(12.9716, 77.5946, 13.1362, 78.1291)
    assert 50.0 <= d <= 80.0

def test_spatial_clusters_endpoint(client):
    res = client.get("/api/analytics/spatial-clusters?eps_km=50.0&min_samples=2")
    assert res.status_code == 200
    data = res.json()
    assert "clusters" in data
    assert "total_observations_analyzed" in data
    assert data["total_observations_analyzed"] > 0

def test_research_benchmark_json_loaded(client):
    res = client.get("/api/analytics/research-multiview")
    assert res.status_code == 200
    data = res.json()
    assert "provenance" in data
    assert "sections" in data
    assert "section_c_multiview" in data["sections"]
    assert "REAL EXPERIMENTAL RESULTS" in data["provenance"]["evaluation_label"]
    assert data["provenance"]["evaluation_mode"] == "REAL_EXPERIMENT"
