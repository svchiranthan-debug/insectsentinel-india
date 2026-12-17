import pytest
from fastapi.testclient import TestClient
from backend.main import app

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c

def test_health_endpoint(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "HEALTHY"

def test_dashboard_kpis(client):
    res = client.get("/api/dashboard/stats")
    assert res.status_code == 200
    data = res.json()
    assert "total_observations" in data
    assert data["total_observations"] > 0
    assert "active_monitoring_stations" in data
    assert data["active_monitoring_stations"] >= 5

def test_list_species(client):
    res = client.get("/api/species")
    assert res.status_code == 200
    species = res.json()
    assert len(species) >= 8
    names = [s["scientific_name"] for s in species]
    assert "Apis cerana" in names
    assert "Tuta absoluta" in names
    assert "Unknown / Other Insect" in names

def test_list_stations(client):
    res = client.get("/api/stations")
    assert res.status_code == 200
    stations = res.json()
    assert len(stations) >= 5
    ids = [s["id"] for s in stations]
    assert "BLR-001" in ids
    assert "KOL-002" in ids

def test_list_observations(client):
    res = client.get("/api/observations?limit=10")
    assert res.status_code == 200
    obs = res.json()
    assert len(obs) == 10
    first = obs[0]
    assert "confidence" in first
    assert "viewpoint" in first

def test_csv_export(client):
    res = client.get("/api/observations/export/csv")
    assert res.status_code == 200
    assert "text/csv" in res.headers["content-type"]
    assert "Timestamp (UTC)" in res.text

def test_simulate_detection_pipeline(client):
    res = client.post("/api/demo/simulate-detection")
    assert res.status_code == 200
    data = res.json()
    assert "observation" in data
    assert "risk_breakdown" in data
    assert data["observation"]["activity_score"] >= 0.0

def test_human_verification_flow(client):
    # Get an unverified observation
    obs_res = client.get("/api/observations?verification_status=AI_DETECTED&limit=1")
    obs_list = obs_res.json()
    if obs_list:
        target_id = obs_list[0]["id"]
        verify_res = client.post("/api/verification", json={
            "observation_id": target_id,
            "decision": "FIELD_VERIFIED",
            "verifier_role": "Researcher / KVK Officer",
            "verifier_name": "Dr. Testing Entomologist",
            "notes": "Verified by automated unit test."
        })
        assert verify_res.status_code == 200
        assert verify_res.json()["decision"] == "FIELD_VERIFIED"

        # Check detail endpoint reflects verification
        detail_res = client.get(f"/api/observations/{target_id}")
        assert detail_res.status_code == 200
        assert detail_res.json()["observation"]["verification_status"] == "FIELD_VERIFIED"
