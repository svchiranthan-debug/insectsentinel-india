import pytest
from backend.ml.risk_engine import RiskEngine

def test_risk_engine_low_risk_beneficial():
    engine = RiskEngine()
    # Apis cerana (weight 0.10), 5 detections, low frequency, stable trend
    result = engine.calculate_risk(
        species_risk_weight=0.10,
        current_activity_count=5,
        daily_frequency=1.0,
        trend_change_pct=5.0,
        spatial_cluster_size=1
    )
    assert result["score"] < 30.0
    assert result["level"] in ["LOW", "MODERATE"]
    assert "Risk score indicates potential surveillance priority" in result["disclaimer"]

def test_risk_engine_critical_invasive_surge():
    engine = RiskEngine()
    # Tuta absoluta (weight 0.92), 35 detections, high frequency, surge +80%
    result = engine.calculate_risk(
        species_risk_weight=0.92,
        current_activity_count=35,
        daily_frequency=12.0,
        trend_change_pct=80.0,
        spatial_cluster_size=8
    )
    assert result["score"] >= 70.0
    assert result["level"] in ["HIGH", "CRITICAL"]
    assert "components" in result
    assert result["components"]["species_risk"] == 92.0
