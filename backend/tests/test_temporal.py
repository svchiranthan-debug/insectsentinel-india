import pytest
from backend.ml.temporal_analyzer import TemporalAnalyzer

def test_rolling_metrics_increasing():
    analyzer = TemporalAnalyzer()
    # 14 days of observations showing clear increase
    # Prior 7 days: 2 each (sum 14), Recent 7 days: 6 each (sum 42)
    obs_by_date = {f"2026-08-{i+1:02d}": 2 for i in range(7)}
    obs_by_date.update({f"2026-08-{i+8:02d}": 6 for i in range(7)})

    metrics = analyzer.calculate_rolling_metrics(obs_by_date, window_days=7)
    assert metrics["recent_total"] == 42
    assert metrics["prior_total"] == 14
    assert metrics["percentage_change"] == 200.0
    assert metrics["trend_direction"] == "INCREASING"
    assert metrics["moving_average_7d"] == 6.0

def test_anomaly_zscore_surge():
    analyzer = TemporalAnalyzer()
    # Current value 25.0 against historical baseline mean 8.0 with std 4.0
    # Z = (25 - 8) / 4 = 4.25
    z, status = analyzer.compute_anomaly_zscore(25.0, 8.0, 4.0)
    assert z == 4.25
    assert "Unusual Surge" in status
