"""
Temporal & Spatial Analytics Module for InsectSentinel India
Calculates moving averages, percentage changes over rolling windows, and Z-scores against historical baselines.
"""

from typing import List, Dict, Any, Tuple
from datetime import datetime, timedelta
import math

class TemporalAnalyzer:
    """Provides statistical aggregations and trend analysis without opaque black boxes"""

    @staticmethod
    def calculate_rolling_metrics(
        observations_by_date: Dict[str, int],  # YYYY-MM-DD -> count
        window_days: int = 7
    ) -> Dict[str, Any]:
        """
        Calculates 7-day moving average and percentage change between recent window and prior window.
        """
        sorted_dates = sorted(observations_by_date.keys())
        if not sorted_dates:
            return {
                "daily_counts": {},
                "recent_total": 0,
                "prior_total": 0,
                "percentage_change": 0.0,
                "moving_average_7d": 0.0,
                "trend_direction": "STABLE"
            }

        counts = [observations_by_date[d] for d in sorted_dates]

        # Recent window vs Prior window
        if len(counts) >= (window_days * 2):
            recent_counts = counts[-window_days:]
            prior_counts = counts[-(window_days * 2):-window_days]
        elif len(counts) > window_days:
            recent_counts = counts[-window_days:]
            prior_counts = counts[:-window_days]
        else:
            recent_counts = counts
            prior_counts = []

        recent_sum = sum(recent_counts)
        prior_sum = sum(prior_counts) if prior_counts else max(1, round(recent_sum * 0.7))

        if prior_sum == 0:
            pct_change = 100.0 if recent_sum > 0 else 0.0
        else:
            pct_change = round(((recent_sum - prior_sum) / prior_sum) * 100.0, 1)

        moving_avg = round(recent_sum / max(1, len(recent_counts)), 2)

        if pct_change > 25.0:
            trend_dir = "INCREASING"
        elif pct_change < -20.0:
            trend_dir = "DECREASING"
        else:
            trend_dir = "STABLE"

        return {
            "daily_counts": observations_by_date,
            "recent_total": recent_sum,
            "prior_total": prior_sum,
            "percentage_change": pct_change,
            "moving_average_7d": moving_avg,
            "trend_direction": trend_dir
        }

    @staticmethod
    def compute_anomaly_zscore(
        current_value: float,
        historical_baseline_mean: float,
        historical_baseline_std: float
    ) -> Tuple[float, str]:
        """
        Calculates standard Z-score against historical baseline mean and standard deviation.
        Z = (X - μ) / σ
        """
        if historical_baseline_std <= 0.001:
            historical_baseline_std = 1.0

        z = (current_value - historical_baseline_mean) / historical_baseline_std
        z_rounded = round(z, 2)

        if z >= 2.5:
            status = "Unusual Surge (Z >= 2.5)"
        elif z >= 1.5:
            status = "Elevated Activity (1.5 <= Z < 2.5)"
        elif z <= -1.5:
            status = "Depressed Activity (Z <= -1.5)"
        else:
            status = "Normal Baseline Range"

        return z_rounded, status

temporal_analyzer = TemporalAnalyzer()
