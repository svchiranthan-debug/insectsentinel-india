"""
Explainable Risk Engine for InsectSentinel India
Calculates normalized multi-factor ecological/agricultural risk score (0-100).
Employs strict scientific phrasing without claiming definitive infestation.
"""

from typing import Dict, Any
from backend.config import settings

class RiskEngine:
    """
    Computes explainable surveillance risk score based on 5 key components:
    1. Species Risk: Inherent invasiveness/pest potential vs beneficial status
    2. Activity Component: Current detection count normalized against threshold
    3. Frequency Component: Detections per hour/day rate
    4. Trend Component: Percentage delta over rolling 7-day window
    5. Spatial Concentration: Density of co-located detections within radius
    """

    def __init__(
        self,
        w_species: float = settings.WEIGHT_SPECIES,
        w_activity: float = settings.WEIGHT_ACTIVITY,
        w_frequency: float = settings.WEIGHT_FREQUENCY,
        w_trend: float = settings.WEIGHT_TREND,
        w_spatial: float = settings.WEIGHT_SPATIAL,
    ):
        self.w_species = w_species
        self.w_activity = w_activity
        self.w_frequency = w_frequency
        self.w_trend = w_trend
        self.w_spatial = w_spatial

    def calculate_risk(
        self,
        species_risk_weight: float,     # 0.0 to 1.0 (e.g., 0.10 for Apis, 0.95 for Tuta)
        current_activity_count: int,   # recent observation count
        daily_frequency: float,        # observations per day
        trend_change_pct: float,       # -100% to +300%
        spatial_cluster_size: int = 1  # count of detections in same region
    ) -> Dict[str, Any]:
        # 1. Species risk component (0 - 100)
        c_species = species_risk_weight * 100.0

        # 2. Activity component (normalized 0-100, saturates at 40 detections)
        c_activity = min(100.0, (current_activity_count / 30.0) * 100.0)

        # 3. Frequency component (normalized 0-100, saturates at 15/day)
        c_freq = min(100.0, (daily_frequency / 15.0) * 100.0)

        # 4. Trend component (baseline 0%, mapped from -50% to +100%)
        # Positive surge increases risk; negative trend drops risk
        if trend_change_pct <= 0:
            c_trend = max(0.0, 30.0 + (trend_change_pct * 0.3))
        else:
            c_trend = min(100.0, 30.0 + (trend_change_pct * 0.7))

        # 5. Spatial concentration component (0-100, saturates at 10 clustered events)
        c_spatial = min(100.0, (spatial_cluster_size / 8.0) * 100.0)

        # Weighted composite score
        composite = (
            (self.w_species * c_species) +
            (self.w_activity * c_activity) +
            (self.w_frequency * c_freq) +
            (self.w_trend * c_trend) +
            (self.w_spatial * c_spatial)
        )

        score = round(max(0.0, min(100.0, composite)), 1)

        # Categorize into standard institutional tiers
        if score <= 25.0:
            level = "LOW"
            color = "green"
            guidance = "Routine baseline surveillance. No intervention needed."
        elif score <= 50.0:
            level = "MODERATE"
            color = "yellow"
            guidance = "Noticeable activity. Routine monitoring station check advised."
        elif score <= 75.0:
            level = "HIGH"
            color = "orange"
            guidance = "Elevated activity detected. Prompt field verification recommended by local KVK officer."
        else:
            level = "CRITICAL"
            color = "red"
            guidance = "Potential surveillance hotspot alert. Immediate field inspection recommended."

        explanation = (
            f"Species factor contributes {c_species * self.w_species:.1f} pts (weight {self.w_species}). "
            f"Activity level adds {c_activity * self.w_activity:.1f} pts. "
            f"Temporal trend ({trend_change_pct:+.1f}%) contributes {c_trend * self.w_trend:.1f} pts. "
            f"Spatial clustering contributes {c_spatial * self.w_spatial:.1f} pts."
        )

        return {
            "score": score,
            "level": level,
            "color": color,
            "components": {
                "species_risk": round(c_species, 1),
                "activity": round(c_activity, 1),
                "frequency": round(c_freq, 1),
                "trend": round(c_trend, 1),
                "spatial": round(c_spatial, 1)
            },
            "scientific_explanation": explanation,
            "recommended_action": guidance,
            "disclaimer": "Risk score indicates potential surveillance priority and does not constitute field confirmation."
        }

risk_engine = RiskEngine()
