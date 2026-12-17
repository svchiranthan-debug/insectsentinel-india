#!/usr/bin/env python3
"""
backend/services/review_prioritizer.py
Human-in-the-Loop Review Priority Ranking Engine (Phase 5I)
Workflow:
AI DETECTION -> PENDING REVIEW -> RESEARCHER / KVK REVIEW -> FIELD VERIFIED / FALSE ALERT / UNCERTAIN

Calculates Review Priority Score (0-100) based on:
- Risk Level (25%)
- Unusual Temporal Trend (20%)
- Spatial Cluster Co-location (20%)
- Classifier Uncertainty / Boundary Margin (15%)
- OOD Ambiguity near tau threshold (10%)
- Repeated Recent Detections (10%)
"""

from typing import Dict, Any, List

class ReviewPrioritizer:
    WEIGHT_RISK = 0.25
    WEIGHT_TREND = 0.20
    WEIGHT_SPATIAL = 0.20
    WEIGHT_CLASSIFIER_UNCERTAINTY = 0.15
    WEIGHT_OOD_AMBIGUITY = 0.10
    WEIGHT_REPEAT = 0.10

    RISK_MAP = {
        "CRITICAL": 100.0,
        "HIGH": 75.0,
        "MODERATE": 45.0,
        "LOW": 15.0
    }

    def compute_priority_score(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """
        Computes composite review priority score (0-100) and sorting rank.
        Formula:
        Score = 0.25*Risk + 0.20*Trend + 0.20*Spatial + 0.15*Uncertainty + 0.10*OOD + 0.10*Repeat
        """
        # 1. Risk Level component
        risk_tier = observation.get("risk_level", "LOW")
        c_risk = self.RISK_MAP.get(risk_tier, 20.0)

        # 2. Trend component (Z-score mapping)
        z_score = float(observation.get("z_score", 0.0))
        if z_score >= 3.0:
            c_trend = 100.0
        elif z_score >= 2.0:
            c_trend = 75.0
        elif z_score >= 1.0:
            c_trend = 45.0
        elif z_score >= 0.0:
            c_trend = 20.0
        else:
            c_trend = 5.0

        # 3. Spatial cluster co-location
        cluster_count = int(observation.get("cluster_size", 1))
        c_spatial = min(100.0, cluster_count * 12.5)

        # 4. Classifier Uncertainty (specimens near decision boundaries need review)
        conf = float(observation.get("confidence", 0.70))
        # Distance from 0.50 margin: lower confidence -> higher review urgency
        c_uncertainty = max(0.0, min(100.0, (1.0 - conf) * 140.0))

        # 5. OOD Ambiguity near tau = 0.60
        # If confidence is in [0.52, 0.68], it is near the rejection boundary
        dist_from_tau = abs(conf - 0.60)
        c_ood = max(0.0, min(100.0, (1.0 - (dist_from_tau / 0.15)) * 100.0)) if dist_from_tau <= 0.15 else 10.0

        # 6. Repeated recent detections (last 48 hours count)
        recent_repeats = int(observation.get("recent_count_48h", 1))
        c_repeat = min(100.0, (recent_repeats / 15.0) * 100.0)

        # Composite score
        composite = (
            (self.WEIGHT_RISK * c_risk) +
            (self.WEIGHT_TREND * c_trend) +
            (self.WEIGHT_SPATIAL * c_spatial) +
            (self.WEIGHT_CLASSIFIER_UNCERTAINTY * c_uncertainty) +
            (self.WEIGHT_OOD_AMBIGUITY * c_ood) +
            (self.WEIGHT_REPEAT * c_repeat)
        )

        score = round(max(0.0, min(100.0, composite)), 1)

        if score >= 75.0:
            priority_tier = "URGENT_REVIEW"
            color = "#dc2626"
            action = "Dispatch KVK scouting officer within 24 hours."
        elif score >= 50.0:
            priority_tier = "ELEVATED_REVIEW"
            color = "#ea580c"
            action = "Review within 48 hours during routine verification queue."
        elif score >= 30.0:
            priority_tier = "STANDARD_REVIEW"
            color = "#f59e0b"
            action = "Batch review during weekly entomological audit."
        else:
            priority_tier = "ROUTINE_BASELINE"
            color = "#16a34a"
            action = "Low priority. Auto-log as routine field observation."

        return {
            "priority_score": score,
            "priority_tier": priority_tier,
            "color": color,
            "recommended_sla": action,
            "formula_decomposition": {
                "risk_component": round(c_risk * self.WEIGHT_RISK, 2),
                "trend_component": round(c_trend * self.WEIGHT_TREND, 2),
                "spatial_component": round(c_spatial * self.WEIGHT_SPATIAL, 2),
                "classifier_uncertainty": round(c_uncertainty * self.WEIGHT_CLASSIFIER_UNCERTAINTY, 2),
                "ood_ambiguity": round(c_ood * self.WEIGHT_OOD_AMBIGUITY, 2),
                "repeat_detections": round(c_repeat * self.WEIGHT_REPEAT, 2)
            }
        }

    def rank_observations_for_review(self, observations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Ranks pending observations by descending priority score."""
        ranked = []
        for o in observations:
            p_data = self.compute_priority_score(o)
            combined = {**o, **p_data}
            ranked.append(combined)
        return sorted(ranked, key=lambda x: x["priority_score"], reverse=True)

review_prioritizer = ReviewPrioritizer()

if __name__ == "__main__":
    test_obs = {
        "id": 101,
        "species": "Tuta absoluta",
        "confidence": 0.58, # Near boundary!
        "risk_level": "HIGH",
        "z_score": 2.8,
        "cluster_size": 5,
        "recent_count_48h": 9
    }
    p = review_prioritizer.compute_priority_score(test_obs)
    print("Human Review Priority Calculation Test:")
    print(f"Observation #{test_obs['id']}: Score {p['priority_score']}/100 [{p['priority_tier']}]")
    print("Formula breakdown:", p["formula_decomposition"])
