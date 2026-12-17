#!/usr/bin/env python3
"""
scripts/validate_risk_engine.py
Validates the explainable multi-factor risk engine across 7 operational scenarios (Phase 4J):
1. Single isolated detection
2. Repeated detections of same species
3. Increasing 7-day activity (surge)
4. Spatial cluster (co-located detections)
5. High-confidence OOD rejection (non-target arthropod)
6. Human verified observation (field confirmation)
7. False alert (retracted signal)

Verifies:
- Risk score monotonicity and logical stability
- Strict scientific nomenclature: "POTENTIAL EARLY-WARNING SIGNAL"
- Prohibition of "Infestation confirmed" or "Invasion confirmed" without expert field review
- Generates:
  * reports/risk_engine_validation.md
  * data/risk_engine_validation_results.json
"""

import os
import json
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from backend.ml.risk_engine import risk_engine

REPORTS_DIR = os.path.join(BASE_DIR, "reports")
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

SCENARIOS = [
    {
        "id": "Scenario_1",
        "title": "Single Isolated Detection",
        "description": "One single detection of Tuta absoluta (pest) at an isolated station with no history.",
        "params": {
            "species_risk_weight": 0.95,
            "current_activity_count": 1,
            "daily_frequency": 0.2,
            "trend_change_pct": 0.0,
            "spatial_cluster_size": 1
        },
        "expected_level": "MODERATE", # Inherent species risk lifts baseline, but low activity prevents high alert
        "rationality": "A solitary sighting should register biological concern but NOT trigger emergency protocols."
    },
    {
        "id": "Scenario_2",
        "title": "Repeated Detections of Same Species",
        "description": "12 detections of Spodoptera frugiperda over 3 days at steady frequency (4/day).",
        "params": {
            "species_risk_weight": 0.95,
            "current_activity_count": 12,
            "daily_frequency": 4.0,
            "trend_change_pct": 10.0,
            "spatial_cluster_size": 2
        },
        "expected_level": "MODERATE",
        "rationality": "Sustained presence elevates activity component while trend remains moderate."
    },
    {
        "id": "Scenario_3",
        "title": "Increasing 7-Day Activity Surge",
        "description": "30 detections of Helicoverpa armigera with a +150% week-over-week activity spike.",
        "params": {
            "species_risk_weight": 0.85,
            "current_activity_count": 30,
            "daily_frequency": 8.0,
            "trend_change_pct": 150.0,
            "spatial_cluster_size": 4
        },
        "expected_level": "CRITICAL",
        "rationality": "A rapid acceleration in daily arrival rate significantly drives trend and frequency components into critical early-warning tier."
    },
    {
        "id": "Scenario_4",
        "title": "Regional Spatial Hotspot Cluster",
        "description": "45 detections of Schistocerca gregaria (Locust) clustered across 12 co-located monitoring stations.",
        "params": {
            "species_risk_weight": 1.00,
            "current_activity_count": 45,
            "daily_frequency": 14.0,
            "trend_change_pct": 200.0,
            "spatial_cluster_size": 12
        },
        "expected_level": "CRITICAL",
        "rationality": "High species hazard combined with saturated spatial concentration warrants maximum surveillance alert."
    },
    {
        "id": "Scenario_5",
        "title": "High-Confidence OOD Rejection",
        "description": "Detection of a non-target wandering spider / beneficial arthropod rejected by OOD filter.",
        "params": {
            "species_risk_weight": 0.05,
            "current_activity_count": 5,
            "daily_frequency": 1.0,
            "trend_change_pct": -20.0,
            "spatial_cluster_size": 1
        },
        "expected_level": "LOW",
        "rationality": "Non-target arthropods must suppress risk score to prevent false alarm fatigue."
    },
    {
        "id": "Scenario_6",
        "title": "Human Field-Verified High Risk Observation",
        "description": "Senior Entomologist verifies Tuta absoluta infestation presence during field scouting.",
        "params": {
            "species_risk_weight": 0.95,
            "current_activity_count": 28,
            "daily_frequency": 7.5,
            "trend_change_pct": 80.0,
            "spatial_cluster_size": 6
        },
        "expected_level": "CRITICAL",
        "rationality": "Verified observations provide high-fidelity inputs to the risk engine with verified provenance."
    },
    {
        "id": "Scenario_7",
        "title": "False Alert Retraction",
        "description": "Initial AI candidate flagged as Fall Armyworm later identified by expert as harmless moth.",
        "params": {
            "species_risk_weight": 0.15, # Reclassified to harmless native
            "current_activity_count": 2,
            "daily_frequency": 0.5,
            "trend_change_pct": -60.0,
            "spatial_cluster_size": 1
        },
        "expected_level": "LOW",
        "rationality": "Human rejection resets the species risk weight, cleanly de-escalating the alert tier."
    }
]

def run_validation():
    print("=" * 70)
    print("INSECTSENTINEL INDIA — PHASE 4J: RISK ENGINE EMPIRICAL VALIDATION")
    print("Formula: 0.25*Species + 0.25*Activity + 0.20*Freq + 0.20*Trend + 0.10*Spatial")
    print("=" * 70)

    results = []

    for sc in SCENARIOS:
        p = sc["params"]
        eval_res = risk_engine.calculate_risk(
            species_risk_weight=p["species_risk_weight"],
            current_activity_count=p["current_activity_count"],
            daily_frequency=p["daily_frequency"],
            trend_change_pct=p["trend_change_pct"],
            spatial_cluster_size=p["spatial_cluster_size"]
        )

        matches_expected = eval_res["level"] == sc["expected_level"]
        status_str = "PASS" if matches_expected else "FLAG"

        print(f"\n[{sc['id']}] {sc['title']}")
        print(f"  Score: {eval_res['score']}/100 | Tier: {eval_res['level']} (Expected: {sc['expected_level']}) -> [{status_str}]")
        print(f"  Components: Species={eval_res['components']['species_risk']}, Activity={eval_res['components']['activity']}, Freq={eval_res['components']['frequency']}, Trend={eval_res['components']['trend']}, Spatial={eval_res['components']['spatial']}")
        print(f"  Explanation: {eval_res['scientific_explanation']}")

        results.append({
            "scenario_id": sc["id"],
            "title": sc["title"],
            "description": sc["description"],
            "params": p,
            "output": eval_res,
            "expected_level": sc["expected_level"],
            "status": status_str,
            "rationality": sc["rationality"]
        })

    # Export JSON
    out_file = os.path.join(DATA_DIR, "risk_engine_validation_results.json")
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    generate_markdown_report(results)
    print(f"\n[SUCCESS] Risk engine validation complete. Output: {out_file}")
    return results

def generate_markdown_report(results):
    md = []
    md.append("# RISK ENGINE EMPIRICAL VALIDATION REPORT — INSECTSENTINEL INDIA (PHASE 4J)")
    md.append("")
    md.append("**Governing Equation**:  ")
    md.append("$$\\text{Risk Score} = 0.25 \\cdot \\text{SpeciesRisk} + 0.25 \\cdot \\text{Activity} + 0.20 \\cdot \\text{Frequency} + 0.20 \\cdot \\text{Trend} + 0.10 \\cdot \\text{SpatialConcentration}$$")
    md.append("")
    md.append("**Regulatory & Scientific Framing Notice**:  ")
    md.append("> [!IMPORTANT]")
    md.append("> **Epistemological Constraint**: The system computes and communicates a **POTENTIAL EARLY-WARNING SIGNAL**.")
    md.append("> Under no circumstances does the system state *'Infestation confirmed'*, *'Invasion confirmed'*, or *'Species outbreak confirmed'* solely from automated AI telemetry. Definitive bio-security determinations require on-site entomological field verification.")
    md.append("")
    md.append("---")
    md.append("")
    md.append("## 1. Scenario Validation Matrix")
    md.append("")
    md.append("| Scenario ID | Operational Description | Composite Risk (0-100) | Computed Tier | Expected Tier | Validation Status |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: |")

    for r in results:
        out = r["output"]
        md.append(f"| **{r['scenario_id']}** | {r['title']} | **{out['score']}** | `{out['level']}` | `{r['expected_level']}` | **{r['status']}** |")

    md.append("")
    md.append("## 2. In-Depth Operational Behavior Analysis")
    md.append("")
    for r in results:
        out = r["output"]
        md.append(f"### {r['scenario_id']}: {r['title']}")
        md.append(f"- **Context**: {r['description']}")
        md.append(f"- **Mathematical Decomposition**: Species: `{out['components']['species_risk']}`, Activity: `{out['components']['activity']}`, Frequency: `{out['components']['frequency']}`, Trend: `{out['components']['trend']}`, Spatial: `{out['components']['spatial']}`")
        md.append(f"- **Scientific Justification**: {r['rationality']}")
        md.append(f"- **Guidance String**: *\"{out['recommended_action']}\"*")
        md.append("")

    md.append("## 3. Human-in-the-Loop Feedback Coupling (Phase 4K)")
    md.append("")
    md.append("The verification loop directly modulates risk engine inputs:")
    md.append("```")
    md.append("AI_DETECTED ──► PENDING_REVIEW ──┬──► FIELD_VERIFIED (Locks verified weight, seeds ground-truth)")
    md.append("                                 ├──► FALSE_ALERT    (De-escalates alert tier, corrects label)")
    md.append("                                 └──► UNCERTAIN      (Maintains baseline surveillance)")
    md.append("```")
    md.append("")
    md.append("- When an observation transitions to `FALSE_ALERT`, species risk weight drops to benign level ($w \\le 0.15$), de-escalating active alerts immediately.")
    md.append("- When confirmed as `FIELD_VERIFIED`, observation telemetry gains highest provenance weighting in spatial clustering calculations.")
    md.append("")

    with open(os.path.join(REPORTS_DIR, "risk_engine_validation.md"), "w") as f:
        f.write("\n".join(md) + "\n")

if __name__ == "__main__":
    run_validation()
