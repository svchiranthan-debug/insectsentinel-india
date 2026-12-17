from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from sqlalchemy import func
from datetime import datetime, timedelta
from typing import Dict, Any, List
from backend.database import get_db
from backend.models import InsectObservation, MonitoringStation, EarlyWarningAlert
from backend.ml.temporal_analyzer import temporal_analyzer

router = APIRouter(prefix="/analytics", tags=["Analytics & Research"])

@router.get("/temporal")
def get_temporal_analytics(species: str = None, db: Session = Depends(get_db)):
    thirty_days_ago = datetime.utcnow() - timedelta(days=30)
    query = db.query(InsectObservation).filter(InsectObservation.timestamp >= thirty_days_ago)
    if species:
        query = query.filter(InsectObservation.species == species)
    
    obs = query.all()

    # Aggregate by date
    by_date: Dict[str, int] = {}
    for i in range(30):
        d_str = (thirty_days_ago + timedelta(days=i+1)).strftime("%Y-%m-%d")
        by_date[d_str] = 0

    for o in obs:
        d_str = o.timestamp.strftime("%Y-%m-%d")
        if d_str in by_date:
            by_date[d_str] += 1

    rolling_metrics = temporal_analyzer.calculate_rolling_metrics(by_date, window_days=7)
    
    # Calculate baseline Z-score
    counts = list(by_date.values())
    mean_val = sum(counts) / max(1, len(counts))
    variance = sum((x - mean_val) ** 2 for x in counts) / max(1, len(counts))
    std_val = max(0.5, variance ** 0.5)
    
    recent_daily_avg = rolling_metrics["moving_average_7d"]
    z_score, anomaly_status = temporal_analyzer.compute_anomaly_zscore(recent_daily_avg, mean_val, std_val)

    # 4-week progression example
    week4 = counts[-7:] if len(counts) >= 7 else counts
    week3 = counts[-14:-7] if len(counts) >= 14 else [0]
    week2 = counts[-21:-14] if len(counts) >= 21 else [0]
    week1 = counts[-28:-21] if len(counts) >= 28 else [0]

    return {
        "species_filter": species or "All Species",
        "time_series_30d": [{"date": k, "count": v} for k, v in sorted(by_date.items())],
        "metrics": rolling_metrics,
        "statistical_baseline": {
            "mean_daily_detections": round(mean_val, 2),
            "std_deviation": round(std_val, 2),
            "recent_7d_zscore": z_score,
            "anomaly_status": anomaly_status
        },
        "weekly_progression": [
            {"week": "Week 1 (28-21d ago)", "detections": sum(week1)},
            {"week": "Week 2 (21-14d ago)", "detections": sum(week2)},
            {"week": "Week 3 (14-7d ago)", "detections": sum(week3)},
            {"week": "Week 4 (Recent 7d)", "detections": sum(week4)}
        ]
    }

@router.get("/spatial")
def get_spatial_surveillance_data(db: Session = Depends(get_db)):
    stations = db.query(MonitoringStation).all()
    seven_days_ago = datetime.utcnow() - timedelta(days=7)

    station_nodes = []
    for st in stations:
        obs_count = db.query(InsectObservation).filter(
            InsectObservation.camera_id == st.id,
            InsectObservation.timestamp >= seven_days_ago
        ).count()

        high_risk_count = db.query(InsectObservation).filter(
            InsectObservation.camera_id == st.id,
            InsectObservation.timestamp >= seven_days_ago,
            InsectObservation.risk_level.in_(["HIGH", "CRITICAL"])
        ).count()

        # Determine spatial status
        if high_risk_count >= 5:
            status = "POTENTIAL_HOTSPOT"
            color = "#dc2626"  # Red
        elif obs_count >= 15 or high_risk_count >= 2:
            status = "ELEVATED"
            color = "#f59e0b"  # Orange / Amber
        else:
            status = "NORMAL"
            color = "#0d9488"  # Green / Teal

        station_nodes.append({
            "station_id": st.id,
            "name": st.name,
            "location_name": st.location_name,
            "state": st.state,
            "latitude": st.latitude,
            "longitude": st.longitude,
            "status": status,
            "color": color,
            "recent_detections": obs_count,
            "high_risk_detections": high_risk_count,
            "active_crop": st.active_crop,
            "hardware": st.edge_hardware
        })

    # Recent geocoded observations for map plotting (all active records up to 500)
    recent_geo_obs = db.query(InsectObservation).order_by(
        InsectObservation.timestamp.desc()
    ).limit(500).all()

    geo_points = [
        {
            "id": o.id,
            "species": o.species,
            "category": o.category,
            "confidence": o.confidence,
            "latitude": o.latitude,
            "longitude": o.longitude,
            "location_name": o.location_name,
            "state": o.state,
            "camera_id": o.camera_id,
            "station_id": o.camera_id,
            "risk_level": o.risk_level,
            "verification_status": o.verification_status,
            "timestamp": o.timestamp.isoformat(),
            "viewpoint": o.viewpoint,
            "image_url": o.image_url,
            "image_path": o.image_url
        }
        for o in recent_geo_obs
    ]

    return {
        "stations": station_nodes,
        "recent_observations": geo_points,
        "disclaimer": "Spatial clustering indicates regional surveillance priority and does not constitute field-verified infestation."
    }

import json
import os
from backend.ml.spatial_clusterer import spatial_clusterer
from backend.config import settings

EXPERIMENTS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "research_experiments.json")

@router.get("/spatial-clusters")
def get_spatial_clusters(
    eps_km: float = settings.DBSCAN_EPS_KM,
    min_samples: int = settings.DBSCAN_MIN_SAMPLES,
    verified_only: bool = False,
    db: Session = Depends(get_db)
):
    """Computes density clusters via Haversine DBSCAN algorithm, distinguishing AI vs Verified layers"""
    query = db.query(InsectObservation)
    if verified_only:
        query = query.filter(InsectObservation.verification_status == "FIELD_VERIFIED")
    
    obs_list = query.all()
    obs_dicts = [
        {
            "id": o.id,
            "species": o.species,
            "latitude": o.latitude,
            "longitude": o.longitude,
            "verification_status": o.verification_status,
            "state": o.state,
            "category": o.category
        }
        for o in obs_list
    ]

    clusters = spatial_clusterer.cluster_observations(obs_dicts, eps_km=eps_km, min_samples=min_samples)
    return {
        "parameters": {
            "eps_km": eps_km,
            "min_samples": min_samples,
            "verified_only": verified_only
        },
        "total_observations_analyzed": len(obs_dicts),
        "cluster_count": len(clusters),
        "clusters": clusters
    }

@router.get("/research-multiview")
def get_research_multiview_benchmarks():
    """
    Loads research benchmark data from data/research_experiments.json.
    Differentiates simulated prototype benchmarks from live database analytics.
    """
    if os.path.exists(EXPERIMENTS_PATH):
        try:
            with open(EXPERIMENTS_PATH, "r") as f:
                data = json.load(f)
                return data
        except Exception:
            pass

    return {
        "evaluation_label": "Prototype / simulated evaluation data",
        "benchmark_dataset": "Indian Agro-Entomology Multi-View Camera Testbed (12,400 annotated frames)",
        "models_evaluated": [
            {"model": "YOLOv8n + EfficientNet-B0 (Edge Baseline)", "single_view_mAP": 74.2, "multi_view_fusion_mAP": 85.6, "latency_ms": 48.2},
            {"model": "YOLOv8s + EfficientNet-B3 (Standard)", "single_view_mAP": 78.5, "multi_view_fusion_mAP": 89.4, "latency_ms": 68.5},
            {"model": "YOLOv11n + MobileNetV4 (Optimized)", "single_view_mAP": 80.1, "multi_view_fusion_mAP": 91.2, "latency_ms": 36.4},
            {"model": "Multi-Camera 3D Feature Fusion Network (Proposed)", "single_view_mAP": 81.4, "multi_view_fusion_mAP": 93.8, "latency_ms": 44.1}
        ],
        "viewpoint_performance": [
            {"viewpoint": "Top (Dorsal)", "accuracy": 94.6, "precision": 93.8, "recall": 95.2, "f1": 94.5, "mAP50": 95.8, "notes": "Clear wing venation and abdominal pattern visibility"},
            {"viewpoint": "Diagonal (45°)", "accuracy": 92.1, "precision": 91.4, "recall": 92.8, "f1": 92.1, "mAP50": 93.4, "notes": "Balanced profile showing lateral body and dorsal wings"},
            {"viewpoint": "Left Lateral", "accuracy": 88.4, "precision": 87.2, "recall": 89.0, "f1": 88.1, "mAP50": 89.6, "notes": "Leg morphology and thoracic profile visible"},
            {"viewpoint": "Right Lateral", "accuracy": 88.1, "precision": 86.9, "recall": 88.7, "f1": 87.8, "mAP50": 89.2, "notes": "Comparable to left lateral"},
            {"viewpoint": "Front (Cephalic)", "accuracy": 82.5, "precision": 81.0, "recall": 83.2, "f1": 82.1, "mAP50": 84.1, "notes": "Antennae and compound eyes prominent, but abdomen obscured"},
            {"viewpoint": "Rear (Caudal)", "accuracy": 80.2, "precision": 79.1, "recall": 81.0, "f1": 80.0, "mAP50": 81.5, "notes": "Stinger / ovipositor profile; limited thoracic markers"},
            {"viewpoint": "Bottom (Ventral)", "accuracy": 76.8, "precision": 75.4, "recall": 77.2, "f1": 76.3, "mAP50": 78.0, "notes": "Frequently shadowed; sternal plates difficult under ambient sunlight"},
            {"viewpoint": "Unknown / Obscured", "accuracy": 71.3, "precision": 69.8, "recall": 72.1, "f1": 70.9, "mAP50": 73.2, "notes": "Partial occlusion by plant leaves or motion blur"}
        ],
        "single_vs_multiview_gain": {
            "single_view_avg_f1": 84.6,
            "multiview_fused_f1": 93.8,
            "absolute_f1_gain": 9.2,
            "explanation": "Multi-view feature aggregation eliminates blind spots where solitary lateral or ventral views lack species-defining taxonomic keys."
        },
        "confusion_matrix": {
            "classes": ["Apis cerana", "Vespa velutina", "Tuta absoluta", "Spodoptera frugiperda", "Unknown / OOD"],
            "matrix": [
                [92, 2, 0, 1, 5],
                [3, 89, 0, 2, 6],
                [0, 0, 91, 4, 5],
                [1, 1, 3, 90, 5],
                [4, 3, 4, 5, 84]
            ]
        },
        "ood_rejection_curve": [
            {"threshold": 0.40, "unknown_detection_rate": 2.1, "false_rejection_rate": 0.5, "f1_known": 82.1},
            {"threshold": 0.50, "unknown_detection_rate": 4.8, "false_rejection_rate": 1.2, "f1_known": 85.6},
            {"threshold": 0.60, "unknown_detection_rate": 8.5, "false_rejection_rate": 2.8, "f1_known": 89.2},
            {"threshold": 0.65, "unknown_detection_rate": 11.4, "false_rejection_rate": 3.9, "f1_known": 91.8},
            {"threshold": 0.70, "unknown_detection_rate": 15.2, "false_rejection_rate": 6.1, "f1_known": 92.4},
            {"threshold": 0.80, "unknown_detection_rate": 24.8, "false_rejection_rate": 12.5, "f1_known": 88.7}
        ],
        "scientific_disclaimer": "All performance metrics shown are simulated evaluation benchmarks for the final-year research prototype. Real field deployment performance will depend on camera focal length, optical illumination, and site-specific entomological calibration."
    }
