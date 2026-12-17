from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from sqlalchemy import func
from datetime import datetime, timedelta
from typing import Dict, Any, List
from backend.database import get_db
from backend.models import InsectObservation, MonitoringStation, EarlyWarningAlert, VerificationLog
from backend.schemas import DashboardKPISummary

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])

@router.get("/stats", response_model=DashboardKPISummary)
def get_dashboard_kpis(db: Session = Depends(get_db)):
    total_obs = db.query(InsectObservation).count()
    active_stations = db.query(MonitoringStation).filter(MonitoringStation.connection_status.in_(["ONLINE", "DEGRADED"])).count()
    high_risk_alerts = db.query(EarlyWarningAlert).filter(EarlyWarningAlert.risk_level.in_(["HIGH", "CRITICAL"])).count()
    
    # Potential hotspots: stations or areas with elevated/critical risk observations in last 7 days
    seven_days_ago = datetime.utcnow() - timedelta(days=7)
    hotspots = db.query(InsectObservation.camera_id).filter(
        InsectObservation.timestamp >= seven_days_ago,
        InsectObservation.risk_level.in_(["HIGH", "CRITICAL"])
    ).distinct().count()

    verified_count = db.query(InsectObservation).filter(InsectObservation.verification_status == "FIELD_VERIFIED").count()
    false_count = db.query(InsectObservation).filter(InsectObservation.verification_status == "FALSE_ALERT").count()
    total_reviewed = verified_count + false_count

    verification_rate = round((verified_count / max(1, total_reviewed)) * 100.0, 1) if total_reviewed > 0 else 0.0
    false_alert_rate = round((false_count / max(1, total_reviewed)) * 100.0, 1) if total_reviewed > 0 else 0.0

    return {
        "total_observations": total_obs,
        "active_monitoring_stations": active_stations,
        "high_risk_alerts": high_risk_alerts,
        "potential_hotspots": max(1, hotspots),
        "verified_detections": verified_count,
        "verification_rate_pct": verification_rate,
        "false_alert_rate_pct": false_alert_rate,
        "last_updated": datetime.utcnow()
    }

@router.get("/species-distribution")
def get_species_distribution(db: Session = Depends(get_db)):
    # Group by category
    cat_counts = db.query(
        InsectObservation.category,
        func.count(InsectObservation.id)
    ).group_by(InsectObservation.category).all()

    # Top species
    species_counts = db.query(
        InsectObservation.species,
        InsectObservation.category,
        func.count(InsectObservation.id).label("count")
    ).group_by(InsectObservation.species, InsectObservation.category).order_by(func.count(InsectObservation.id).desc()).limit(8).all()

    return {
        "by_category": [{"category": c[0], "count": c[1]} for c in cat_counts],
        "top_species": [{"species": s[0], "category": s[1], "count": s[2]} for s in species_counts]
    }

@router.get("/recent-trends")
def get_recent_activity_trends(db: Session = Depends(get_db)):
    # Group observations by day for last 14 days
    fourteen_days_ago = datetime.utcnow() - timedelta(days=14)
    obs = db.query(InsectObservation).filter(InsectObservation.timestamp >= fourteen_days_ago).all()

    daily_data: Dict[str, Dict[str, int]] = {}
    for i in range(14):
        d_str = (fourteen_days_ago + timedelta(days=i+1)).strftime("%Y-%m-%d")
        daily_data[d_str] = {"date": d_str, "Beneficial": 0, "Pest": 0, "Predatory": 0, "Migratory": 0, "Unknown": 0, "total": 0}

    for o in obs:
        d_str = o.timestamp.strftime("%Y-%m-%d")
        if d_str in daily_data:
            cat = o.category
            if "Beneficial" in cat:
                daily_data[d_str]["Beneficial"] += 1
            elif "Pest" in cat:
                daily_data[d_str]["Pest"] += 1
            elif "Predatory" in cat:
                daily_data[d_str]["Predatory"] += 1
            elif "Migratory" in cat:
                daily_data[d_str]["Migratory"] += 1
            else:
                daily_data[d_str]["Unknown"] += 1
            daily_data[d_str]["total"] += 1

    return list(daily_data.values())
