from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import desc, func
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any
from backend.database import get_db
from backend.models import EarlyWarningAlert, InsectObservation
from backend.schemas import AlertResponse, AlertVerificationUpdate
from backend.ml.temporal_analyzer import temporal_analyzer

router = APIRouter(prefix="/alerts", tags=["Early Warning Alerts"])

@router.get("")
def list_alerts(
    risk_level: Optional[str] = None,
    species: Optional[str] = None,
    verification_status: Optional[str] = None,
    db: Session = Depends(get_db)
):
    query = db.query(EarlyWarningAlert)
    if risk_level:
        query = query.filter(EarlyWarningAlert.risk_level == risk_level)
    if species:
        query = query.filter(EarlyWarningAlert.species.ilike(f"%{species}%"))
    if verification_status:
        query = query.filter(EarlyWarningAlert.verification_status == verification_status)

    alerts = query.order_by(desc(EarlyWarningAlert.created_at)).all()
    
    # Calculate detailed explainability breakdown for each alert
    now = datetime.utcnow()
    seven_days_ago = now - timedelta(days=7)
    thirty_days_ago = now - timedelta(days=30)

    results = []
    for alt in alerts:
        # Observations for this species in last 7 and 30 days
        obs_7d = db.query(InsectObservation).filter(
            InsectObservation.species == alt.species,
            InsectObservation.timestamp >= seven_days_ago
        ).count()

        obs_30d = db.query(InsectObservation).filter(
            InsectObservation.species == alt.species,
            InsectObservation.timestamp >= thirty_days_ago
        ).count()

        daily_current = round(obs_7d / 7.0, 1)
        avg_7d = round(obs_7d / 7.0, 1)
        baseline_30d = round(obs_30d / 30.0, 1)

        # Spatial concentration
        spatial_count = db.query(InsectObservation).filter(
            InsectObservation.species == alt.species,
            InsectObservation.timestamp >= seven_days_ago,
            InsectObservation.state == alt.state
        ).count()

        # Z-score against 30-day baseline
        mean_base = max(0.5, baseline_30d)
        std_base = max(0.4, mean_base * 0.45)
        z_score = round((daily_current - mean_base) / std_base, 1)

        alt_dict = {
            "id": alt.id,
            "species": alt.species,
            "location_name": alt.location_name,
            "state": alt.state,
            "station_id": alt.station_id,
            "risk_score": alt.risk_score,
            "risk_level": alt.risk_level,
            "activity_level": alt.activity_level,
            "seven_day_change_pct": alt.seven_day_change_pct,
            "baseline_status": alt.baseline_status,
            "trigger_reason": alt.trigger_reason,
            "recommended_action": alt.recommended_action,
            "verification_status": alt.verification_status,
            "created_at": alt.created_at,
            "resolved_at": alt.resolved_at,
            "explainability": {
                "current_daily_detections": daily_current,
                "seven_day_average": avg_7d,
                "historical_baseline_daily": baseline_30d,
                "percentage_change": alt.seven_day_change_pct,
                "z_score": z_score,
                "spatial_concentration_count": spatial_count,
                "risk_score": alt.risk_score,
                "risk_tier": alt.risk_level,
                "scientific_reason": f"Sustained activity above baseline ({z_score:+.1f}σ). Concentration: {spatial_count} co-located observations.",
                "action_protocol": alt.recommended_action,
                "disclaimer": "Early warning indicates surveillance priority. Field scouting required before treatment."
            }
        }
        results.append(alt_dict)

    return results

@router.put("/{alert_id}/verify", response_model=AlertResponse)
def update_alert_verification(alert_id: str, payload: AlertVerificationUpdate, db: Session = Depends(get_db)):
    alert = db.query(EarlyWarningAlert).filter(EarlyWarningAlert.id == alert_id).first()
    if not alert:
        raise HTTPException(status_code=404, detail="Alert record not found")

    alert.verification_status = payload.verification_status
    if payload.verification_status in ["FIELD_VERIFIED", "FALSE_ALERT"]:
        alert.resolved_at = datetime.utcnow()
    
    if payload.decision_notes:
        alert.trigger_reason = f"{alert.trigger_reason} [Reviewer Note: {payload.decision_notes} - {payload.verifier_name}]"

    db.commit()
    db.refresh(alert)
    return alert
