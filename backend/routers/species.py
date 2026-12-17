from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import func
from datetime import datetime, timedelta
from typing import List
from backend.database import get_db
from backend.models import SpeciesInfo, InsectObservation
from backend.schemas import SpeciesInfoResponse

router = APIRouter(prefix="/species", tags=["Species Intelligence"])

@router.get("", response_model=List[SpeciesInfoResponse])
def list_species(db: Session = Depends(get_db)):
    species_list = db.query(SpeciesInfo).all()
    seven_days_ago = datetime.utcnow() - timedelta(days=7)
    fourteen_days_ago = datetime.utcnow() - timedelta(days=14)

    results = []
    for sp in species_list:
        total_count = db.query(InsectObservation).filter(InsectObservation.species == sp.scientific_name).count()
        recent_count = db.query(InsectObservation).filter(
            InsectObservation.species == sp.scientific_name,
            InsectObservation.timestamp >= seven_days_ago
        ).count()
        prior_count = db.query(InsectObservation).filter(
            InsectObservation.species == sp.scientific_name,
            InsectObservation.timestamp >= fourteen_days_ago,
            InsectObservation.timestamp < seven_days_ago
        ).count()

        if prior_count > 0:
            change_pct = round(((recent_count - prior_count) / prior_count) * 100.0, 1)
        else:
            change_pct = 100.0 if recent_count > 0 else 0.0

        if change_pct > 30.0:
            act_level = "SURGING"
        elif change_pct > 15.0:
            act_level = "ELEVATED"
        else:
            act_level = "NORMAL"

        risk_score = round(min(100.0, (sp.risk_weight * 50.0) + (recent_count * 2.5)), 1)

        sp_dict = {
            "id": sp.id,
            "scientific_name": sp.scientific_name,
            "common_name": sp.common_name,
            "category": sp.category,
            "family": sp.family,
            "genus": sp.genus,
            "ecological_role": sp.ecological_role,
            "crop_hosts": sp.crop_hosts,
            "seasonality": sp.seasonality,
            "native_status": sp.native_status,
            "risk_weight": sp.risk_weight,
            "recommended_action": sp.recommended_action,
            "total_detections": total_count,
            "current_activity_level": act_level,
            "seven_day_change_pct": change_pct,
            "risk_score": risk_score
        }
        results.append(sp_dict)

    return results

@router.get("/{scientific_name}")
def get_species_detail(scientific_name: str, db: Session = Depends(get_db)):
    sp = db.query(SpeciesInfo).filter(SpeciesInfo.scientific_name == scientific_name).first()
    if not sp:
        raise HTTPException(status_code=404, detail="Species profile not found")

    # Time series of detections for this species across the last 30 days
    thirty_days_ago = datetime.utcnow() - timedelta(days=30)
    obs = db.query(InsectObservation).filter(
        InsectObservation.species == scientific_name,
        InsectObservation.timestamp >= thirty_days_ago
    ).all()

    daily_counts = {}
    for i in range(30):
        d_str = (thirty_days_ago + timedelta(days=i+1)).strftime("%Y-%m-%d")
        daily_counts[d_str] = 0

    for o in obs:
        d_str = o.timestamp.strftime("%Y-%m-%d")
        if d_str in daily_counts:
            daily_counts[d_str] += 1

    time_series = [{"date": k, "detections": v} for k, v in sorted(daily_counts.items())]

    # Viewpoint accuracy breakdown for this species
    viewpoint_counts = db.query(
        InsectObservation.viewpoint,
        func.count(InsectObservation.id),
        func.avg(InsectObservation.confidence)
    ).filter(InsectObservation.species == scientific_name).group_by(InsectObservation.viewpoint).all()

    vp_data = [
        {"viewpoint": r[0], "count": r[1], "avg_confidence": round(r[2] or 0.0, 3)}
        for r in viewpoint_counts
    ]

    return {
        "species": sp,
        "total_detections": len(obs),
        "time_series_30d": time_series,
        "viewpoint_breakdown": vp_data
    }
