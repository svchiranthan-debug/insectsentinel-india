import io
import csv
from datetime import datetime
from typing import Optional, List
from fastapi import APIRouter, Depends, HTTPException, Query, Response
from sqlalchemy.orm import Session
from sqlalchemy import desc
from backend.database import get_db
from backend.models import InsectObservation, MonitoringStation, VerificationLog
from backend.schemas import ObservationResponse, ObservationCreate

router = APIRouter(prefix="/observations", tags=["Observations"])

@router.get("", response_model=List[ObservationResponse])
def list_observations(
    species: Optional[str] = None,
    category: Optional[str] = None,
    state: Optional[str] = None,
    camera_id: Optional[str] = None,
    viewpoint: Optional[str] = None,
    verification_status: Optional[str] = None,
    risk_level: Optional[str] = None,
    min_confidence: Optional[float] = Query(None, ge=0.0, le=1.0),
    limit: int = Query(250, le=1000),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db)
):
    query = db.query(InsectObservation)

    if species:
        query = query.filter(InsectObservation.species.ilike(f"%{species}%"))
    if category:
        query = query.filter(InsectObservation.category == category)
    if state:
        query = query.filter(InsectObservation.state == state)
    if camera_id:
        query = query.filter(InsectObservation.camera_id == camera_id)
    if viewpoint:
        query = query.filter(InsectObservation.viewpoint == viewpoint)
    if verification_status:
        query = query.filter(InsectObservation.verification_status == verification_status)
    if risk_level:
        query = query.filter(InsectObservation.risk_level == risk_level)
    if min_confidence is not None:
        query = query.filter(InsectObservation.confidence >= min_confidence)

    return query.order_by(desc(InsectObservation.timestamp)).offset(offset).limit(limit).all()

@router.get("/export/csv")
def export_observations_csv(db: Session = Depends(get_db)):
    obs_list = db.query(InsectObservation).order_by(desc(InsectObservation.timestamp)).limit(500).all()
    
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "ID", "Timestamp (UTC)", "Species", "Genus", "Family", "Category", 
        "Confidence", "Latitude", "Longitude", "Location Name", "State", 
        "Camera ID", "Viewpoint", "Lighting", "Background", "Verification Status", 
        "Activity Score", "Risk Level"
    ])

    for o in obs_list:
        writer.writerow([
            o.id, o.timestamp.isoformat(), o.species, o.genus, o.family, o.category,
            o.confidence, o.latitude, o.longitude, o.location_name, o.state,
            o.camera_id, o.viewpoint, o.lighting, o.background, o.verification_status,
            o.activity_score, o.risk_level
        ])

    csv_data = output.getvalue()
    return Response(
        content=csv_data,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=insectsentinel_observations_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.csv"}
    )

@router.get("/{obs_id}")
def get_observation_detail(obs_id: int, db: Session = Depends(get_db)):
    obs = db.query(InsectObservation).filter(InsectObservation.id == obs_id).first()
    if not obs:
        raise HTTPException(status_code=404, detail="Observation record not found")

    logs = db.query(VerificationLog).filter(VerificationLog.observation_id == obs_id).all()
    station = db.query(MonitoringStation).filter(MonitoringStation.id == obs.camera_id).first()

    return {
        "observation": obs,
        "station": station,
        "verification_history": logs
    }

@router.post("", response_model=ObservationResponse)
def ingest_edge_observation(payload: ObservationCreate, db: Session = Depends(get_db)):
    # Validate station existence for foreign key integrity
    station = db.query(MonitoringStation).filter(MonitoringStation.id == payload.camera_id).first()
    if not station:
        raise HTTPException(status_code=400, detail=f"Invalid camera_id '{payload.camera_id}'. Station does not exist.")

    valid_statuses = ["AI_DETECTED", "PENDING_REVIEW", "FIELD_VERIFIED", "FALSE_ALERT", "UNCERTAIN"]
    if payload.verification_status not in valid_statuses:
        raise HTTPException(status_code=400, detail=f"Invalid verification_status '{payload.verification_status}'. Must be one of {valid_statuses}.")

    obs_time = payload.timestamp or datetime.utcnow()
    new_obs = InsectObservation(
        species=payload.species,
        genus=payload.genus,
        family=payload.family,
        category=payload.category,
        confidence=payload.confidence,
        timestamp=obs_time,
        latitude=payload.latitude,
        longitude=payload.longitude,
        location_name=payload.location_name,
        state=payload.state,
        viewpoint=payload.viewpoint,
        lighting=payload.lighting,
        background=payload.background,
        camera_id=payload.camera_id,
        image_url=payload.image_url or f"/api/demo/evidence-image?species={payload.species.replace(' ', '+')}&vp={payload.viewpoint}",
        bbox_x=payload.bbox_x,
        bbox_y=payload.bbox_y,
        bbox_w=payload.bbox_w,
        bbox_h=payload.bbox_h,
        track_id=payload.track_id,
        detection_status="Edge AI Ingested Event",
        verification_status=payload.verification_status,
        activity_score=payload.activity_score,
        risk_level=payload.risk_level,
        notes=payload.notes
    )
    db.add(new_obs)
    db.commit()
    db.refresh(new_obs)
    return new_obs
