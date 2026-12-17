from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import func, desc
from datetime import datetime
from typing import Dict, Any, List
from backend.database import get_db
from backend.models import InsectObservation, VerificationLog
from backend.schemas import VerificationCreate, VerificationResponse

router = APIRouter(prefix="/verification", tags=["Human Verification"])

@router.post("", response_model=VerificationResponse)
def submit_verification(payload: VerificationCreate, db: Session = Depends(get_db)):
    obs = db.query(InsectObservation).filter(InsectObservation.id == payload.observation_id).first()
    if not obs:
        raise HTTPException(status_code=404, detail="Observation not found")

    valid_decisions = ["FIELD_VERIFIED", "FALSE_ALERT", "PENDING_REVIEW", "UNCERTAIN"]
    if payload.decision not in valid_decisions:
        raise HTTPException(status_code=400, detail=f"Invalid decision '{payload.decision}'. Must be one of {valid_decisions}.")

    # Update observation status
    obs.verification_status = payload.decision
    if payload.notes:
        obs.notes = f"{obs.notes or ''} [Human Review: {payload.notes}]"

    log = VerificationLog(
        observation_id=payload.observation_id,
        verifier_role=payload.verifier_role,
        verifier_name=payload.verifier_name,
        decision=payload.decision,
        notes=payload.notes,
        verified_at=datetime.utcnow()
    )
    db.add(log)
    db.commit()
    db.refresh(log)
    return log

@router.get("/logs", response_model=List[VerificationResponse])
def list_verification_logs(limit: int = 50, db: Session = Depends(get_db)):
    return db.query(VerificationLog).order_by(desc(VerificationLog.verified_at)).limit(limit).all()

@router.get("/stats")
def get_verification_statistics(db: Session = Depends(get_db)):
    total_obs = db.query(InsectObservation).count()
    ai_only = db.query(InsectObservation).filter(InsectObservation.verification_status == "AI_DETECTED").count()
    pending = db.query(InsectObservation).filter(InsectObservation.verification_status == "PENDING_REVIEW").count()
    verified = db.query(InsectObservation).filter(InsectObservation.verification_status == "FIELD_VERIFIED").count()
    false_alert = db.query(InsectObservation).filter(InsectObservation.verification_status == "FALSE_ALERT").count()

    total_reviewed = verified + false_alert
    verification_rate = round((verified / max(1, total_reviewed)) * 100.0, 1) if total_reviewed > 0 else 0.0
    false_rate = round((false_alert / max(1, total_reviewed)) * 100.0, 1) if total_reviewed > 0 else 0.0

    return {
        "total_observations": total_obs,
        "ai_detected_unreviewed": ai_only,
        "pending_review": pending,
        "field_verified": verified,
        "false_alert": false_alert,
        "total_reviewed": total_reviewed,
        "verification_accuracy_rate_pct": verification_rate,
        "false_alert_rate_pct": false_rate,
        "feedback_loop_status": "Active (Human-in-the-loop validation updates OOD & calibration weights)"
    }
