from datetime import datetime
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

# --- Observation Schemas ---
class ObservationBase(BaseModel):
    species: str
    genus: Optional[str] = None
    family: Optional[str] = None
    category: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    latitude: float
    longitude: float
    location_name: str
    state: str
    viewpoint: str = "Unknown"
    lighting: str = "Natural Daylight"
    background: str = "Foliage"
    camera_id: str
    image_url: Optional[str] = None
    bbox_x: float = 0.25
    bbox_y: float = 0.25
    bbox_w: float = 0.50
    bbox_h: float = 0.50
    track_id: Optional[int] = None
    detection_status: str = "Demo AI inference"
    verification_status: str = "AI_DETECTED"
    activity_score: float = 0.0
    risk_level: str = "LOW"
    notes: Optional[str] = None

class ObservationCreate(ObservationBase):
    timestamp: Optional[datetime] = None

class ObservationResponse(ObservationBase):
    id: int
    timestamp: datetime

    class Config:
        from_attributes = True

# --- Monitoring Station Schemas ---
class StationBase(BaseModel):
    id: str
    name: str
    location_name: str
    state: str
    latitude: float
    longitude: float
    connection_status: str = "ONLINE"
    camera_status: str = "ACTIVE"
    edge_hardware: str = "Raspberry Pi 5 + Hailo-8 AI Hat"
    inference_framework: str = "YOLOv8n + ByteTrack (Edge ONNX)"
    edge_fps: float = 14.5
    latency_ms: float = 68.2
    battery_pct: int = 90
    solar_charging: bool = True
    network_type: str = "4G LTE"
    signal_dbm: int = -75
    active_crop: str = "Mixed Crops"

class StationResponse(StationBase):
    last_heartbeat: datetime
    today_detections: Optional[int] = 0
    latest_species: Optional[str] = None
    elevated_species: Optional[str] = None

    class Config:
        from_attributes = True

# --- Species Schemas ---
class SpeciesInfoBase(BaseModel):
    scientific_name: str
    common_name: str
    category: str
    family: str
    genus: str
    ecological_role: str
    crop_hosts: Optional[str] = None
    seasonality: Optional[str] = None
    native_status: str = "Native"
    risk_weight: float = 0.2
    recommended_action: Optional[str] = None

class SpeciesInfoResponse(SpeciesInfoBase):
    id: int
    total_detections: Optional[int] = 0
    current_activity_level: Optional[str] = "NORMAL"
    seven_day_change_pct: Optional[float] = 0.0
    risk_score: Optional[float] = 20.0

    class Config:
        from_attributes = True

# --- Early Warning Alert Schemas ---
class AlertBase(BaseModel):
    id: str
    species: str
    location_name: str
    state: str
    station_id: Optional[str] = None
    risk_score: float
    risk_level: str
    activity_level: str
    seven_day_change_pct: float
    baseline_status: str
    trigger_reason: str
    recommended_action: str
    verification_status: str = "PENDING FIELD VERIFICATION"

class AlertResponse(AlertBase):
    created_at: datetime
    resolved_at: Optional[datetime] = None

    class Config:
        from_attributes = True

class AlertVerificationUpdate(BaseModel):
    verification_status: str  # e.g., FIELD_VERIFIED, FALSE_ALERT, PENDING_REVIEW
    decision_notes: Optional[str] = None
    verifier_name: Optional[str] = "Entomologist Reviewer"

# --- Verification Log Schemas ---
class VerificationCreate(BaseModel):
    observation_id: int
    decision: str  # FIELD_VERIFIED, FALSE_ALERT, PENDING_REVIEW
    verifier_role: str = "Researcher / KVK Officer"
    verifier_name: str = "Dr. R. Sharma (Senior Entomologist)"
    notes: Optional[str] = None

class VerificationResponse(BaseModel):
    id: int
    observation_id: int
    verifier_role: str
    verifier_name: str
    decision: str
    notes: Optional[str]
    verified_at: datetime

    class Config:
        from_attributes = True

# --- Dashboard & Analytics Schemas ---
class DashboardKPISummary(BaseModel):
    total_observations: int
    active_monitoring_stations: int
    high_risk_alerts: int
    potential_hotspots: int
    verified_detections: int
    verification_rate_pct: float
    false_alert_rate_pct: float
    last_updated: datetime

class RiskBreakdown(BaseModel):
    species_risk: float
    activity_component: float
    frequency_component: float
    trend_component: float
    spatial_concentration: float
    total_risk_score: float
    risk_level: str
    scientific_explanation: str
    disclaimer: str

class SimulationSpikeRequest(BaseModel):
    species: str = "Tuta absoluta"
    station_id: str = "BLR-001"
    daily_increment: int = 5
    days: int = 5

class SimulationDetectionRequest(BaseModel):
    species: Optional[str] = None
    station_id: Optional[str] = None
    viewpoint: Optional[str] = None
