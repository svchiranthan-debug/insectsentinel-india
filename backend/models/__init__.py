import datetime
from sqlalchemy import Column, Integer, String, Float, DateTime, Boolean, Text, ForeignKey
from sqlalchemy.orm import relationship
from backend.database import Base

class InsectObservation(Base):
    __tablename__ = "observations"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    species = Column(String(100), index=True, nullable=False)
    genus = Column(String(100), nullable=True)
    family = Column(String(100), nullable=True)
    category = Column(String(50), index=True, nullable=False)  # Beneficial, Predatory, Invasive / Agricultural Pest, Migratory, Unknown / Other Insect
    confidence = Column(Float, nullable=False)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow, index=True)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    location_name = Column(String(150), nullable=False)
    state = Column(String(50), index=True, nullable=False)
    viewpoint = Column(String(30), default="Unknown")  # Front, Rear, Left, Right, Top, Bottom, Diagonal, Unknown
    lighting = Column(String(50), default="Natural Daylight")  # Low light, Harsh sunlight, Overcast, Artificial LED
    background = Column(String(50), default="Foliage")  # Soil, Hive Entrance, Leaf surface, Trap card
    camera_id = Column(String(50), ForeignKey("stations.id"), index=True, nullable=False)
    image_url = Column(String(255), nullable=True)
    bbox_x = Column(Float, default=0.25)
    bbox_y = Column(Float, default=0.25)
    bbox_w = Column(Float, default=0.50)
    bbox_h = Column(Float, default=0.50)
    track_id = Column(Integer, nullable=True)
    detection_status = Column(String(50), default="Demo AI inference")
    verification_status = Column(String(50), default="AI_DETECTED", index=True)  # AI_DETECTED, PENDING_REVIEW, FIELD_VERIFIED, FALSE_ALERT
    activity_score = Column(Float, default=0.0)
    risk_level = Column(String(30), default="LOW")  # LOW, MODERATE, HIGH, CRITICAL
    notes = Column(Text, nullable=True)

    station = relationship("MonitoringStation", back_populates="observations")
    verification_logs = relationship("VerificationLog", back_populates="observation", cascade="all, delete-orphan")


class MonitoringStation(Base):
    __tablename__ = "stations"

    id = Column(String(50), primary_key=True, index=True)  # e.g., BLR-001
    name = Column(String(150), nullable=False)
    location_name = Column(String(150), nullable=False)
    state = Column(String(50), nullable=False)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    connection_status = Column(String(30), default="ONLINE")  # ONLINE, DEGRADED, OFFLINE
    camera_status = Column(String(30), default="ACTIVE")      # ACTIVE, CALIBRATING, LENS_OCCLUDED, STANDBY
    edge_hardware = Column(String(100), default="Raspberry Pi 5 + Hailo-8 AI Hat")
    inference_framework = Column(String(100), default="YOLOv8n + ByteTrack (Edge ONNX)")
    edge_fps = Column(Float, default=14.5)
    latency_ms = Column(Float, default=68.2)
    battery_pct = Column(Integer, default=92)
    solar_charging = Column(Boolean, default=True)
    network_type = Column(String(30), default="4G LTE")
    signal_dbm = Column(Integer, default=-72)
    last_heartbeat = Column(DateTime, default=datetime.datetime.utcnow)
    active_crop = Column(String(100), default="Mixed Vegetables & Tomato")

    observations = relationship("InsectObservation", back_populates="station")


class SpeciesInfo(Base):
    __tablename__ = "species_info"

    id = Column(Integer, primary_key=True, autoincrement=True)
    scientific_name = Column(String(100), unique=True, index=True, nullable=False)
    common_name = Column(String(100), nullable=False)
    category = Column(String(50), nullable=False)
    family = Column(String(100), nullable=False)
    genus = Column(String(100), nullable=False)
    ecological_role = Column(Text, nullable=False)
    crop_hosts = Column(String(255), nullable=True)
    seasonality = Column(String(150), nullable=True)
    native_status = Column(String(50), default="Native")
    risk_weight = Column(Float, default=0.2)  # 0.1 for beneficial, 0.95 for invasive pest
    recommended_action = Column(Text, nullable=True)


class EarlyWarningAlert(Base):
    __tablename__ = "alerts"

    id = Column(String(50), primary_key=True)  # e.g., ALT-2026-001
    species = Column(String(100), nullable=False)
    location_name = Column(String(150), nullable=False)
    state = Column(String(50), nullable=False)
    station_id = Column(String(50), nullable=True)
    risk_score = Column(Float, nullable=False)
    risk_level = Column(String(30), nullable=False)  # LOW, MODERATE, HIGH, CRITICAL
    activity_level = Column(String(30), nullable=False)  # NORMAL, ELEVATED, SURGING
    seven_day_change_pct = Column(Float, default=0.0)
    baseline_status = Column(String(100), default="Normal Activity")
    trigger_reason = Column(Text, nullable=False)
    recommended_action = Column(Text, nullable=False)
    verification_status = Column(String(50), default="PENDING FIELD VERIFICATION")
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    resolved_at = Column(DateTime, nullable=True)


class VerificationLog(Base):
    __tablename__ = "verification_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    observation_id = Column(Integer, ForeignKey("observations.id"), nullable=False)
    verifier_role = Column(String(50), default="Researcher / KVK Officer")
    verifier_name = Column(String(100), default="Dr. R. Sharma (Senior Entomologist)")
    decision = Column(String(50), nullable=False)  # FIELD_VERIFIED, FALSE_ALERT, PENDING_REVIEW
    notes = Column(Text, nullable=True)
    verified_at = Column(DateTime, default=datetime.datetime.utcnow)

    observation = relationship("InsectObservation", back_populates="verification_logs")
