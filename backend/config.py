import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "INSECTSENTINEL INDIA"
    PROJECT_SUBTITLE: str = "AI-Based Multi-Species Insect Surveillance & Early-Warning Platform"
    API_V1_STR: str = "/api"
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./insectsentinel.db")
    
    # ML Engine Configuration
    # MODEL_BACKEND can be 'mock' or 'yolo'
    MODEL_BACKEND: str = os.getenv("MODEL_BACKEND", "yolo")
    YOLO_WEIGHTS_PATH: str = os.getenv("YOLO_WEIGHTS_PATH", "backend/models/yolov8n_insects.pt")
    OOD_CONFIDENCE_THRESHOLD: float = float(os.getenv("OOD_CONFIDENCE_THRESHOLD", "0.60"))
    
    # Spatial Clustering Configuration (DBSCAN Parameters)
    DBSCAN_EPS_KM: float = float(os.getenv("DBSCAN_EPS_KM", "45.0"))
    DBSCAN_MIN_SAMPLES: int = int(os.getenv("DBSCAN_MIN_SAMPLES", "3"))

    # Risk calculation weights (Formula: w1*Species + w2*Activity + w3*Freq + w4*Trend + w5*Spatial)
    WEIGHT_SPECIES: float = 0.25
    WEIGHT_ACTIVITY: float = 0.25
    WEIGHT_FREQUENCY: float = 0.20
    WEIGHT_TREND: float = 0.20
    WEIGHT_SPATIAL: float = 0.10
    
    # Anomaly and Alert thresholds
    ELEVATED_ACTIVITY_THRESHOLD: float = 40.0
    HOTSPOT_RISK_THRESHOLD: float = 65.0
    SPIKE_DELTA_PERCENT_THRESHOLD: float = 35.0

    class Config:
        case_sensitive = True

settings = Settings()
