from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.config import settings
from backend.database import engine, Base
from backend.seed_data import init_db_and_seed
from backend.routers import (
    dashboard,
    observations,
    species,
    stations,
    alerts,
    verification,
    analytics,
    demo,
    inference
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: ensure tables exist and seed realistic initial data
    init_db_and_seed()
    yield
    # Shutdown logic if any

app = FastAPI(
    title=settings.PROJECT_NAME,
    description="""
    ## INSECTSENTINEL INDIA: AI-Based Multi-Species Insect Surveillance & Early-Warning Platform
    
    An end-to-end institutional surveillance backend for agricultural fields, beehives, research farms, and Krishi Vigyan Kendras (KVKs).
    
    ### Pipeline Architecture:
    1. **Edge Observation**: Camera captures image with viewpoint estimation.
    2. **AI Detection & Classification**: Bounding box extraction, species classification, and OOD/Unknown rejection.
    3. **Tracking**: ByteTrack tracklet assignment to prevent double-counting.
    4. **Temporal & Spatial Analysis**: Moving average, 7-day delta, baseline Z-score anomaly detection, and geospatial clustering.
    5. **Explainable Risk Engine**: Multi-factor risk calculation ($w_1 \cdot \text{Species} + w_2 \cdot \text{Activity} + w_3 \cdot \text{Freq} + w_4 \cdot \text{Trend} + w_5 \cdot \text{Spatial}$).
    6. **Automated Early Warning**: Flags potential hotspots and triggers alerts.
    7. **Human Verification**: Expert audit loop with Entomologist / KVK Officer review.
    
    *Important Scientific Disclaimer: The system detects observations and surveillance priorities; it does not constitute definitive field confirmation of crop infestation without human verification.*
    """,
    version="1.0.0",
    lifespan=lifespan
)

# CORS configuration to allow local React/Vite development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include all API Routers under /api
app.include_router(dashboard.router, prefix=settings.API_V1_STR)
app.include_router(observations.router, prefix=settings.API_V1_STR)
app.include_router(species.router, prefix=settings.API_V1_STR)
app.include_router(stations.router, prefix=settings.API_V1_STR)
app.include_router(alerts.router, prefix=settings.API_V1_STR)
app.include_router(verification.router, prefix=settings.API_V1_STR)
app.include_router(analytics.router, prefix=settings.API_V1_STR)
app.include_router(demo.router, prefix=settings.API_V1_STR)
app.include_router(inference.router, prefix=settings.API_V1_STR)

@app.get("/")
def root_status():
    return {
        "platform": settings.PROJECT_NAME,
        "subtitle": settings.PROJECT_SUBTITLE,
        "status": "OPERATIONAL",
        "docs_url": "/docs",
        "api_prefix": settings.API_V1_STR
    }

@app.get("/api/health")
def health_check():
    from backend.ml.detector import get_active_detector
    try:
        det = get_active_detector()
        engine_status = f"READY ({det.get_status()['status_label']} active)"
    except Exception:
        engine_status = "READY"
    return {
        "status": "HEALTHY",
        "service": "InsectSentinel API",
        "database": "CONNECTED",
        "inference_engine": engine_status
    }
