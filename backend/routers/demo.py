import random
from datetime import datetime, timedelta
from fastapi import APIRouter, Depends, Response
from sqlalchemy.orm import Session
from sqlalchemy import desc
from backend.database import get_db, Base, engine
from backend.models import InsectObservation, MonitoringStation, EarlyWarningAlert
from backend.schemas import SimulationDetectionRequest, SimulationSpikeRequest
from backend.ml.detector import default_detector
from backend.ml.classifier import default_classifier, SPECIES_TAXONOMY, VIEWPOINTS
from backend.ml.tracker import default_tracker
from backend.ml.risk_engine import risk_engine
from backend.seed_data import init_db_and_seed

router = APIRouter(prefix="/demo", tags=["Demo Simulation Cockpit"])

@router.post("/simulate-detection")
def simulate_new_detection(payload: SimulationDetectionRequest = None, db: Session = Depends(get_db)):
    """
    Executes complete end-to-end pipeline:
    Camera Frame -> Object Detection -> Crop -> Species Classifier (with OOD rejection)
    -> ByteTrack -> Location Geocoding -> Activity Aggregation -> Risk Engine -> Early Warning Check
    """
    stations = db.query(MonitoringStation).all()
    if not stations:
        return {"error": "No stations available"}

    # 1. Pick or use provided station
    if payload and payload.station_id:
        station = db.query(MonitoringStation).filter(MonitoringStation.id == payload.station_id).first()
        if not station:
            station = random.choice(stations)
    else:
        station = random.choice(stations)

    # 2. Run mock detector
    detections = default_detector.detect()
    det = detections[0]

    # 3. Run tracker
    tracked = default_tracker.update([det])
    track_item = tracked[0]

    # 4. Run classifier
    forced_sp = payload.species if payload and payload.species else None
    vp = payload.viewpoint if payload and payload.viewpoint else random.choice(VIEWPOINTS)
    classification = default_classifier.classify(viewpoint=vp, forced_species=forced_sp)

    species_name = classification["species"]
    taxa = SPECIES_TAXONOMY.get(species_name, SPECIES_TAXONOMY["Unknown / Other Insect"])

    # 5. Temporal & Frequency context
    now = datetime.utcnow()
    recent_7d = now - timedelta(days=7)
    recent_count = db.query(InsectObservation).filter(
        InsectObservation.species == species_name,
        InsectObservation.timestamp >= recent_7d
    ).count() + 1

    prior_14d = now - timedelta(days=14)
    prior_count = db.query(InsectObservation).filter(
        InsectObservation.species == species_name,
        InsectObservation.timestamp >= prior_14d,
        InsectObservation.timestamp < recent_7d
    ).count()

    if prior_count > 0:
        pct_change = round(((recent_count - prior_count) / prior_count) * 100.0, 1)
    else:
        pct_change = 45.0 if recent_count > 3 else 10.0

    # 6. Evaluate Risk with explainable RiskEngine
    risk_eval = risk_engine.calculate_risk(
        species_risk_weight=taxa["risk_weight"],
        current_activity_count=recent_count,
        daily_frequency=round(recent_count / 7.0, 2),
        trend_change_pct=pct_change,
        spatial_cluster_size=min(12, recent_count)
    )

    # Coordinates with slight realistic jitter
    lat = round(station.latitude + random.uniform(-0.005, 0.005), 5)
    lon = round(station.longitude + random.uniform(-0.005, 0.005), 5)

    # 7. Create Observation record
    obs = InsectObservation(
        species=species_name,
        genus=classification["genus"],
        family=classification["family"],
        category=classification["category"],
        confidence=classification["confidence"],
        timestamp=now,
        latitude=lat,
        longitude=lon,
        location_name=station.location_name,
        state=station.state,
        viewpoint=classification["viewpoint"],
        lighting=random.choice(["Natural Daylight", "Morning Twilight", "Overcast", "Evening Dusk"]),
        background=random.choice(["Foliage", "Leaf Under-surface", "Soil", "Trap Card"]),
        camera_id=station.id,
        image_url=f"/api/demo/evidence-image?species={species_name.replace(' ', '+')}&vp={classification['viewpoint']}",
        bbox_x=det["bbox"][0],
        bbox_y=det["bbox"][1],
        bbox_w=det["bbox"][2],
        bbox_h=det["bbox"][3],
        track_id=track_item.get("track_id", 1001),
        detection_status="Demo AI inference",
        verification_status="AI_DETECTED",
        activity_score=risk_eval["score"],
        risk_level=risk_eval["level"],
        notes=f"Processed by {station.id} Edge Engine ({classification['viewpoint']} viewpoint). {classification['notes']}"
    )
    db.add(obs)

    # 8. Potentially trigger Early Warning Alert if risk is HIGH or CRITICAL
    alert_created = None
    if risk_eval["level"] in ["HIGH", "CRITICAL"] and taxa["category"] != "Beneficial":
        alert_id = f"ALT-{now.strftime('%Y%m%d')}-{random.randint(100, 999)}"
        new_alert = EarlyWarningAlert(
            id=alert_id,
            species=species_name,
            location_name=station.location_name,
            state=station.state,
            station_id=station.id,
            risk_score=risk_eval["score"],
            risk_level=risk_eval["level"],
            activity_level="SURGING" if pct_change > 50 else "ELEVATED",
            seven_day_change_pct=pct_change,
            baseline_status=f"Surging Baseline (+{risk_eval['score']/20:.1f}σ)",
            trigger_reason=f"Real-time pipeline detected {species_name} with risk score {risk_eval['score']}. Trend surge +{pct_change}%.",
            recommended_action=risk_eval["recommended_action"],
            verification_status="PENDING FIELD VERIFICATION",
            created_at=now
        )
        db.add(new_alert)
        alert_created = {
            "alert_id": alert_id,
            "risk_score": risk_eval["score"],
            "risk_level": risk_eval["level"],
            "recommended_action": risk_eval["recommended_action"]
        }

    db.commit()
    db.refresh(obs)

    return {
        "message": "Demo observation generated through full pipeline",
        "observation": {
            "id": obs.id,
            "species": obs.species,
            "category": obs.category,
            "confidence": obs.confidence,
            "viewpoint": obs.viewpoint,
            "station": station.name,
            "camera_id": obs.camera_id,
            "timestamp": obs.timestamp.isoformat(),
            "bbox": [obs.bbox_x, obs.bbox_y, obs.bbox_w, obs.bbox_h],
            "track_id": obs.track_id,
            "activity_score": obs.activity_score,
            "risk_level": obs.risk_level
        },
        "risk_breakdown": risk_eval,
        "early_warning_alert_triggered": alert_created
    }

@router.post("/simulate-spike")
def simulate_activity_spike(payload: SimulationSpikeRequest = None, db: Session = Depends(get_db)):
    """
    Simulates a multi-day activity spike for a pest species (e.g. Tuta absoluta).
    Demonstrates the early warning engine detecting an anomalous upward surge.
    """
    target_species = payload.species if payload and payload.species else "Tuta absoluta"
    target_station_id = payload.station_id if payload and payload.station_id else "BLR-001"
    
    station = db.query(MonitoringStation).filter(MonitoringStation.id == target_station_id).first()
    if not station:
        station = db.query(MonitoringStation).first()

    taxa = SPECIES_TAXONOMY.get(target_species, SPECIES_TAXONOMY["Tuta absoluta"])
    now = datetime.utcnow()

    # Create an escalating sequence of detections over the last 5 days
    # Day 5: 3, Day 4: 6, Day 3: 11, Day 2: 18, Today: 26
    counts_pattern = [4, 7, 12, 19, 28]
    created_count = 0

    for day_idx, count in enumerate(counts_pattern):
        days_ago = 4 - day_idx
        for j in range(count):
            obs_time = now - timedelta(days=days_ago, hours=random.randint(1, 20), minutes=random.randint(0, 59))
            vp = random.choice(VIEWPOINTS)
            det = default_detector.detect()[0]
            
            obs = InsectObservation(
                species=target_species,
                genus=taxa["genus"],
                family=taxa["family"],
                category=taxa["category"],
                confidence=round(random.uniform(0.85, 0.96), 3),
                timestamp=obs_time,
                latitude=round(station.latitude + random.uniform(-0.006, 0.006), 5),
                longitude=round(station.longitude + random.uniform(-0.006, 0.006), 5),
                location_name=station.location_name,
                state=station.state,
                viewpoint=vp,
                lighting="Natural Daylight",
                background="Leaf Under-surface",
                camera_id=station.id,
                image_url=f"/api/demo/evidence-image?species={target_species.replace(' ', '+')}&vp={vp}",
                bbox_x=det["bbox"][0],
                bbox_y=det["bbox"][1],
                bbox_w=det["bbox"][2],
                bbox_h=det["bbox"][3],
                track_id=2000 + created_count,
                detection_status="Demo AI inference",
                verification_status="AI_DETECTED",
                activity_score=round(random.uniform(75.0, 92.0), 1),
                risk_level="CRITICAL",
                notes=f"Spike event injection: observation #{j+1} on day -{days_ago}."
            )
            db.add(obs)
            created_count += 1

    # Create the high-priority early warning alert
    alert_id = f"ALT-SPIKE-{now.strftime('%m%d%H%M')}"
    new_alert = EarlyWarningAlert(
        id=alert_id,
        species=target_species,
        location_name=station.location_name,
        state=station.state,
        station_id=station.id,
        risk_score=88.5,
        risk_level="CRITICAL",
        activity_level="SURGING",
        seven_day_change_pct=148.0,
        baseline_status="Severe Anomaly (+3.6σ Above Baseline)",
        trigger_reason=f"Spike engine triggered: 5-day exponential surge in {target_species} detections at {station.name}. Moving average leaped from 4.0 to 17.6 obs/day (+148%).",
        recommended_action="HIGH PRIORITY: Deploy KVK entomology scouting team immediately. Inspect solanaceous foliage and set up mass pheromone delta trapping.",
        verification_status="PENDING FIELD VERIFICATION",
        created_at=now
    )
    db.add(new_alert)
    db.commit()

    return {
        "status": "success",
        "message": f"Simulated activity spike successfully injected for {target_species} at {station.name}!",
        "new_observations_created": created_count,
        "escalation_pattern": [
            {"day": "Day -4", "count": 4},
            {"day": "Day -3", "count": 7},
            {"day": "Day -2", "count": 12},
            {"day": "Day -1", "count": 19},
            {"day": "Today", "count": 28}
        ],
        "alert_triggered": {
            "id": alert_id,
            "risk_score": 88.5,
            "risk_level": "CRITICAL",
            "seven_day_change_pct": "+148%",
            "recommended_action": new_alert.recommended_action
        }
    }

@router.post("/reset")
def reset_demo_database(db: Session = Depends(get_db)):
    """Resets database and reseeds pristine demo data"""
    Base.metadata.drop_all(bind=engine)
    init_db_and_seed(db)
    return {"status": "success", "message": "InsectSentinel database reset and freshly seeded with demo records."}

@router.get("/evidence-image")
def get_dynamic_evidence_image(species: str = "Tuta absoluta", vp: str = "Top"):
    """
    Generates an institutional vector SVG insect detection evidence card.
    Displays bounding box, scientific name, viewpoint, confidence badge, and timestamp.
    Ensures 100% reliable offline evidence rendering without external CDN failures!
    """
    # Color coding based on species category
    if "Apis" in species or "Tetragonula" in species:
        badge_bg = "#0d9488"  # Teal (Beneficial)
        badge_text = "BENEFICIAL POLLINATOR"
        insect_color = "#f59e0b"
        accent_icon = "🐝"
    elif "Vespa" in species:
        badge_bg = "#ea580c"  # Orange (Predatory)
        badge_text = "PREDATORY HORNET"
        insect_color = "#b45309"
        accent_icon = "⚠️"
    elif "Tuta" in species or "Spodoptera" in species:
        badge_bg = "#dc2626"  # Red (Invasive Pest)
        badge_text = "INVASIVE AGRICULTURAL PEST"
        insect_color = "#7f1d1d"
        accent_icon = "🚨"
    elif "Schistocerca" in species:
        badge_bg = "#991b1b"  # Dark Red (Migratory)
        badge_text = "MIGRATORY SWARM PEST"
        insect_color = "#854d0e"
        accent_icon = "🌾"
    else:
        badge_bg = "#64748b"  # Slate (Unknown)
        badge_text = "NON-TARGET / UNKNOWN"
        insect_color = "#475569"
        accent_icon = "❓"

    svg_content = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 400" width="100%" height="100%">
  <!-- Background: Simulated leaf foliage texture -->
  <rect width="600" height="400" fill="#1e293b"/>
  <defs>
    <radialGradient id="vignette" cx="50%" cy="50%" r="60%">
      <stop offset="0%" stop-color="#334155" stop-opacity="0.8"/>
      <stop offset="100%" stop-color="#0f172a" stop-opacity="1"/>
    </radialGradient>
    <pattern id="grid" width="30" height="30" patternUnits="userSpaceOnUse">
      <path d="M 30 0 L 0 0 0 30" fill="none" stroke="#475569" stroke-width="0.5" stroke-opacity="0.3"/>
    </pattern>
  </defs>
  <rect width="600" height="400" fill="url(#vignette)"/>
  <rect width="600" height="400" fill="url(#grid)"/>

  <!-- Optical Camera View Header -->
  <rect x="0" y="0" width="600" height="36" fill="#090d16" fill-opacity="0.85"/>
  <text x="16" y="23" fill="#94a3b8" font-family="monospace" font-size="12" font-weight="bold">INSECTSENTINEL EDGE CAM // OPTICAL SENSOR 01</text>
  <circle cx="570" cy="18" r="5" fill="#22c55e"/>
  <text x="520" y="23" fill="#22c55e" font-family="monospace" font-size="11">REC 1080P</text>

  <!-- Crosshair & Bounding Box -->
  <rect x="150" y="90" width="300" height="220" fill="none" stroke="#38bdf8" stroke-width="2" stroke-dasharray="6,4"/>
  
  <!-- BBox Corner Markers -->
  <path d="M 150 110 L 150 90 L 170 90" fill="none" stroke="#38bdf8" stroke-width="3"/>
  <path d="M 430 90 L 450 90 L 450 110" fill="none" stroke="#38bdf8" stroke-width="3"/>
  <path d="M 150 290 L 150 310 L 170 310" fill="none" stroke="#38bdf8" stroke-width="3"/>
  <path d="M 430 310 L 450 310 L 450 290" fill="none" stroke="#38bdf8" stroke-width="3"/>

  <!-- Simulated Insect Silhouette Graphic -->
  <g transform="translate(300, 200)">
    <!-- Wings -->
    <ellipse cx="-45" cy="-25" rx="40" ry="18" transform="rotate(-25)" fill="#94a3b8" fill-opacity="0.35" stroke="#cbd5e1" stroke-width="1.5"/>
    <ellipse cx="45" cy="-25" rx="40" ry="18" transform="rotate(25)" fill="#94a3b8" fill-opacity="0.35" stroke="#cbd5e1" stroke-width="1.5"/>
    <!-- Body Abdomen -->
    <ellipse cx="0" cy="20" rx="18" ry="38" fill="{insect_color}" stroke="#cbd5e1" stroke-width="1.5"/>
    <!-- Thorax -->
    <ellipse cx="0" cy="-16" rx="14" ry="14" fill="#334155" stroke="#cbd5e1" stroke-width="1.5"/>
    <!-- Head -->
    <circle cx="0" cy="-34" r="10" fill="#1e293b" stroke="#cbd5e1" stroke-width="1.5"/>
    <!-- Antennae -->
    <path d="M -4 -42 Q -15 -58 -28 -52" fill="none" stroke="#94a3b8" stroke-width="1.5"/>
    <path d="M 4 -42 Q 15 -58 28 -52" fill="none" stroke="#94a3b8" stroke-width="1.5"/>
    <!-- Viewpoint Marker -->
    <circle cx="0" cy="0" r="4" fill="#38bdf8"/>
  </g>

  <!-- Bounding Box HUD Label -->
  <rect x="150" y="66" width="220" height="24" fill="#0284c7" rx="3"/>
  <text x="158" y="82" fill="#ffffff" font-family="sans-serif" font-size="12" font-weight="bold">AI DETECT: {species[:18]} (94%)</text>

  <!-- Viewpoint & Telemetry HUD Overlay -->
  <rect x="16" y="340" width="568" height="48" fill="#090d16" fill-opacity="0.90" rx="6"/>
  <rect x="28" y="352" width="180" height="24" fill="{badge_bg}" rx="3"/>
  <text x="36" y="368" fill="#ffffff" font-family="sans-serif" font-size="10" font-weight="bold">{badge_text}</text>

  <text x="220" y="369" fill="#e2e8f0" font-family="sans-serif" font-size="13" font-weight="bold">{species}</text>
  <text x="440" y="368" fill="#38bdf8" font-family="monospace" font-size="11">VIEWPOINT: {vp.upper()}</text>
  <text x="16" y="328" fill="#94a3b8" font-family="monospace" font-size="10">DEMO AI INFERENCE // HAILO-8 NPU // YOLOv8n</text>
</svg>"""

    return Response(content=svg_content, media_type="image/svg+xml")
