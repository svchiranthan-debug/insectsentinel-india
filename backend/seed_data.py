"""
Seed Data Generator for InsectSentinel India
Populates realistic demo dataset covering species profiles, field stations,
historical observations over 30 days, pre-configured alerts, and human verification logs.
"""

from datetime import datetime, timedelta
import random
from sqlalchemy.orm import Session
from backend.database import SessionLocal, engine, Base
from backend.models import InsectObservation, MonitoringStation, SpeciesInfo, EarlyWarningAlert, VerificationLog
from backend.ml.classifier import SPECIES_TAXONOMY, VIEWPOINTS
from backend.ml.risk_engine import risk_engine

STATIONS_DATA = [
    {
        "id": "BLR-001",
        "name": "Bengaluru Peri-Urban Horticultural Field",
        "location_name": "GKVK Agricultural University Campus, Bengaluru",
        "state": "Karnataka",
        "latitude": 13.0768,
        "longitude": 77.5753,
        "connection_status": "ONLINE",
        "camera_status": "ACTIVE",
        "edge_hardware": "Raspberry Pi 5 (8GB) + Hailo-8 AI Accelerator",
        "inference_framework": "YOLOv8n-pose + ByteTrack (Edge ONNX)",
        "edge_fps": 16.2,
        "latency_ms": 61.8,
        "battery_pct": 94,
        "solar_charging": True,
        "network_type": "4G LTE (Airtel IoT)",
        "signal_dbm": -68,
        "active_crop": "Tomato, Chili & Brinjal Experimental Plots"
    },
    {
        "id": "KOL-002",
        "name": "Kolar Commercial Solanaceous Farm",
        "location_name": "Srinivaspur Vegetable Belt, Kolar",
        "state": "Karnataka",
        "latitude": 13.1362,
        "longitude": 78.1291,
        "connection_status": "ONLINE",
        "camera_status": "ACTIVE",
        "edge_hardware": "Raspberry Pi 5 (4GB) + Coral USB TPU",
        "inference_framework": "YOLOv8n + EfficientNet-B0",
        "edge_fps": 14.0,
        "latency_ms": 71.4,
        "battery_pct": 87,
        "solar_charging": True,
        "network_type": "4G LTE (Jio IoT)",
        "signal_dbm": -74,
        "active_crop": "Open-Field Hybrid Tomatoes & Capsicum"
    },
    {
        "id": "MYS-003",
        "name": "Mysuru Research Farm & Apiary Unit",
        "location_name": "Naganahalli Agricultural Research Station, Mysuru",
        "state": "Karnataka",
        "latitude": 12.3789,
        "longitude": 76.6542,
        "connection_status": "ONLINE",
        "camera_status": "ACTIVE",
        "edge_hardware": "Nvidia Jetson Orin Nano (8GB)",
        "inference_framework": "YOLOv11s + ByteTrack (TensorRT FP16)",
        "edge_fps": 28.5,
        "latency_ms": 34.9,
        "battery_pct": 98,
        "solar_charging": True,
        "network_type": "High-Gain Wi-Fi / Starlink Testbed",
        "signal_dbm": -55,
        "active_crop": "Apiculture Research Apiary & Sunflower"
    },
    {
        "id": "PNA-004",
        "name": "Pune Semi-Arid Sugarcane & Maize Belt",
        "location_name": "Baramati Agricultural Trust Demonstration Farm, Pune",
        "state": "Maharashtra",
        "latitude": 18.1519,
        "longitude": 74.5768,
        "connection_status": "ONLINE",
        "camera_status": "ACTIVE",
        "edge_hardware": "Raspberry Pi 4 Model B (4GB)",
        "inference_framework": "MobileNetV3-SSD + DeepSORT (OpenVINO)",
        "edge_fps": 9.8,
        "latency_ms": 102.3,
        "battery_pct": 79,
        "solar_charging": True,
        "network_type": "4G LTE (Vi Business)",
        "signal_dbm": -81,
        "active_crop": "Sweet Corn & Sugarcane Perimeter"
    },
    {
        "id": "HYD-005",
        "name": "Hyderabad Horticulture & Seed Production Hub",
        "location_name": "ICRISAT Agro-Ecological Testbed, Patancheru",
        "state": "Telangana",
        "latitude": 17.5111,
        "longitude": 78.2750,
        "connection_status": "DEGRADED",
        "camera_status": "ACTIVE",
        "edge_hardware": "Raspberry Pi 5 + Hailo-8 AI Accelerator",
        "inference_framework": "YOLOv8n-pose + ByteTrack (Edge ONNX)",
        "edge_fps": 15.1,
        "latency_ms": 65.7,
        "battery_pct": 62,
        "solar_charging": False,
        "network_type": "LoRaWAN + 2G Fallback",
        "signal_dbm": -92,
        "active_crop": "Legumes & Sorghum Breeding Plots"
    },
    {
        "id": "COI-006",
        "name": "Coimbatore Agro-Forestry & Biodiversity Station",
        "location_name": "TNAU Orchard & Forest Campus, Coimbatore",
        "state": "Tamil Nadu",
        "latitude": 11.0125,
        "longitude": 76.9356,
        "connection_status": "ONLINE",
        "camera_status": "ACTIVE",
        "edge_hardware": "Raspberry Pi 5 (8GB) + Hailo-8 AI Accelerator",
        "inference_framework": "YOLOv8n + EfficientNet-B2",
        "edge_fps": 15.8,
        "latency_ms": 63.4,
        "battery_pct": 91,
        "solar_charging": True,
        "network_type": "4G LTE (Airtel IoT)",
        "signal_dbm": -69,
        "active_crop": "Fruit Orchards & Pollinator Corridor"
    }
]

SPECIES_METADATA = [
    {
        "scientific_name": "Apis cerana",
        "common_name": "Indian Honey Bee / Asiatic Honey Bee",
        "category": "Beneficial",
        "family": "Apidae",
        "genus": "Apis",
        "ecological_role": "Primary indigenous pollinator for agricultural crops in South Asia. Docile, co-evolved with native flora.",
        "crop_hosts": "Mustard, sunflower, coffee, cardamom, pulses, fruit orchards",
        "seasonality": "Active year-round; peak foraging during flowering (Feb-Apr, Sep-Nov)",
        "native_status": "Native Indomalayan",
        "risk_weight": 0.10,
        "recommended_action": "Beneficial pollinator. Maintain hive health and avoid broad-spectrum pesticide spray during foraging hours."
    },
    {
        "scientific_name": "Apis dorsata",
        "common_name": "Giant Honey Bee / Rock Bee",
        "category": "Beneficial",
        "family": "Apidae",
        "genus": "Apis",
        "ecological_role": "Key wild pollinator for forest canopies, tall trees, and agro-forestry landscapes. High honey producer.",
        "crop_hosts": "Wild forest trees, cotton, mango, citrus",
        "seasonality": "Migratory seasonal movements tracking monsoon flowering belts",
        "native_status": "Native South Asia",
        "risk_weight": 0.12,
        "recommended_action": "Beneficial wild pollinator. Maintain habitat corridors; avoid disturbing cliff/canopy colonies."
    },
    {
        "scientific_name": "Apis florea",
        "common_name": "Little Honey Bee / Dwarf Honey Bee",
        "category": "Beneficial",
        "family": "Apidae",
        "genus": "Apis",
        "ecological_role": "Pollinator of low shrubs, medicinal plants, and small open flowers in arid and semi-arid agro-ecosystems.",
        "crop_hosts": "Medicinal shrubs, coriander, cumin, alfalfa, guava",
        "seasonality": "Warm tropical periods; vulnerable to severe cold",
        "native_status": "Native Indomalayan",
        "risk_weight": 0.10,
        "recommended_action": "Beneficial pollinator. Encourage flowering border hedgerows."
    },
    {
        "scientific_name": "Apis mellifera",
        "common_name": "Western / European Honey Bee",
        "category": "Beneficial",
        "family": "Apidae",
        "genus": "Apis",
        "ecological_role": "Widely cultivated commercial apiculture pollinator with high honey yields.",
        "crop_hosts": "Apples, mustard, sunflower, clover, cucurbits",
        "seasonality": "Active spring through autumn",
        "native_status": "Introduced for commercial apiculture",
        "risk_weight": 0.10,
        "recommended_action": "Commercial beneficial pollinator. Monitor hive entrance for hornet predation."
    },
    {
        "scientific_name": "Tetragonula spp.",
        "common_name": "Indian Stingless Bee / Dammer Bee",
        "category": "Beneficial",
        "family": "Apidae",
        "genus": "Tetragonula",
        "ecological_role": "Specialist buzz-pollinator for greenhouse crops and greenhouse solanaceous species. Produces high-value medicinal pot-honey.",
        "crop_hosts": "Greenhouse tomato, strawberry, brinjal, mango",
        "seasonality": "Active throughout tropical months",
        "native_status": "Native Indomalayan",
        "risk_weight": 0.08,
        "recommended_action": "Beneficial pollinator. Highly sensitive to chemical insecticides; ideal for polyhouse biocontrol integration."
    },
    {
        "scientific_name": "Vespa velutina",
        "common_name": "Asian Hornet / Yellow-Legged Hornet",
        "category": "Predatory",
        "family": "Vespidae",
        "genus": "Vespa",
        "ecological_role": "Aggressive predator of honey bees. Can hover in front of hives picking off returning foragers, decimating colonies.",
        "crop_hosts": "Predates at apiaries, fruit orchards, vineyard clusters",
        "seasonality": "Late summer through autumn peak predator pressure",
        "native_status": "Native East/South Asia with invasive spread risk",
        "risk_weight": 0.78,
        "recommended_action": "Install hive entrance muzzle traps and hornet bait traps around apiary perimeters. Inspect for aerial nests."
    },
    {
        "scientific_name": "Vespa tropica",
        "common_name": "Greater Banded Hornet",
        "category": "Predatory",
        "family": "Vespidae",
        "genus": "Vespa",
        "ecological_role": "Large predatory social wasp that raids nests of other paper wasps and honey bee colonies.",
        "crop_hosts": "Woodland borders, mango orchards, apiary perimeters",
        "seasonality": "Monsoon and post-monsoon activity",
        "native_status": "Native Indomalayan",
        "risk_weight": 0.72,
        "recommended_action": "Monitor apiary flight paths. Deploy protective mesh around sensitive commercial colonies."
    },
    {
        "scientific_name": "Tuta absoluta",
        "common_name": "Tomato Leafminer / South American Pinworm",
        "category": "Invasive / Agricultural Pest",
        "family": "Gelechiidae",
        "genus": "Tuta",
        "ecological_role": "Devastating invasive micro-lepidopteran pest capable of causing up to 100% crop loss in open and protected tomato crops.",
        "crop_hosts": "Tomato, potato, brinjal, sweet pepper, wild solanaceae",
        "seasonality": "Continuous breeding in warm regions; 10-12 generations per year",
        "native_status": "Invasive (originated South America, invaded India ~2014)",
        "risk_weight": 0.92,
        "recommended_action": "Requires field verification. Deploy pheromone delta traps, release Trichogramma parasitoids, and apply selective neem bio-pesticides."
    },
    {
        "scientific_name": "Spodoptera frugiperda",
        "common_name": "Fall Armyworm (FAW)",
        "category": "Invasive / Agricultural Pest",
        "family": "Noctuidae",
        "genus": "Spodoptera",
        "ecological_role": "Polyphagous invasive moth whose larvae feed deep inside whorls of maize, sorghum, and sugarcane causing severe foliar and whorl damage.",
        "crop_hosts": "Maize, sweet corn, sorghum, sugarcane, millet",
        "seasonality": "Peak activity during Kharif and post-monsoon vegetative growth",
        "native_status": "Invasive (originated Americas, detected in India in 2018)",
        "risk_weight": 0.95,
        "recommended_action": "KVK field scouting of maize whorls. Apply Metarhizium rileyi or Bacillus thuringiensis if threshold exceeds 10% damaged plants."
    },
    {
        "scientific_name": "Schistocerca gregaria",
        "common_name": "Desert Locust",
        "category": "Migratory",
        "family": "Acrididae",
        "genus": "Schistocerca",
        "ecological_role": "Periodic migratory swarming pest capable of flying over 150 km per day and consuming vegetation equal to its body weight daily.",
        "crop_hosts": "All green crops, cereal grains, pastures, fodder",
        "seasonality": "Monsoon breeding in Rajasthan/Gujarat border corridors",
        "native_status": "Migratory trans-boundary pest",
        "risk_weight": 0.98,
        "recommended_action": "High surveillance priority. Immediate notification to Locust Warning Organisation (LWO) and State Agricultural Directorates."
    },
    {
        "scientific_name": "Unknown / Other Insect",
        "common_name": "Unidentified / Non-Target Insect",
        "category": "Unknown / Other Insect",
        "family": "Unclassified",
        "genus": "Incertae",
        "ecological_role": "Non-target arthropods, out-of-distribution species, or low-confidence captures rejected by the AI threshold.",
        "crop_hosts": "General agro-ecosystem biodiversity",
        "seasonality": "All seasons",
        "native_status": "Various",
        "risk_weight": 0.25,
        "recommended_action": "Flagged for human taxonomist review if recurrent in high numbers."
    }
]

ALERTS_SEED = [
    {
        "id": "ALT-2026-001",
        "species": "Tuta absoluta",
        "location_name": "Srinivaspur Vegetable Belt, Kolar",
        "state": "Karnataka",
        "station_id": "KOL-002",
        "risk_score": 78.4,
        "risk_level": "CRITICAL",
        "activity_level": "SURGING",
        "seven_day_change_pct": 68.5,
        "baseline_status": "Above Historical Baseline (+2.8σ)",
        "trigger_reason": "Sustained upward trend in micro-moth detections over 7 consecutive days in hybrid tomato plots.",
        "recommended_action": "Field verification recommended by local KVK officer. Inspect undersides of apical leaves for translucent serpentine leaf mines.",
        "verification_status": "PENDING FIELD VERIFICATION",
        "created_at": datetime.utcnow() - timedelta(hours=6)
    },
    {
        "id": "ALT-2026-002",
        "species": "Spodoptera frugiperda",
        "location_name": "Baramati Agricultural Trust Demonstration Farm, Pune",
        "state": "Maharashtra",
        "station_id": "PNA-004",
        "risk_score": 67.2,
        "risk_level": "HIGH",
        "activity_level": "ELEVATED",
        "seven_day_change_pct": 42.0,
        "baseline_status": "Elevated Activity (+1.9σ)",
        "trigger_reason": "Frequent nocturnal flight detections near sweet corn canopy; 14 unique tracklets recorded in 48 hours.",
        "recommended_action": "Scout central whorls for early pinhole feeding and sawdust-like frass. Notify regional KVK entomology squad.",
        "verification_status": "PENDING FIELD VERIFICATION",
        "created_at": datetime.utcnow() - timedelta(hours=18)
    },
    {
        "id": "ALT-2026-003",
        "species": "Vespa velutina",
        "location_name": "Naganahalli Agricultural Research Station, Mysuru",
        "state": "Karnataka",
        "station_id": "MYS-003",
        "risk_score": 62.0,
        "risk_level": "HIGH",
        "activity_level": "ELEVATED",
        "seven_day_change_pct": 33.3,
        "baseline_status": "Elevated Predator Activity (+1.7σ)",
        "trigger_reason": "Multiple predatory hornet hover-events detected within 2 meters of Apis cerana hive entrance cameras.",
        "recommended_action": "Deploy apiary entrance traps and check nearby tall tree canopies for active hornet nests.",
        "verification_status": "FIELD_VERIFIED",
        "created_at": datetime.utcnow() - timedelta(days=2)
    },
    {
        "id": "ALT-2026-004",
        "species": "Apis cerana",
        "location_name": "GKVK Agricultural University Campus, Bengaluru",
        "state": "Karnataka",
        "station_id": "BLR-001",
        "risk_score": 18.5,
        "risk_level": "LOW",
        "activity_level": "NORMAL",
        "seven_day_change_pct": 12.0,
        "baseline_status": "Normal Seasonal Baseline",
        "trigger_reason": "Healthy pollinator foraging activity observed across horticultural testbeds.",
        "recommended_action": "Routine surveillance. Maintain pesticide-free flowering zones.",
        "verification_status": "FIELD_VERIFIED",
        "created_at": datetime.utcnow() - timedelta(days=4)
    }
]

def init_db_and_seed(db: Session = None):
    """Creates tables and populates database with initial seed data if empty"""
    Base.metadata.create_all(bind=engine)
    
    close_db = False
    if db is None:
        db = SessionLocal()
        close_db = True

    try:
        # Check if already seeded
        if db.query(MonitoringStation).count() > 0:
            return

        # 1. Seed Stations
        station_objects = {}
        for s_data in STATIONS_DATA:
            st = MonitoringStation(
                id=s_data["id"],
                name=s_data["name"],
                location_name=s_data["location_name"],
                state=s_data["state"],
                latitude=s_data["latitude"],
                longitude=s_data["longitude"],
                connection_status=s_data["connection_status"],
                camera_status=s_data["camera_status"],
                edge_hardware=s_data["edge_hardware"],
                inference_framework=s_data["inference_framework"],
                edge_fps=s_data["edge_fps"],
                latency_ms=s_data["latency_ms"],
                battery_pct=s_data["battery_pct"],
                solar_charging=s_data["solar_charging"],
                network_type=s_data["network_type"],
                signal_dbm=s_data["signal_dbm"],
                last_heartbeat=datetime.utcnow() - timedelta(minutes=random.randint(1, 15)),
                active_crop=s_data["active_crop"]
            )
            db.add(st)
            station_objects[st.id] = st
        db.commit()

        # 2. Seed Species
        species_objects = {}
        for sp_data in SPECIES_METADATA:
            sp = SpeciesInfo(**sp_data)
            db.add(sp)
            species_objects[sp.scientific_name] = sp
        db.commit()

        # 3. Seed Alerts
        for a_data in ALERTS_SEED:
            alt = EarlyWarningAlert(**a_data)
            db.add(alt)
        db.commit()

        # 4. Seed Historical Observations (180 realistic observations spanning 30 days)
        now = datetime.utcnow()
        lightings = ["Natural Daylight", "Morning Twilight", "Overcast", "Harsh Afternoon Sun", "Evening Dusk"]
        backgrounds = ["Foliage", "Leaf Under-surface", "Soil", "Hive Entrance", "Stem Whorl", "Yellow Sticky Trap"]

        created_obs = []
        # Bias species by station to create realistic ecological patterns:
        station_species_bias = {
            "BLR-001": ["Apis cerana", "Apis florea", "Tetragonula spp.", "Tuta absoluta", "Unknown / Other Insect"],
            "KOL-002": ["Tuta absoluta", "Tuta absoluta", "Tuta absoluta", "Apis florea", "Unknown / Other Insect"],
            "MYS-003": ["Apis cerana", "Apis dorsata", "Apis mellifera", "Vespa velutina", "Vespa tropica"],
            "PNA-004": ["Spodoptera frugiperda", "Spodoptera frugiperda", "Apis dorsata", "Unknown / Other Insect"],
            "HYD-005": ["Apis florea", "Spodoptera frugiperda", "Tetragonula spp.", "Unknown / Other Insect"],
            "COI-006": ["Apis cerana", "Tetragonula spp.", "Apis dorsata", "Vespa tropica", "Unknown / Other Insect"]
        }

        for i in range(210):
            # Pick a station
            st_id = random.choice(list(station_objects.keys()))
            st_info = STATIONS_DATA[[s["id"] for s in STATIONS_DATA].index(st_id)]
            
            # Days ago (spread over 30 days, slightly denser in recent 7 days to show trend)
            if random.random() < 0.45:
                days_ago = random.uniform(0.1, 7.0)
            else:
                days_ago = random.uniform(7.0, 30.0)
            obs_time = now - timedelta(days=days_ago)

            # Species
            sp_candidates = station_species_bias.get(st_id, list(SPECIES_TAXONOMY.keys()))
            sp_name = random.choice(sp_candidates)
            taxa = SPECIES_TAXONOMY[sp_name]

            # Viewpoint and confidence
            vp = random.choice(VIEWPOINTS)
            base_acc = taxa.get("base_accuracy", 0.90)
            conf = min(0.99, max(0.48, base_acc + random.uniform(-0.12, 0.06)))

            # Coordinate with small localized jitter around station
            lat = round(st_info["latitude"] + random.uniform(-0.008, 0.008), 5)
            lon = round(st_info["longitude"] + random.uniform(-0.008, 0.008), 5)

            # Verification status distribution
            if days_ago < 3.0:
                v_status = random.choices(["AI_DETECTED", "PENDING_REVIEW", "FIELD_VERIFIED"], weights=[0.55, 0.30, 0.15])[0]
            else:
                v_status = random.choices(["FIELD_VERIFIED", "FALSE_ALERT", "AI_DETECTED"], weights=[0.60, 0.15, 0.25])[0]

            # Risk level
            if taxa["category"] == "Beneficial":
                r_level = "LOW"
                act_score = round(random.uniform(10.0, 25.0), 1)
            elif taxa["category"] == "Predatory":
                r_level = "HIGH" if random.random() < 0.6 else "MODERATE"
                act_score = round(random.uniform(45.0, 68.0), 1)
            elif "Pest" in taxa["category"] or "Migratory" in taxa["category"]:
                r_level = "CRITICAL" if days_ago < 5.0 and sp_name == "Tuta absoluta" else random.choice(["MODERATE", "HIGH"])
                act_score = round(random.uniform(55.0, 88.0), 1)
            else:
                r_level = "LOW"
                act_score = round(random.uniform(15.0, 35.0), 1)

            obs = InsectObservation(
                species=sp_name,
                genus=taxa["genus"],
                family=taxa["family"],
                category=taxa["category"],
                confidence=round(conf, 3),
                timestamp=obs_time,
                latitude=lat,
                longitude=lon,
                location_name=st_info["location_name"],
                state=st_info["state"],
                viewpoint=vp,
                lighting=random.choice(lightings),
                background=random.choice(backgrounds),
                camera_id=st_id,
                image_url=f"/api/demo/evidence-image?species={sp_name.replace(' ', '+')}&vp={vp}",
                bbox_x=round(random.uniform(0.18, 0.38), 3),
                bbox_y=round(random.uniform(0.15, 0.35), 3),
                bbox_w=round(random.uniform(0.35, 0.52), 3),
                bbox_h=round(random.uniform(0.35, 0.50), 3),
                track_id=1000 + i,
                detection_status="Demo AI inference",
                verification_status=v_status,
                activity_score=act_score,
                risk_level=r_level,
                notes=f"Detected by {st_id} Edge Engine ({vp} aspect). Light: {random.choice(lightings)}."
            )
            db.add(obs)
            created_obs.append(obs)
        
        db.commit()

        # 5. Add some human verification logs for verified records
        verified_samples = db.query(InsectObservation).filter(
            InsectObservation.verification_status.in_(["FIELD_VERIFIED", "FALSE_ALERT"])
        ).limit(35).all()

        for sample in verified_samples:
            if sample.verification_status == "FIELD_VERIFIED":
                notes = f"Confirmed {sample.species} physical specimen on sticky trap / host leaf."
            else:
                notes = "Field inspection found harmless non-target fly. Re-calibrating OOD threshold."
            
            vlog = VerificationLog(
                observation_id=sample.id,
                verifier_role="Researcher / KVK Officer",
                verifier_name=random.choice([
                    "Dr. R. Sharma (Entomology Specialist)",
                    "Dr. K. Vennila (Senior Research Fellow)",
                    "M. Patil (District Agriculture Officer, KVK)"
                ]),
                decision=sample.verification_status,
                notes=notes,
                verified_at=sample.timestamp + timedelta(hours=random.randint(2, 24))
            )
            db.add(vlog)
        db.commit()

    finally:
        if close_db:
            db.close()

if __name__ == "__main__":
    init_db_and_seed()
    print("Database initialization and seed complete!")
