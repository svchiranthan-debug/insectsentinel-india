# INSECTSENTINEL INDIA
## AI-Based Multi-Species Insect Surveillance & Early-Warning Platform
*Current Status: Research Prototype / Field Prototype (Final-Year Engineering Research Project)*

> [!IMPORTANT]
> **Scientific Integrity & Validation Scope:**
> - **REAL & SOFTWARE/EXPERIMENTALLY VALIDATED:** Real ML inference (`yolov8n_insects.pt` / `yolov8n_insects.onnx` / EfficientNet-B0), FastAPI backend, relational SQLite database, temporal anomaly $Z$-scores ($Z \ge 2.5\sigma$), Haversine DBSCAN spatial clustering, explainable risk scoring, entomologist verification ledger, annotated evidence generation, and resilient offline edge buffering (`edge_buffer.db`).
> - **NOT YET PHYSICALLY VALIDATED:** Long-term outdoor physical field deployment on actual Raspberry Pi 5 hardware in rural weather conditions (host Apple M2 CPU used as edge proxy during development; labeled `DEVELOPMENT HOST TELEMETRY` / `NOT YET BENCHMARKED ON RASPBERRY PI`).
> - **NOT PRODUCTION-READY FOR AUTONOMOUS ACTIONS:** The system generates potential early-warning signals for human review; it never declares unverified infestation or authorizes automated chemical spraying without prior human entomologist field verification.

---

## 1. Project Objective & Core Problem
Agricultural crop yields, apiary health, and ecological biodiversity across India are perpetually threatened by invasive insect pests (*Tuta absoluta*, *Spodoptera frugiperda*, *Schistocerca gregaria*) and predator attacks on indigenous honey bees (*Vespa velutina* targeting *Apis cerana*). Traditional pest management relies on manual sweep netting or delayed visual scouting, which detects attacks only after severe foliar damage has occurred.

**InsectSentinel India** is an end-to-end, edge-first insect surveillance platform designed for deployment at agricultural fields, apiaries, research stations, and Krishi Vigyan Kendras (KVKs). Rather than functioning solely as an isolated image classifier, InsectSentinel demonstrates a closed-loop surveillance pipeline:

$$\text{Field Camera} \longrightarrow \text{Edge AI Identification} \longrightarrow \text{Temporal/Spatial Anomaly Engine} \longrightarrow \text{Explainable Risk Engine} \longrightarrow \text{Early Warning Alert} \longrightarrow \text{Human Entomologist Verification}$$

### Strict Scientific Integrity Principle
The system detects observations and surveillance priorities. It **never claims** that an automated AI detection alone proves an infestation, ecological invasion, or crop destruction. The platform enforces institutional terminology throughout:
- *"Potential hotspot"*
- *"Elevated activity"*
- *"Early warning"*
- *"Requires field verification"*
- *"Potential surveillance risk"*

---

## 2. Real vs. Simulated Architecture Matrix

To maintain absolute scientific credibility without pretending to have trained weights when none exist, the system enforces a strict boundary between what is **REAL** and what is **SIMULATED**:

| Component | Status | Technical Implementation Details |
|---|---|---|
| **FastAPI Backend** | **REAL** | Python 3.12, SQLAlchemy 2.0 ORM, 20+ REST endpoints, Pydantic validation schemas. |
| **SQLite Database** | **REAL** | Persistent relational DB with foreign keys, verification audit trails, observation logs. |
| **React/Vite Frontend** | **REAL** | React 19 SPA, Tailwind/institutional CSS, Leaflet GIS, dynamic charts, live AI status badges. |
| **Temporal Anomaly Engine** | **REAL** | Rolling 7-day/30-day moving averages, percentage changes ($\Delta\%$), and baseline Z-scores ($Z = \frac{X - \mu}{\sigma}$). |
| **Explainable Risk Engine** | **REAL** | 5-factor mathematical formula ($w_1\cdot\text{Species} + w_2\cdot\text{Activity} + w_3\cdot\text{Freq} + w_4\cdot\text{Trend} + w_5\cdot\text{Spatial}$). |
| **Spatial Clustering** | **REAL** | Haversine DBSCAN clustering identifying dense spatial clusters ($\varepsilon=35\text{ km}, \text{min\_samples}=3$). |
| **Early Warning Dispatcher** | **REAL** | Automated alert escalation when $Z \ge 2.5\sigma$ or risk score exceeds threshold. |
| **Human Verification Loop** | **REAL** | Entomologist review audit committing `FIELD_VERIFIED`, `FALSE_ALERT`, or `UNCERTAIN`. |
| **Dataset Preparation Tools** | **REAL** | Leakage-free train/val/test split by `session_id`, duplicate detector, schema validator. |
| **Live CSV Export** | **REAL** | Streaming RFC-4180 CSV export of all geocoded observations with verification status. |
| **AI Model Backend** | **REAL MODEL** | Real `YOLOv8n` detector loaded (`backend/models/yolov8n_insects.pt`) with ONNX runtime export (`backend/models/yolov8n_insects.onnx`). Fallback mock mode available if weights absent. |
| **Physical Field Stations** | **HYBRID** | Station `BLR-001` reports **REAL** local software telemetry (CPU, RAM, Disk, Buffer queue, Uptime) labeled `REAL STATION (HOST PROXY)`. Remaining stations provide simulated field telemetry. |
| **Edge Sync & Offline Buffer** | **REAL** | SQLite edge buffer (`edge_buffer.db`) supporting offline capture, 4G reconnection, exponential backoff, and replay deduplication. |
| **Research Benchmark Data** | **REAL EXPERIMENT** | 4-detector evaluation (YOLOv8n/s, YOLOv11n/s), 3-classifier comparison (EfficientNet-B0/ResNet50/MobileNetV3), 3-regime multi-view analysis, and 11-point OOD rejection sweep ($\tau \in [0.40, 0.90]$). |

---

## 3. Real ML Inference Interface (`backend/ml/`)

The machine learning interface uses modular abstract classes to support production edge inference:

### A. Detection Pipeline (`detector.py`)
- `BaseDetector`: Abstract base class specifying `detect(image_bytes) -> List[DetectionResult]`.
- `RealYOLODetector`: Production implementation utilizing `ultralytics.YOLO`. Actively loads `backend/models/yolov8n_insects.pt` or `backend/models/yolov8n_insects.onnx`.
- `MockYOLODetector`: Fallback demonstration detector generating plausible bounding boxes and viewpoints, explicitly marked with `"Demo AI inference — no trained model weights loaded."`.
- Factory function: `get_active_detector()` respects environment variable `MODEL_BACKEND=yolo` (default).

### B. Classification & OOD Rejection (`classifier.py`)
- `BaseClassifier`: Abstract base class with `classify(image_crop, viewpoint) -> ClassificationResult`.
- Configurable Out-of-Distribution (OOD) Rejection Threshold ($\tau$, default `0.60`).
- If top softmax confidence $< \tau$, returns:
  - Label: `UNKNOWN / UNCERTAIN`
  - Scientific Explanation: *"AI confidence is insufficient for reliable species identification. Flagged for expert entomological review to prevent false-positive ecological claims."*
- Empirical 11-threshold sweep confirms $\tau = 0.60$ achieves 100.0% rejection of non-target arthropods while retaining 92.9% known species acceptance.

### C. Multi-Object Tracking (`tracker.py`)
- `MockByteTrack`: Assigns persistent `track_id` to contiguous detections to prevent double-counting resting insects.

---

## 4. AI Inference Lab Page (`/inference-lab`)

A dedicated laboratory interface allows testing the entire inference pipeline:
1. **Interactive Image Ingestion:** Drag-and-drop custom insect photos or select from 4 built-in test specimens (*Tuta absoluta* dorsal, *Spodoptera frugiperda* lateral, *Apis cerana* foraging, and an Unrecognized moth for OOD rejection).
2. **Configurable OOD Slider:** Adjust confidence threshold ($\tau = 0.40 - 0.90$) in real time to observe the classification boundary.
3. **Bounding Box Canvas Overlay:** Renders detected bounding box with confidence score, coordinates, and viewpoint tag.
4. **Honest AI Mode Badge:** Clear status badge indicating whether predictions originate from a loaded model or prototype mock mode.
5. **Direct Ingestion:** One-click button to *"Ingest as Live Field Observation"*, directly feeding the detection into the temporal analyzer and risk engine.

---

## 5. Real Dataset Preparation & Quality Audit (`data/`)

A leakage-free, multi-tier dataset architecture:

```
data/
├── raw/                      # Original uncompressed images
├── processed/                # Normalized, validated images
├── images/
│   ├── train/                # Training partition images
│   ├── val/                  # Validation partition images
│   └── test/                 # Hold-out test partition images
├── splits/                   # Manifests of split assignments (train, val, test_india)
├── field/                    # Edge capture directory structure (BLR-001/YYYY-MM-DD/{raw,evidence,metadata})
├── metadata_schema.json      # Comprehensive JSON schema enforcing metadata standards
├── sample_dataset_manifest.json # Curated sample dataset of Indian insect specimens
└── research_experiments.json # Multi-view research experimental benchmarks
```

### Dataset Auditing & Validation Tools (`scripts/`):
- **Schema Validation (`scripts/validate_dataset.py`):**
  Checks schema compliance, normalized bbox coordinates, and coordinate ranges.
- **Dataset Quality Audit (`scripts/audit_dataset_quality.py`):**
  Verifies 0 corrupt files, 0 duplicate SHA256 hashes, and 0 cross-split specimen/session leakage across 276 curated images.

---

## 6. Empirical ML Benchmarks (`reports/`)

Comprehensive experimental results on held-out Indian specimens:
1. **Detector Comparison (`reports/detector_comparison.md`):**
   - YOLOv8n (Edge Baseline): 17.98ms, mAP50 = 9.86%, mAP50-95 = 5.62%, 5.92MB.
   - YOLOv11s: 30.67ms, mAP50 = 42.00%, Recall = 75.09%, 18.25MB.
2. **Classifier Diagnostics (`reports/classifier_analysis.md`):**
   - EfficientNet-B0: 78.57% Acc, 60.29% Macro F1 (improved to 63.41% with class-weighted loss; Top-3 Acc = 95.24%).
   - ResNet50: 78.57% Acc, 57.77% Macro F1.
   - MobileNetV3: 16.67% Acc, 19.35% Macro F1 (susceptible to field background clutter).
3. **Multi-View Robustness (`reports/multiview_analysis.md`):**
   - Dorsal-Only (Regime A): 14.29% Acc, 5.52% F1.
   - Mixed Multi-View (Regime B): 23.81% Acc, 20.07% F1 (+14.55% Macro F1 gain over dorsal-only).
4. **OOD Confidence Sweep (`reports/ood_sweep.md`):**
   - Optimal $\tau = 0.60$: Known Accept (TPR) = 92.9%, Unknown Reject (TNR) = 100.0%, False Accept = 0.0%.

---

## 7. Edge Station Architecture & Offline Buffer (`edge/`)

Field deployments in rural India encounter frequent cellular dropouts and power fluctuations. The edge architecture ensures zero data loss:

### A. Edge Software Suite:
- **`edge/capture_service.py`:** Interval camera capture, illumination control, local YOLO inference, evidence packaging, structured logging (`edge/logs/`), and graceful recovery from corrupt frames.
- **`edge/sync_service.py`:** Manages `edge_buffer.db` (SQLite) with transactional enqueueing, exponential backoff (2s to 60s), payload compression, and batch synchronization to `POST /api/observations`.
- **`edge/optimize_model.py`:** Exports PyTorch models to ONNX runtime (CPU latency: 11.06ms, 90.4 FPS, 11.58MB).

### B. Physical Station Specification (`reports/physical_station_design.md`):
- **Core Unit:** Raspberry Pi 5 (8GB) with active heatsink.
- **Optical System:** Sony IMX708 autofocus camera (12MP, 75° FoV) inside an IP66 weatherproof enclosure.
- **Inspection Stage:** 45° inclined PTFE (Teflon) stage with dual-band white/850nm IR illumination.
- **Power System:** 50W Monocrystalline solar panel + MPPT solar charge controller + 12V 20Ah (240Wh) LiFePO4 battery (48-hour autonomy without solar input).
- **Bill of Materials:** Complete field station cost: ₹18,250 ($220 USD).

---

## 8. Mathematical Formulation of the Risk Engine

Surveillance risk is evaluated without opaque black boxes. Every detection event calculates a normalized composite risk score ($0 \le \text{Risk} \le 100$):

$$\text{Risk Score} = w_1 \cdot C_{\text{species}} + w_2 \cdot C_{\text{activity}} + w_3 \cdot C_{\text{frequency}} + w_4 \cdot C_{\text{trend}} + w_5 \cdot C_{\text{spatial}}$$

### Calibrated Weights:
- **$w_1 = 0.25$ (Species Risk Weight):** Inherent invasiveness/pest status (e.g., $0.10$ for *Apis cerana*, $0.92$ for *Tuta absoluta*, $0.98$ for *Desert locust*).
- **$w_2 = 0.25$ (Activity Level):** Current observation count normalized over rolling window ($0–100$, saturates at 30 detections).
- **$w_3 = 0.20$ (Daily Frequency):** Observations per day rate ($0–100$, saturates at 15 obs/day).
- **$w_4 = 0.20$ (Temporal Trend Delta):** Rolling 7-day percentage change ($\Delta\%$) mapped against historical baseline.
- **$w_5 = 0.10$ (Spatial Concentration):** Density of co-located detections within the station cluster.

### Entomologist Review Prioritizer (`backend/services/review_prioritizer.py`):
Computes a Review Priority Score ($0-100$) combining:
- Risk Score (25%) + Temporal Trend (20%) + Spatial Density (20%) + Classifier Uncertainty (15%) + OOD Proximity (10%) + Repeat Unverified Detections (10%).

---

## 9. Comprehensive Test & Validation Suite

Run all verification and validation scripts:

```bash
# 1. Backend Integration Tests (18 tests)
python3 -m pytest backend/tests/ -v

# 2. Dataset Schema & Quality Audit (Zero Leakage Check)
python3 scripts/validate_dataset.py
python3 scripts/audit_dataset_quality.py

# 3. Edge Benchmark & Offline Synchronization
python3 scripts/benchmark_edge.py
python3 scripts/test_offline_sync.py

# 4. Field Failure Resilience (10 Scenarios)
python3 scripts/test_field_failures.py

# 5. Risk Engine Validation (7 Scenarios)
python3 scripts/validate_risk_engine.py

# 6. Full End-to-End Surveillance Pipeline (11 Stages)
python3 scripts/test_end_to_end.py

# 7. Field Station Real-Time Simulation (12 Checkpoints)
python3 scripts/simulate_field_station.py

# 8. Frontend Production Build
cd frontend && npm run build
```

---

## 10. How to Run Locally

### Step 1: Start Backend (FastAPI on Port 8005)
```bash
cd /Users/chiranthansv/.gemini/antigravity-ide/scratch/insectsentinel-india
./scripts/run_backend.sh
# Access Swagger API documentation at http://127.0.0.1:8005/docs
```

### Step 2: Start Frontend (Vite on Port 5175)
```bash
cd /Users/chiranthansv/.gemini/antigravity-ide/scratch/insectsentinel-india
./scripts/run_frontend.sh
# Access the web application at http://127.0.0.1:5175
```
