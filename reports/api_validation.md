# InsectSentinel India — Phase 6J API Contract & Validation Report
**AI-Based Multi-Species Insect Surveillance & Early-Warning Platform**  
*Document Version:* 1.0  
*Base URL:* `http://127.0.0.1:8005/api`  
*Format:* RESTful JSON with RFC-4180 CSV streaming export

---

## 1. API Contract Specifications

### 1. System Health (`/api/health`)
- **Method:** `GET`
- **Description:** Checks application vitality, database connectivity, and active ML model status.
- **Input:** None
- **Output:**
  ```json
  {
    "status": "HEALTHY",
    "service": "InsectSentinel API",
    "database": "CONNECTED",
    "inference_engine": "READY (REAL MODEL active)"
  }
  ```
- **Status Code:** `200 OK`
- **Failure Behavior:** Returns 500 if database or critical engine components fail to initialize.

---

### 2. ML Engine Status (`/api/ml/status`)
- **Method:** `GET`
- **Description:** Returns active model backend, device target, weights path, and OOD threshold.
- **Input:** None
- **Output:**
  ```json
  {
    "configured_backend": "yolo",
    "active_backend": "yolo",
    "is_real_model": true,
    "status_label": "REAL MODEL",
    "weights_path": "backend/models/yolov8n_insects.pt",
    "weights_found": true,
    "ood_confidence_threshold": 0.60
  }
  ```
- **Status Code:** `200 OK`

---

### 3. ML Insect Prediction (`/api/ml/predict`)
- **Method:** `POST`
- **Content-Type:** `multipart/form-data`
- **Input Parameters:**
  - `file`: Image file (JPEG, PNG, WebP) [Optional if `forced_species` provided]
  - `threshold`: Float ($0.0 \le \tau \le 1.0$) [Optional, defaults to 0.60]
  - `viewpoint`: String enum (`Top`, `Left`, `Right`, `Front`, `Rear`, `Diagonal`)
  - `forced_species`: String preset name [Optional]
- **Output:**
  ```json
  {
    "evidence_image_data_uri": "data:image/jpeg;base64,...",
    "detection": {
      "bbox": [0.25, 0.25, 0.50, 0.50],
      "confidence": 0.88
    },
    "classification": {
      "species": "Tuta absoluta",
      "confidence": 0.91,
      "ood_status": "ACCEPTED"
    },
    "risk_evaluation": {
      "score": 65.4,
      "level": "HIGH"
    }
  }
  ```
- **Status Code:** `200 OK`
- **Failure Behavior:**
  - `400 Bad Request`: If unsupported file format, out-of-bounds threshold, or no image/preset provided.
  - `413 Payload Too Large`: If uploaded file exceeds 15MB.

---

### 4. Direct Ingestion from Inference (`/api/ml/ingest-from-inference`)
- **Method:** `POST`
- **Content-Type:** `application/json`
- **Input Parameters:** Bounding box coordinates, species name, confidence, camera station ID.
- **Output:** Full persisted `ObservationResponse` with newly allocated ID and UTC timestamp.
- **Status Code:** `200 OK`

---

### 5. Observations Collection (`/api/observations`)
- **Method:** `GET`
- **Query Parameters:** `species`, `category`, `state`, `camera_id`, `risk_level`, `limit` (max 200), `offset`.
- **Output:** Array of `ObservationResponse` items ordered by timestamp descending.
- **Status Code:** `200 OK`

- **Method:** `POST`
- **Description:** Edge monitoring station event ingestion.
- **Input:** `ObservationCreate` JSON body.
- **Output:** Newly committed `ObservationResponse`.
- **Status Code:** `200 OK`
- **Failure Behavior:** `400 Bad Request` if `camera_id` does not exist in `stations` table.

---

### 6. CSV Observation Export (`/api/observations/export/csv`)
- **Method:** `GET`
- **Output:** RFC-4180 compliant CSV stream with Content-Disposition header.
- **Status Code:** `200 OK`

---

### 7. Species Taxonomy Directory (`/api/species`)
- **Method:** `GET`
- **Query Parameters:** `category` (Beneficial, Invasive, etc.), `search` query.
- **Output:** Array of species taxonomy records with ecological roles and risk weights.
- **Status Code:** `200 OK`

---

### 8. Monitoring Stations (`/api/stations`)
- **Method:** `GET`
- **Output:** Array of active stations with GPS coordinates, hardware specifications, battery %, and latest detections.
- **Status Code:** `200 OK`

---

### 9. Edge Station Health Telemetry (`/api/stations/{station_id}/health`)
- **Method:** `GET`
- **Description:** Real-time host software/hardware telemetry for edge station.
- **Output:**
  ```json
  {
    "station_id": "BLR-001",
    "telemetry_source": "DEVELOPMENT HOST TELEMETRY",
    "cpu_usage_pct": 12.4,
    "ram_usage_pct": 71.6,
    "disk_usage_pct": 85.2,
    "uptime_human": "2370h 12m",
    "buffered_observations_pending": 0,
    "buffered_observations_synced": 5
  }
  ```
- **Status Code:** `200 OK`
- **Failure Behavior:** `404 Not Found` if station does not exist.

---

### 10. Early-Warning Alerts (`/api/alerts`)
- **Method:** `GET`
- **Query Parameters:** `risk_level` (HIGH, CRITICAL), `status`.
- **Output:** Array of early-warning alerts with $Z$-score anomaly metrics and recommended actions.
- **Status Code:** `200 OK`

---

### 11. Human Verification Audit (`/api/verification`)
- **Method:** `POST`
- **Input:**
  ```json
  {
    "observation_id": 285,
    "decision": "FIELD_VERIFIED",
    "verifier_name": "Dr. S. K. Nair",
    "notes": "Specimen confirmed."
  }
  ```
- **Output:** Newly committed `VerificationResponse`.
- **Status Code:** `200 OK`
- **Failure Behavior:**
  - `400 Bad Request`: If decision enum is invalid.
  - `404 Not Found`: If observation does not exist.

---

### 12. Temporal Analytics (`/api/analytics/temporal`)
- **Method:** `GET`
- **Output:** Rolling 7-day moving averages, 30-day baseline means ($\mu$), standard deviations ($\sigma$), and Z-scores for every species.
- **Status Code:** `200 OK`

---

### 13. Spatial Clustering Analytics (`/api/analytics/spatial`)
- **Method:** `GET`
- **Output:** Haversine DBSCAN clusters ($\varepsilon = 45.0\text{ km}$, $\text{min\_samples} = 3$) with cluster centroids and density counts.
- **Status Code:** `200 OK`
