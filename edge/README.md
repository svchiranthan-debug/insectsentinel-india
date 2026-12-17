# InsectSentinel India — Edge Station Deployment Package

This package contains the autonomous edge surveillance software designed for deployment on field camera stations powered by the **Raspberry Pi 5** (or compatible ARM64 Linux systems).

---

## 1. System Architecture

```
Field Camera (CSI / USB)
          │
          ▼
Raspberry Pi 5 (Edge Station BLR-001)
          │
          ├─► [1] YOLOv8n Insect Candidate Detector (320x320)
          ├─► [2] Crop Sub-Image Extraction
          ├─► [3] EfficientNet-B0 Fine-Grained Classifier
          ├─► [4] Out-of-Distribution (OOD) Filter (τ = 0.60)
          ├─► [5] Annotated Evidence Image Saved Locally
          │
          ▼
SQLite Offline Buffer (`edge_buffer.db`)
          │ (Zero data loss during cellular/network failure)
          ▼
Background Auto-Sync Daemon
          │
══════════╪════════════════════════════ Cellular / LoRa / WiFi
          ▼
Central FastAPI Backend (`/api/observations`)
```

---

## 2. Hardware Requirements & Specifications

- **Target Computer**: Raspberry Pi 5 (8GB RAM recommended, 4GB minimum)
- **Processor**: Broadcom BCM2712 Quad-core ARM Cortex-A76 @ 2.4 GHz
- **Camera Sensor**: Raspberry Pi Camera Module 3 (Sony IMX708, autofocus) or standard USB UVC webcam
- **Storage**: 64GB+ High-endurance MicroSD or M.2 NVMe SSD (PCIe Gen 2 HAT)
- **Power**: 5V / 5A USB-C PD power supply or 12V solar charge controller with 5V stepdown regulator

---

## 3. Directory Layout

- `inference_service.py` — Main edge daemon running camera capture, inference, local SQLite buffering, and auto-sync.
- `config.yaml` — Station configuration file (Station ID, GPS, thresholds, camera intervals).
- `optimize_model.py` — ONNX export and CPU benchmark profiling script.
- `requirements.txt` — Python dependencies for the edge environment.
- `edge_buffer.db` — Local SQLite buffer database (created automatically on first launch).
- `evidence_crops/` — Local storage directory for annotated candidate insect images.

---

## 4. Installation Instructions (Raspberry Pi 5)

```bash
# 1. Update system packages
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3-pip python3-venv libgl1-mesa-glx libglib2.0-0

# 2. Set up virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install edge dependencies
pip install -r edge/requirements.txt
```

---

## 5. Running the Station

### Single-Shot Test Mode (Verification)
Test the entire pipeline on a single test frame:
```bash
python3 edge/inference_service.py --single-shot ../data/images/test/sample_insect.jpg
```

### Continuous Daemon Mode
Run the station in interval capture mode (default 10s intervals):
```bash
python3 edge/inference_service.py --config edge/config.yaml
```

### Model Optimization & Benchmarking
Run the ONNX export and edge CPU latency profiling:
```bash
python3 edge/optimize_model.py
```

---

## 6. Offline Resilience & Network Synchronization

When an edge station experiences network degradation or cellular blackout:
1. The edge station stores every observation, bounding box, species classification, confidence, and annotated image path into `edge_buffer.db` with status `PENDING`.
2. The background thread checks `/api/health` every 5 seconds.
3. Once the central server becomes reachable, the queue automatically syncs in FIFO batches of 10 records and marks them `SYNCED`.
4. No observations are dropped or lost.

---

## 7. Scientific Labeling Notice

> [!NOTE]
> All latency figures measured on the host workstation are edge proxy benchmarks. Physical Raspberry Pi 5 timings will be recorded upon physical deployment and are currently designated **NOT YET BENCHMARKED ON RASPBERRY PI**.
