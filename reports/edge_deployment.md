# EDGE DEPLOYMENT SPECIFICATION & BENCHMARK REPORT — INSECTSENTINEL INDIA (PHASE 4F–4H)

**Target Hardware**: Raspberry Pi 5 (8GB RAM, Broadcom BCM2712 Quad-core ARM Cortex-A76 @ 2.4GHz)  
**Hardware Benchmark Status**: `NOT YET BENCHMARKED ON RASPBERRY PI`  
**Host Benchmark Proxy**: `Host Development CPU (Apple M2) used as Edge Proxy`  

---

## 1. Edge Software Architecture & Component Flow

```
CAMERA SENSOR (USB / CSI)
      │
      ▼
RASPBERRY PI 5 (Edge Station BLR-001)
      │
      ├─► [1] YOLOv8n Detector (320x320, Bounding Box Candidates)
      │
      ├─► [2] Crop Sub-Image Extraction
      │
      ├─► [3] EfficientNet-B0 Classifier (Fine-Grained Species)
      │
      ├─► [4] Out-of-Distribution (OOD) Filter (τ = 0.60 Rejection)
      │
      ├─► [5] Local Evidence Image Storage (Annotated bounding box)
      │
      ▼
LOCAL SQLITE BUFFER (edge_buffer.db)
      │  (Continues logging without network)
      ▼
BACKGROUND SYNC WORKER (Auto-retry & Batching)
      │
══════╪═══════════════════ INTERNET / CELLULAR 4G
      ▼
FASTAPI CENTRAL BACKEND (/api/observations)
      │
      ├─► Central PostgreSQL/SQLite DB
      ├─► Spatiotemporal Clustering & Density Engine
      ├─► Multi-Factor Ecological Risk Engine
      ├─► Early-Warning Signal Generation
      └─► Human / Expert Verification Workflow
```

## 2. Model Optimization Benchmark Results

> [!WARNING]
> **Hardware Honesty Clause**: The following throughput numbers were measured on the host development workstation (Apple M2 CPU proxy). Real physical Raspberry Pi 5 benchmarks are scheduled for field trial deployment and are explicitly marked **NOT YET BENCHMARKED ON RASPBERRY PI**.

| Model Format | Resolution | Precision | Model Size (MB) | Inference Latency (ms) | Throughput (FPS) | Raspberry Pi 5 Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| PyTorch Native | 320x320 | FP32 | 5.92 MB | 16.26 ms | 61.5 FPS | NOT YET BENCHMARKED ON RASPBERRY PI |
| PyTorch Native | 640x640 | FP32 | 5.92 MB | 59.86 ms | 16.7 FPS | NOT YET BENCHMARKED ON RASPBERRY PI |
| ONNX Runtime | 320x320 | FP32 | 11.58 MB | 11.06 ms | 90.4 FPS | NOT YET BENCHMARKED ON RASPBERRY PI |

## 3. Station Configuration Prototype (BLR-001)

- **Station Identifier**: `BLR-001` (GKVK Agricultural Research Station)
- **Geographic Coordinates**: 13.0827° N, 77.5877° E (Elevation: 920m)
- **Capture Mode**: Interval capture (10-second inspection interval)
- **Camera Index**: 0 (USB / CSI standard interface)
- **Local Storage Buffer**: SQLite database `edge/edge_buffer.db` capable of holding >50,000 observations during prolonged cellular outages
- **Re-connection Behavior**: Daemon tests `/api/health` every 5 seconds. When connectivity resumes, un-synced observations upload automatically in FIFO batches of 10.

