# InsectSentinel India — Phase 6S Final Project & Research Status Matrix
**AI-Based Multi-Species Insect Surveillance & Early-Warning Platform**  
*Document Version:* 1.0  
*Evaluation Framework:* Strict Epistemological & Engineering Classification  
*Date:* 2026-09-08

---

## 1. Status Taxonomy & Strict Classification

To uphold uncompromising academic integrity, every feature and claim in InsectSentinel India is classified into one of six explicit categories:

1. **COMPLETED**: Fully designed, implemented, integrated, and verified in the codebase.
2. **EXPERIMENTALLY VALIDATED**: Evaluated on genuine insect image datasets or test partitions with documented quantitative metrics.
3. **SOFTWARE VALIDATED**: Programmatically verified through automated end-to-end unit and integration test suites.
4. **PROTOTYPE ONLY**: Functional demonstration component serving proof-of-concept purposes.
5. **NOT YET VALIDATED**: Dependent on physical hardware or field conditions that were not tested directly.
6. **FUTURE WORK**: Planned architectural or biological enhancements outside the current scope.

---

## 2. Comprehensive System Component Matrix

| System Subsystem / Feature | Current Classification | Verified Evidence / Justification |
|---|---|---|
| **YOLOv8n Active Edge Detector** | **EXPERIMENTALLY VALIDATED** | Evaluated on `test_india.json` (mAP50: 9.86%, Latency: 17.98ms, Size: 5.92MB). Weights saved in `backend/models/yolov8n_insects.pt`. |
| **YOLOv11s High-Accuracy Detector** | **EXPERIMENTALLY VALIDATED** | Evaluated on `test_india.json` (mAP50: 42.00%, Recall: 75.09%, Latency: 30.67ms). |
| **EfficientNet-B0 Species Classifier** | **EXPERIMENTALLY VALIDATED** | Evaluated on held-out test crops (78.57% Acc, 63.41% weighted F1, Top-3 Acc = 95.24%). |
| **Multi-View Robustness Experiment** | **EXPERIMENTALLY VALIDATED** | Tested Regimes A, B, C; confirmed +14.55% Macro F1 gain from lateral views. |
| **OOD Confidence Sweep ($\tau \in [0.40, 0.90]$)** | **EXPERIMENTALLY VALIDATED** | 11-point sweep; confirmed optimal $\tau = 0.60$ (100% TNR, 92.9% TPR). |
| **Curated Insect Dataset ($N = 276$)** | **COMPLETED** | 276 unique SHA-256 hashes, zero corruptions, zero cross-split session leakage. |
| **ONNX Runtime CPU Inference** | **SOFTWARE VALIDATED** | 11.06ms CPU inference latency (90.4 FPS), model size 11.58MB. |
| **Offline SQLite Buffer Engine** | **SOFTWARE VALIDATED** | Transactional buffer in `edge_buffer.db`; verified 5-phase backoff and drainage. |
| **Edge Failure Recovery (10 Scenarios)** | **SOFTWARE VALIDATED** | 10 synthetic failure injection scenarios passed (10/10 PASS). |
| **FastAPI Backend (24 Endpoints)** | **SOFTWARE VALIDATED** | 18/18 pytest passed; 8/8 security penetration tests passed; Pydantic validation active. |
| **Relational SQLite Database** | **SOFTWARE VALIDATED** | Enforced foreign keys, unique constraints, and 3 verification state transitions. |
| **Temporal Anomaly Engine ($Z \ge 2.5\sigma$)** | **SOFTWARE VALIDATED** | Rolling 7-day and 30-day moving average calculation and surge escalation verified. |
| **Haversine DBSCAN Spatial Clustering** | **SOFTWARE VALIDATED** | Great-circle distance clustering ($\varepsilon = 45\text{ km}$, $\text{min\_samples} = 3$) verified. |
| **Explainable Multi-Factor Risk Engine** | **SOFTWARE VALIDATED** | 5-factor mathematical formula verified across 7 agricultural outbreak scenarios. |
| **Human Verification Audit Workflow** | **SOFTWARE VALIDATED** | Review Prioritizer Score (0–100) and immutable verification audit ledger active. |
| **Multi-Channel Notification Dispatcher** | **SOFTWARE VALIDATED** | SMS, WhatsApp, Email, Push dispatch using non-alarmist early-warning phrasing. |
| **React/Vite Frontend Dashboard (12 Views)** | **SOFTWARE VALIDATED** | Built cleanly via `npm run build` (258ms, 0 errors); interactive GIS Leaflet maps. |
| **Physical Edge Station Engineering Spec** | **PROTOTYPE ONLY** | Complete 11-spec CAD/wiring blueprint (₹18,250 BOM, 50W solar MPPT, IP66 housing). |
| **Station BLR-001 Telemetry** | **SOFTWARE VALIDATED** | Streams real local host OS telemetry (CPU, RAM, Disk, Uptime, Buffer queue). |
| **Simulated Field Stations (KOL, SOL, etc.)** | **PROTOTYPE ONLY** | Geographic nodes across India displaying realistic simulated telemetry. |
| **Raspberry Pi 5 Physical Benchmark** | **NOT YET VALIDATED** | Tested on Host Apple M2 CPU proxy; labeled *"NOT YET BENCHMARKED ON RASPBERRY PI"*. |
| **Long-Term Outdoor Field Soak Test** | **NOT YET VALIDATED** | Continuous multi-week outdoor deployment in monsoon field conditions not yet conducted. |
| **Autonomous Pesticide Spraying** | **FUTURE WORK** | Deliberately excluded by ethical policy; requires physical field verification. |
| **Bio-Acoustic Wingbeat Sensor Fusion** | **FUTURE WORK** | Complementary microphone array to monitor flight frequency during heavy rain. |
| **Large-Scale Continental Ingestion** | **FUTURE WORK** | Expanding dataset from 276 curated images to 50,000+ seasonal field records. |

---

## 3. Academic Integrity Declaration

InsectSentinel India represents a genuine, mathematically grounded, and experimentally audited engineering system. No simulated values have been represented as real hardware benchmarks, and all limitations are explicitly stated in the platform's public documentation and user interface.
