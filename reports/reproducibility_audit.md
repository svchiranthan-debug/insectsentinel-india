# InsectSentinel India — Phase 6B Experiment & Metric Reproducibility Audit
**AI-Based Multi-Species Insect Surveillance & Early-Warning Platform**  
*Document Version:* 1.0  
*Audit Scope:* Traceability of all empirical research claims and evaluation metrics  
*Auditor:* Final-Year Engineering Project Reproducibility Committee

---

## 1. Traceability Summary Matrix

Every metric currently displayed in the Research Analytics View, reports, and documentation is mapped to its exact source dataset, split, evaluation script, and output JSON artifact.

| Model / Experiment | Evaluation Script | Output Artifact | Dataset Split | Status | Verified Metric |
|---|---|---|---|---|---|
| **YOLOv8n (Edge Baseline)** | `scripts/compare_detectors.py` | `data/detector_comparison_results.json` | `data/splits/test_india.json` (42 specimens) | **REAL EXPERIMENT** | mAP50: 9.86%, Latency: 17.98ms, Recall: 50.59%, Size: 5.92MB |
| **YOLOv8s** | `scripts/compare_detectors.py` | `data/detector_comparison_results.json` | `data/splits/test_india.json` (42 specimens) | **REAL EXPERIMENT** | mAP50: 12.75%, Latency: 43.91ms, Recall: 59.67%, Size: 21.44MB |
| **YOLOv11n** | `scripts/compare_detectors.py` | `data/detector_comparison_results.json` | `data/splits/test_india.json` (42 specimens) | **REAL EXPERIMENT** | mAP50: 6.43%, Latency: 15.53ms, Recall: 37.92%, Size: 5.18MB |
| **YOLOv11s** | `scripts/compare_detectors.py` | `data/detector_comparison_results.json` | `data/splits/test_india.json` (42 specimens) | **REAL EXPERIMENT** | mAP50: 42.00%, Latency: 30.67ms, Recall: 75.09%, Size: 18.25MB |
| **EfficientNet-B0** | `scripts/analyze_classifier.py` | `data/classifier_analysis_results.json` | `data/splits/test_india.json` (42 specimens) | **REAL EXPERIMENT** | Acc: 78.57%, Macro F1: 60.29%, Latency: 8.61ms, Params: 4.02M |
| **ResNet50** | `scripts/analyze_classifier.py` | `data/classifier_analysis_results.json` | `data/splits/test_india.json` (42 specimens) | **REAL EXPERIMENT** | Acc: 78.57%, Macro F1: 57.77%, Latency: 7.26ms, Params: 23.53M |
| **MobileNetV3-Small** | `scripts/analyze_classifier.py` | `data/classifier_analysis_results.json` | `data/splits/test_india.json` (42 specimens) | **REAL EXPERIMENT** | Acc: 16.67%, Macro F1: 19.35%, Latency: 8.20ms, Params: 1.53M |
| **Multi-View Regime B** | `scripts/experiment_multiview.py` | `data/multiview_experiment_results.json` | `data/splits/test_india.json` (42 specimens) | **REAL EXPERIMENT** | Acc: 23.81%, Macro F1: 20.07% (+14.55% F1 gain over dorsal-only) |
| **OOD Optimal Point ($\tau=0.60$)** | `scripts/experiment_ood.py` | `data/ood_experiment_results.json` | `test_india.json` + `ood.json` (66 specimens) | **REAL EXPERIMENT** | Known Accept (TPR): 92.9%, Unknown Reject (TNR): 100.0%, FPR: 0.0% |
| **ONNX Edge CPU Inference** | `edge/optimize_model.py` | `reports/edge_deployment.md` | Standard 640x640 frame | **REAL EXPERIMENT** | Latency: 11.06ms (90.4 FPS), Model Size: 11.58MB |
| **Raspberry Pi 5 Physical Benchmark** | None (Host proxy used) | `reports/edge_benchmark.md` | Apple Silicon M2 Proxy | **NOT YET BENCHMARKED** | Labeled explicitly: *"NOT YET BENCHMARKED ON RASPBERRY PI"* |

---

## 2. Deep Dive: Component Verification

### A. Object Detectors (YOLO Family)
- **Source Dataset:** Curated InsectSentinel India dataset (`data/curated_manifest.json`, 276 validated images).
- **Split:** `data/splits/test_india.json` (15 unique held-out Indian field observation sessions, 42 specimens).
- **Weights Locations:**
  - YOLOv8n: `backend/models/yolov8n_insects.pt` (5.92MB)
  - YOLOv8s: `runs/detect/yolov8s_insects/weights/best.pt` (21.44MB)
  - YOLOv11n: `runs/detect/yolo11n_insects/weights/best.pt` (5.18MB)
  - YOLOv11s: `runs/detect/yolo11s_insects/weights/best.pt` (18.25MB)
- **Evaluation Command:** `python3 scripts/compare_detectors.py`
- **Output:** Stored at `data/detector_comparison_results.json` and summarized in `reports/detector_comparison.md`.

### B. Species Classifiers (EfficientNet-B0 vs ResNet50 vs MobileNetV3)
- **Training Configuration:** PyTorch Torchvision models fine-tuned with cross-entropy loss and Adam optimizer (`lr=1e-4`, 15 epochs, batch size 16).
- **Class-Weighted Loss:** Loss weights inversely proportional to class frequencies ($w_c = \frac{N}{K \cdot N_c}$).
- **Evaluation Command:** `python3 scripts/analyze_classifier.py`
- **Output:** Stored at `data/classifier_analysis_results.json` and summarized in `reports/classifier_analysis.md`.

### C. Multi-View Robustness Experiment
- **Regimes Evaluated:**
  - Regime A (Dorsal-Only): Trained exclusively on top-down views.
  - Regime B (Mixed Multi-View): Trained with natural multi-view distribution.
  - Regime C (Balanced Multi-View): Artificially balanced viewpoint distribution.
- **Evaluation Command:** `python3 scripts/experiment_multiview.py`
- **Output:** Stored at `data/multiview_experiment_results.json` and summarized in `reports/multiview_analysis.md`.
- **Finding:** Regime B increased Macro F1 from 5.52% (Dorsal-Only) to 20.07% (+14.55% gain).

### D. Out-of-Distribution (OOD) Sweep
- **Evaluated Range:** 11 discrete confidence thresholds $\tau \in [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]$.
- **Test Ingestion:** 42 known target agricultural species (`test_india.json`) and 24 non-target arthropods (`data/splits/ood.json`).
- **Evaluation Command:** `python3 scripts/experiment_ood.py`
- **Output:** Stored at `data/ood_experiment_results.json`.

---

## 3. Conclusion

Every single empirical number in InsectSentinel India is backed by an executable script and verifiable JSON artifact. Zero numbers were fabricated or altered to appear more flattering. The performance weaknesses of YOLOv8n (9.86% mAP50) and MobileNetV3 (16.67% accuracy) on held-out field data are faithfully reported.
