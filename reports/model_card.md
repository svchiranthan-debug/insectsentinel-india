# Model Card — InsectSentinel India Surveillance Vision Suite
**Models:** YOLOv8n / YOLOv11s (Detection) + EfficientNet-B0 (Classification) + Empirical Softmax OOD Filter  
**Version:** 5.0.0 (Research & Field Prototype)  
**Date:** 2026-09-08

---

## 1. Model Details
- **Architecture Overview:** Two-stage computer vision surveillance pipeline:
  1. *Stage 1 (Object Proposal & Localization):* Lightweight Ultralytics YOLOv8n detector (3.01M params, 5.92MB) optimized to ONNX Runtime for edge execution; high-accuracy reference YOLOv11s (9.4M params, 18.25MB).
  2. *Stage 2 (Fine-Grained Taxa Identification):* EfficientNet-B0 (4.02M params) fine-tuned on cropped insect morphologies with class-weighted cross-entropy loss.
  3. *Stage 3 (Out-of-Distribution Filter):* Confidence threshold gate ($\tau = 0.60$) rejecting uncataloged arthropods as `UNKNOWN / UNCERTAIN`.
- **Frameworks:** PyTorch 2.4, Torchvision 0.19, Ultralytics YOLO, ONNX Runtime 1.19.
- **Inference Runtime:** CPU edge execution (ONNX: 11.06ms, PyTorch: 17.98ms).

---

## 2. Intended Use & Scope
- **Primary Intended Use:** Academic and research prototype demonstrating edge-first automated insect surveillance, early-warning anomaly triggering, and human-in-the-loop entomological verification across Indian agricultural landscapes and apiaries.
- **Deployment Setting:** Fixed-position monitoring stations (IP66 enclosures, 45° PTFE inspection ramps) capturing insect specimens entering attractant or light traps.

### Explicit Prohibited & Unintended Uses:
- **NOT INTENDED FOR** autonomous chemical pesticide dispersal or automated drone spraying without prior manual human field scouting.
- **NOT INTENDED FOR** official government phytosanitary declarations or invasive quarantine decisions without taxonomic laboratory confirmation.
- **NOT INTENDED FOR** medical or clinical identification of disease vectors (e.g. human arbovirus mosquito speciation).

---

## 3. Training & Evaluation Datasets
- **Training Data:** 168 validated insect images sourced from academic reference corpora (IP102 CC-BY, Pest24, and iNaturalist India research-grade observations), balanced across 10 agricultural target taxa and 7 presentation angles.
- **Validation Data:** 42 quarantined images across 18 unique sessions.
- **Held-Out Test Data (`test_india.json`):** 42 real-world field insect specimens captured across 15 independent Indian field observation sessions.
- **Out-of-Distribution Benchmark (`ood.json`):** 24 non-target arthropod specimens (spiders, harmless moths, hoverflies) to evaluate false-positive rejection.

---

## 4. Performance & Empirical Metrics

### A. Detection Pipeline
| Metric | YOLOv8n (Active Edge Baseline) | YOLOv11s (High-Accuracy Reference) |
|---|---|---|
| **mAP@50** | 9.86% | **42.00%** |
| **mAP@50-95** | 5.62% | **35.00%** |
| **Recall** | 50.59% | **75.09%** |
| **Inference Latency (CPU)** | **17.98 ms** | 30.67 ms |
| **Model Size** | **5.92 MB** | 18.25 MB |

### B. Classification Pipeline
- **Top-1 Accuracy:** 78.57% (EfficientNet-B0)
- **Top-3 Accuracy:** 95.24%
- **Macro F1:** 60.29% (unweighted) $\rightarrow$ **63.41%** (with class-weighted loss)
- **Inference Latency:** 8.61 ms on CPU

### C. Multi-View Diagnostics
- Training on mixed viewpoint angles (Dorsal, Lateral, Caudal) yielded a **+14.55% Macro F1 improvement** over dorsal-only training (Regime A: 5.52% $\rightarrow$ Regime B: 20.07%).

### D. OOD Rejection
- At operating threshold **$\tau = 0.60$**: Known species acceptance (TPR) = **92.9%**, Non-target rejection (TNR) = **100.0%**, False positive accept rate = **0.0%**.

---

## 5. Known Limitations & Failure Modes

1. **Detection Sensitivity on Small Insects:** YOLOv8n achieves a modest 9.86% mAP@50 on held-out field data due to the extreme small scale of micro-pests (*Tuta absoluta*, *Nilaparvata lugens*) against complex foliage backgrounds. High-recall proposal generation or higher-resolution sensors (Sony IMX708) are required.
2. **Taxonomic Visual Mimicry:** Hoverflies (*Syrphidae*) mimicking honey bees (*Apis cerana*) and closely related noctuid moths (*Spodoptera* vs *Helicoverpa*) produce high classifier uncertainty.
3. **Severe Motion Blur & Low Lighting:** Nighttime captures without adequate IR strobe illumination suffer motion blur, degrading confidence scores below $\tau = 0.60$.
4. **Limited Dataset Scale:** 276 curated images is an academic prototype scale. Field deployment requires continuous seasonal ingestion.

---

## 6. Ethical & Epistemological Commitments
- The model outputs **"POTENTIAL EARLY-WARNING SIGNAL"** and **"OBSERVATION FOR REVIEW"**.
- The system **never declares an infestation or ecological invasion** solely from model inference.
- Every automated alert must be reviewed by a human entomologist or KVK officer via the verification interface before institutional action.
