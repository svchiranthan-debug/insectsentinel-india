# Class-Agnostic Detector & Two-Stage Pipeline Experiment Report

## Executive Summary
This experiment investigates an architectural refactoring hypothesis for **InsectSentinel India**:
*Should the YOLO object detector serve purely as a class-agnostic insect localizer (`insect` class only), delegating all taxonomic identification to the downstream fine-grained EfficientNet-B0 classifier?*

The inquiry was motivated by the persistent failure of pinned dorsal specimens (notably `scratch/hornet_user_specimen.png`), where YOLOv8n-v3's classification head assigned 87.3% confidence to *Bactrocera dorsalis*, suppressing *Vespa velutina* proposals via Non-Maximum Suppression (NMS).

### Core Findings
1. **Localization Recall Surge**: Collapsing 10 species classes into a single `insect` class boosted insect localization recall on the untouched 40-image real test set from **53.85%** (YOLOv8n-v3) to **79.49%** (Class-Agnostic YOLO), resolving large-scale specimen detection up to **96.67%**.
2. **Catastrophic Precision Collapse (False Positive Explosion)**: Without multi-class taxonomic supervision, the single-class model suffered a severe loss of discriminative boundary knowledge, generating **380 false positives across 40 test images** (averaging 9.5 false boxes per image on foliage, bark crevices, and pebbles). Precision plummeted from **63.64%** to **7.54%**, yielding an F1 score of **0.1378** (vs **0.5833** for v3).
3. **Multi-Crop Aggregation Consistency**: Testing exact-crop, tight-crop (-5%), and contextual-crop (+10%) multi-crop averaging against single-crop on the real test set yielded an identical **79.49%** top-1 classification accuracy (31/39), demonstrating that multi-crop stabilization provides marginal entropy smoothing but does not alter the fundamental classification boundaries.
4. **User Hornet Specimen Probe**:
   - Class-agnostic YOLO successfully localized the specimen with **99.9% confidence** at bounding box `[74.4, 0.0, 694.9, 414.0]`.
   - Downstream EfficientNet-B0 multi-crop inference produced: *Bactrocera dorsalis* (33.15%), *Vespa velutina* (27.95%), *Tetragonula iridipennis* (13.07%), *Schistocerca gregaria* (7.98%), and *Apis cerana* (7.52%).
   - With confidence under the 0.60 threshold and normalized entropy at 0.768, the Out-of-Distribution (OOD) filter correctly rejected automated confirmation without threshold tampering.
5. **Architectural Recommendation**: Retain **YOLOv8n-v3 as the default production model**. Deploy the class-agnostic model as an optional experimental mode (`mode="class_agnostic"`), reserving class-agnostic localization for controlled hardware traps (e.g., illuminated funnel or sticky-pad traps with uniform backgrounds) where background clutter is mechanically suppressed.

---

## 1. Experimental Setup & Methodology

### 1.1 Dataset Transformation
The frozen 10-class dataset (`data/real_detector`, 404 images total) was converted to a class-agnostic dataset (`data/class_agnostic_detector`):
- **Images**: 309 train, 55 val, 40 test.
- **Labels**: Every bounding box label was mapped to class `0` (`insect`).
- **Data Integrity**: Images were linked directly to prevent filesystem divergence and ensure identical train/val/test splits without data leakage.

### 1.2 Model Training
- **Architecture**: Ultralytics YOLOv8n (`nc: 1`, single class `insect`).
- **Hardware**: Apple Silicon GPU (MPS acceleration).
- **Hyperparameters**: 25 epochs, image size 640×640, AdamW optimizer, patience 10, batch size 16.
- **Artifact**: Saved to `backend/models/yolov8n_insects_agnostic.pt` (3.0M parameters).

---

## 2. Quantitative Localization Benchmark

Evaluated on the untouched held-out real test set (40 images, 39 ground-truth insects, 1 negative control image):

| Metric | Production YOLOv8n-v3 (Species-Aware) | Experimental Class-Agnostic YOLO | Delta |
| :--- | :---: | :---: | :---: |
| **Ground Truth Insects** | 39 | 39 | - |
| **True Positives (TP)** | 21 | **31** | +10 (+47.6%) |
| **False Positives (FP)** | **12** | 380 | +368 (+3066%) |
| **False Negatives (FN)** | 18 | **8** | -10 (-55.6%) |
| **Localization Precision** | **63.64%** | 7.54% | -56.10% |
| **Localization Recall** | 53.85% | **79.49%** | +25.64% |
| **F1 Score** | **0.5833** | 0.1378 | -0.4455 |

### Recall by Insect Scale Buckets

| Bounding Box Scale (% Image Area) | Ground Truth | YOLOv8n-v3 Recall | Class-Agnostic Recall | Observation |
| :--- | :---: | :---: | :---: | :--- |
| **Small Scale (<10%)** | 2 | 0.0% (0/2) | **50.0%** (1/2) | Single-class finds faint speckles |
| **Medium Scale (10–20%)** | 7 | **28.57%** (2/7) | 14.29% (1/7) | IoU overlap threshold sensitivity |
| **Large Scale (>20%)** | 30 | 63.33% (19/30) | **96.67%** (29/30) | Massive recall recovery |

---

## 3. Multi-Crop Downstream Classification Benchmark

Testing the real EfficientNet-B0 classifier on all 39 ground-truth test crops comparing standard single-crop vs. 3-scale multi-crop aggregation (Exact crop, Tight -5% crop, Contextual +10% crop):

| Strategy | Top-1 Accuracy | Correct / Evaluated | Mean Normalized Entropy |
| :--- | :---: | :---: | :---: |
| **Single-Crop Baseline** | 79.49% | 31 / 39 | 0.442 |
| **Multi-Crop Aggregation** | 79.49% | 31 / 39 | 0.437 |

**Analysis**: Multi-crop aggregation slightly stabilizes prediction entropy (-0.005) but does not alter top-1 predictions across the evaluation set. Downstream classification accuracy is governed primarily by taxonomic representation in the classifier weights rather than scale jitter.

---

## 4. Case Studies & Probe Analysis

### Case Study 1: Authentic Field *Vespa velutina* (`real_test_0032.jpg`)
- **YOLOv8n-v3**: Detected at 93.1% confidence.
- **Class-Agnostic YOLO**: Detected at 93.1% confidence.
- **Downstream EfficientNet**: Correctly classified as *Vespa velutina* at 77.3% confidence ($> 0.60$ threshold).
- **OOD Decision**: Accepted.
- **System Note**: `Vespa velutina — pending human verification.`

### Case Study 2: Pinned Dorsal Specimen (`scratch/hornet_user_specimen.png`)
- **YOLOv8n-v3 Proposal**:
  - Class: *Bactrocera dorsalis* (87.3% confidence).
  - Suppression: *Vespa velutina* proposal suppressed by NMS.
- **Class-Agnostic YOLO Proposals**:
  - Proposal 1: `insect` (99.9% confidence, box `[74.4, 0.0, 694.9, 414.0]`).
  - Proposal 2: `insect` (43.8% confidence).
- **Downstream EfficientNet-B0 Probability Distribution**:
  - 1. *Bactrocera dorsalis*: **33.15%**
  - 2. *Vespa velutina*: **27.95%**
  - 3. *Tetragonula iridipennis*: **13.07%**
  - 4. *Schistocerca gregaria*: **7.98%**
  - 5. *Apis cerana*: **7.52%**
- **Entropy & OOD Status**: Normalized Entropy = 0.768, Top-1 confidence = 33.15%.
- **OOD Filter**: Correctly **REJECTED** (0.3315 < 0.60).
- **System Output**: `Unknown / Other Insect`
- **Scientific Verification Note**:
  `An insect was confidently localized, but species identification remains uncertain (Vespa velutina signal detected at 28.0% — pending human verification).`

### Case Study 3: Negative Control Image (Pebbles / Background Foliage)
- **YOLOv8n-v3**: 0 detections (clean rejection).
- **Class-Agnostic YOLO**: **19 false positive detections**.

---

## 5. False Positive Root Cause Analysis
Why did the class-agnostic detector produce 380 false alarms on 40 images?
1. **Loss of Negative Feature Suppression**: In a 10-class species-aware detector, the loss function penalizes confusing leaf veins or bark texture with specific species features (e.g. wings, legs, antennae). When trained with only `insect`, any high-contrast edge or insect-sized blob is rewarded as a candidate box.
2. **Dense Natural Foliage Complexity**: Real-world agricultural imagery contains extensive organic clutter. Without high box-confidence thresholds or multi-class semantic contrast, single-class detection behaves like an unconstrained saliency detector.
3. **Implication for Downstream Classifier**: Sending 9.5 candidate crops per image to EfficientNet-B0 increases server latency by 950% and floods the OOD filter with non-insect textures (leaves, soil, twigs), risking spurious classification leakage.

---

## 6. Architecture & Implementation Decisions

1. **Production Default Remains YOLOv8n-v3**:
   - `species_aware` mode is preserved as the default in `backend/ml/detector.py` and `backend/routers/inference.py`.
   - YOLOv8n-v3 provides a balanced precision (63.6%) and operational safety without false alarm floods.
2. **Experimental Class-Agnostic Mode Available**:
   - Both models are supported side-by-side.
   - API clients can pass `mode="class_agnostic"` to activate `backend/models/yolov8n_insects_agnostic.pt`.
3. **Standard Scientific Phrasing Implemented**:
   - When an insect is detected ($\ge 50\%$) but species is uncertain ($< 60\%$ OOD threshold):
     `"An insect was confidently localized, but species identification remains uncertain."`
   - When species classification is accepted ($\ge 60\%$):
     `"[Species Name] — pending human verification."`
4. **No Synthetic Metric Fabrication or Threshold Lowering**:
   - The 0.60 threshold and 0.88 entropy limit remain strictly enforced.

---

## 7. Verification Summary
- **Backend Test Suite**: 18/18 tests passed (`PYTHONPATH=. python3 -m pytest backend/tests/`).
- **Frontend Production Build**: Vite v8.2.2 compiled with zero errors in 239ms.
- **API Health**: Verified running on `http://127.0.0.1:8005/api/health`.
