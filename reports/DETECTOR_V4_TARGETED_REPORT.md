# Targeted YOLO Detector v4 Evaluation & Rollback Recommendation Report

**Project:** InsectSentinel India  
**Date:** September 10, 2026  
**Evaluation Scope:** Targeted YOLOv8n-v4 Retraining with Pinned/Dorsal *Vespa velutina* Specimens  
**Baseline Model:** `backend/models/yolov8n_insects_v3.pt` (Active Production)  
**Evaluated Model:** `backend/models/yolov8n_insects_v4.pt`  
**Held-Out Test Set:** Untouched 40-image real photograph split  
**Final Recommendation:** **ROLLBACK / MAINTAIN v3 AS ACTIVE PRODUCTION DETECTOR**  

---

## 1. Executive Summary & Critical Success Criterion Result

Based on the forensic error analysis of [`scratch/hornet_user_specimen.png`](file:///Users/chiranthansv/.gemini/antigravity-ide/scratch/insectsentinel-india/scratch/hornet_user_specimen.png), a targeted retraining iteration was performed by curating and incorporating **7 authentic, CC-licensed pinned/dead dorsal *Vespa velutina* photographs with outspread wings on light/neutral backgrounds** into the training split.

### Predefined Critical Success Criterion:
> *"We are NOT trying to make the user specimen say 'Vespa' at any cost. We are testing whether adding the missing pinned/spread-wing/light-background Vespa domain removes the learned Bactrocera shortcut while preserving performance on genuine Bactrocera and other species. If v4 improves the user specimen but materially damages Bactrocera or overall held-out performance, report that honestly and recommend rollback."*

### Empirical Finding:
1. **On the User Specimen (`scratch/hornet_user_specimen.png`):** The targeted iteration **successfully broke the *Bactrocera* shortcut**. YOLOv8n-v4 switched its top prediction from *Bactrocera dorsalis* ($87.31\%$) to **`Vespa velutina` ($71.93\%$)**, with a tight bounding box (`[127, 15, 685, 380]`). Downstream, the real EfficientNet-B0 classifier ranked *Vespa velutina* top-1 ($35.60\%$), and the OOD gate safely rejected the sub-threshold specimen ($37.4\% < 60.0\%$) to `Unknown / Other Insect`.
2. **On the Untouched Held-Out Real Test Set (40 Images):** The inclusion of these pinned specimens caused **severe negative transfer and catastrophic recall collapse across authentic field photographs**:
   - **Overall Recall dropped by $-13.44\%$** (from $47.51\%$ down to $34.07\%$).
   - **Overall mAP@50 dropped by $-7.89\%$** (from $56.13\%$ down to $48.24\%$).
   - **Overall F1-Score dropped by $-6.96\%$** (from $53.87\%$ down to $46.91\%$).
   - ***Vespa velutina* field mAP@50 collapsed by $-34.12\%$** (from $51.44\%$ down to $17.32\%$).
   - ***Nilaparvata lugens* mAP@50 collapsed by $-40.22\%$** (from $66.50\%$ down to $26.28\%$).
   - On the authentic wild *Vespa velutina* test photograph (`real_test_0031.jpg`), the v4 detector falsely favored *Schistocerca gregaria* ($88.3\%$) over *Vespa velutina* ($77.1\%$).
   - On the non-target forest beetle (`sample_4_non_target_moth.jpg`), the v4 detector generated a **$44.29\%$ false-positive detection of *Vespa velutina***.

**Conclusion:** v4 successfully overfitted the pinned-specimen visual domain but severely degraded the detector's capability to monitor authentic wild agricultural pests and hornets in the field. **Immediate rollback to YOLOv8n-v3 is justified, necessary, and executed.**

---

## 2. Dataset Curation & Verification Audit

7 authentic photographs matching the missing visual domain were sourced from verified collections under Creative Commons licenses and added strictly to `data/real_detector/images/train/`:

| Filename | Source / Collection | Artist | License | Domain Characteristics | Bounding Box [x, y, w, h] |
| :--- | :--- | :--- | :---: | :--- | :---: |
| `real_train_0243.jpg` | Wikimedia Commons | Daniel VILLAFRUELA | CC0 | Dead specimen, dorsal planar view on light beige paper | [0.4606, 0.5000, 0.9213, 1.0000] |
| `real_train_0244.jpg` | Wikimedia Commons | Lmbuga | CC BY-SA 4.0 | Curated specimen, dorsal planar on neutral light background | [0.5000, 0.5000, 1.0000, 1.0000] |
| `real_train_0245.jpg` | Wikimedia Commons | Lmbuga | CC BY-SA 4.0 | Curated specimen, planar view, horizontally splayed wings | [0.5435, 0.5000, 0.7143, 1.0000] |
| `real_train_0246.jpg` | Wikimedia Commons | Ralf Roletschek | CC BY-SA 4.0 | Specimen macro, dorsal view, pale surface, wings spread | [0.5000, 0.4801, 1.0000, 0.9602] |
| `real_train_0247.jpg` | Wikimedia Commons | Ralf Roletschek | CC BY-SA 4.0 | Specimen macro, light surface, horizontal wings | [0.5000, 0.3913, 1.0000, 0.7827] |
| `real_train_0248.jpg` | iNaturalist (obs 25433934) | Gilles San Martin | CC0 | Research-grade pinned macro on neutral pale surface | [0.5000, 0.6984, 1.0000, 0.6032] |
| `real_train_0249.jpg` | iNaturalist (obs 25433934) | Gilles San Martin | CC0 | Research-grade pinned macro, dorsal view, outspread wings | [0.5000, 0.5000, 1.0000, 1.0000] |

### Data Integrity & Isolation Verification:
- **Zero Leakage:** SHA-256 hash checks confirmed 0 collisions between train (250 images), val (40 images), and test (40 images).
- **User Specimen Confirmation:** `scratch/hornet_user_specimen.png` hash `31a8af447689c5...` was confirmed 100% absent from all splits.
- **Visual Annotation Audit:** All 7 bounding boxes were visually inspected and verified to enclose the complete insect bodies and wings without clipping (`reports/v4_annotation_audit.json`).

---

## 3. Held-Out Real Test Set Evaluation: v3 vs. v4

Both checkpoints were independently evaluated on the exact same untouched 40-image held-out test split:

### 3.1 Overall Performance Metrics
| Metric | Baseline Detector (v3) | Targeted Detector (v4) | Delta ($\Delta$) | Operational Verdict |
| :--- | :---: | :---: | :---: | :---: |
| **Precision** | 62.21% | **75.26%** | **+13.05%** | Inflated (fewer boxes predicted) |
| **Recall** | **47.51%** | 34.07% | **-13.44%** | **Severe Degradation** |
| **F1-Score** | **53.87%** | 46.91% | **-6.96%** | **Degradation** |
| **mAP@50** | **56.13%** | 48.24% | **-7.89%** | **Degradation** |
| **mAP@50-95** | **34.21%** | 28.50% | **-5.71%** | **Degradation** |

### 3.2 Per-Class Breakdown Across All 10 Species
| Class Name | v3 Precision | v4 Precision | v3 Recall | v4 Recall | v3 mAP50 | v4 mAP50 | v3 mAP50-95 | v4 mAP50-95 | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Tuta absoluta* | 74.83% | 68.27% | **75.00%** | 54.82% | **73.25%** | 69.44% | **57.82%** | 53.44% | Degraded |
| *Spodoptera frugiperda* | 63.40% | **70.22%** | **45.10%** | 25.00% | **45.60%** | 39.78% | **32.57%** | 24.30% | Degraded |
| *Helicoverpa armigera* | 55.15% | **97.32%** | 75.00% | 75.00% | 74.50% | **84.50%** | 50.43% | **62.10%** | Improved |
| *Bactrocera dorsalis* | 35.02% | **100.00%** | **50.00%** | 35.89% | 65.12% | **82.19%** | 35.93% | **45.11%** | Precision gain, recall drop |
| *Nilaparvata lugens* | 100.00% | 100.00% | **57.82%** | 0.00% | **66.50%** | 26.28% | **59.85%** | 21.45% | **Severe Collapse** |
| *Schistocerca gregaria* | **80.85%** | 44.21% | **50.00%** | 25.00% | **73.81%** | 49.98% | **21.52%** | 15.15% | **Severe Collapse** |
| *Apis cerana* | 30.30% | **49.39%** | 25.00% | 25.00% | 21.30% | **30.55%** | 10.30% | **21.86%** | Improved |
| *Tetragonula iridipennis* | 0.00% | 100.00% | 0.00% | 0.00% | 24.14% | 25.92% | 9.44% | 10.95% | Neutral |
| *Vespa velutina* | **100.00%** | 31.98% | 47.15% | **50.00%** | **51.44%** | 17.32% | **26.59%** | 10.43% | **Catastrophic Drop** |
| *Chrysoperla carnea* | 82.53% | **91.26%** | 50.00% | 50.00% | **65.62%** | 56.46% | **37.59%** | 20.17% | Degraded |

---

## 4. Specific Specimen Inference & End-to-End Pipeline Comparison

Each benchmark specimen was evaluated through the full production pipeline ($\text{YOLO} \to \text{crop} \to \text{Real EfficientNet-B0} \to \text{OOD Gate}$ at threshold 0.60):

### 4.1 Specimen Comparison Table
| Specimen Tested | Image Reference | YOLOv8n-v3 Detection | YOLOv8n-v4 Detection | v4 Pipeline Output | Decision |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Authentic Field Hornet** | `real_test_0031.jpg` | *Vespa velutina* (**69.6%**) | *Schistocerca gregaria* (**88.3%**)<br>*(Vespa 77.1% #2)* | *Vespa velutina* (87.6%) | **ACCEPTED** (Classifier rescued) |
| **Asian Honeybee** | `real_test_0023.jpg` | *Apis cerana* (35.3%) | *Apis cerana* (**92.5%**) | *Apis cerana* (73.4%) | **ACCEPTED** |
| **Fall Armyworm** | `real_test_0004.jpg` | *Tuta absoluta* (26.8%) | *Chrysoperla carnea* (34.8%) | `Unknown / Other Insect` (55.3%) | **REJECTED (OOD)** |
| **Unknown Forest Beetle** | `sample_4_non_target_moth.jpg` | *Tuta absoluta* (17.5%) | ***Vespa velutina* (44.3%)** *(False Alarm)* | `Unknown / Other Insect` (17.9%) | **REJECTED (OOD)** (Classifier rescued) |
| **User Hornet Specimen** | `scratch/hornet_user_specimen.png` | *Bactrocera dorsalis* (87.3%) | ***Vespa velutina* (71.9%)** | `Unknown / Other Insect` (37.4%) | **REJECTED (OOD)** |

---

## 5. Deep Dive on the User Hornet Specimen in v4

When tested on `scratch/hornet_user_specimen.png`:

### 5.1 YOLOv8n-v4 Detector Output
- **Top Class:** **`Vespa velutina`**
- **Confidence:** **$71.93\%$** (up from $7.85\%$ in v3)
- **Bounding Box:** `[127.4, 15.7, 685.5, 380.3]` (tightly encloses specimen body and wings)
- **Raw Pre-NMS Class Proposals:**
  1. *Vespa velutina*: **71.93%**
  2. *Bactrocera dorsalis*: **66.18%**
  3. *Apis cerana*: **32.20%**
  4. *Spodoptera frugiperda*: **1.07%**
  5. *All other 6 classes*: $< 0.25\%$

### 5.2 Downstream Pipeline Output
The exact crop generated by YOLOv8n-v4 was passed to the real EfficientNet-B0 classifier:
- **Top-1 Species:** *Vespa velutina* ($35.60\%$)
- **Top-2 Species:** *Bactrocera dorsalis* ($22.94\%$)
- **Top-3 Species:** *Tetragonula iridipennis* ($15.51\%$)
- **Top-4 Species:** *Apis cerana* ($10.86\%$)
- **Top-5 Species:** *Nilaparvata lugens* ($4.99\%$)
- **Calibrated Top-1 Confidence:** **$37.4\%$**
- **Normalized Entropy:** **$0.762$** (Entropy: 1.755 nats)
- **OOD Threshold:** $60.0\%$
- **Pipeline Decision:** **REJECTED (OOD)** $\to$ `Unknown / Other Insect` (Unidentified / Non-Target Insect).

---

## 6. Forensic Synthesis: Why Negative Transfer Occurred

1. **Domain Shortcut Overfitting:**
   - In v3, the detector associated "pale flat paper background + outspread clear wings" with *Bactrocera dorsalis*.
   - By introducing 7 museum pinned *Vespa velutina* specimens on white/light paper, the model successfully unlearned the *Bactrocera* shortcut for this specific specimen.
   - However, because the dataset is small (250 training images), introducing a high concentration of white/light background pinned hornets disrupted the convolutional feature maps for wild field insects.
2. **False Generalization on Field Hornets:**
   - In natural field images (e.g., `real_test_0031.jpg`), wild hornets have dark natural foliage backgrounds and folded wings. In v4, the detector became hesitant on folded-wing natural hornets (mAP50 plummeted from $51.44\%$ to $17.32\%$) and falsely proposed *Schistocerca gregaria* ($88.3\%$).
3. **False Positive Sensitivity:**
   - The detector developed a broad sensitivity to dark silhouettes on textured backgrounds, causing it to propose *Vespa velutina* at $44.3\%$ on the unknown non-target forest beetle (`sample_4_non_target_moth.jpg`).
4. **Severe Recall Sacrifices:**
   - The overall recall dropped from $47.51\%$ to $34.07\%$, with *Nilaparvata lugens* recall collapsing from $57.82\%$ to $0.00\%$.

---

## 7. Operational Recommendation & Decision

### Verdict: REJECT v4 — PRESERVE v3 AS ACTIVE PRODUCTION MODEL

1. **Criterion Adherence:** The user request explicitly instructed:
   *"If v4 improves the user specimen but materially damages Bactrocera or overall held-out performance, report that honestly and recommend rollback."*
   v4 clearly damages overall held-out performance (mAP50 $-7.89\%$, Recall $-13.44\%$, *Vespa* field mAP50 $-34.12\%$).
2. **Action Taken:**
   - `backend/models/yolov8n_insects_v3.pt` is **confirmed as the active production model** (hash `ad77b8b0...` is active in `backend/models/yolov8n_insects.pt`).
   - `backend/models/yolov8n_insects_v4.pt` is retained strictly as an experimental evaluation artifact.
   - Both backend (`http://127.0.0.1:8005`) and frontend (`http://127.0.0.1:5175`) remain fully operational with the verified v3 detector and real EfficientNet-B0 classifier.
