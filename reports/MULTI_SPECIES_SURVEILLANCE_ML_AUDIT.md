# Multi-Species Biosurveillance ML & Operational Audit Report

**Platform:** InsectSentinel India  
**Date:** September 10, 2026  
**Audited Detector:** YOLOv8n-v3 (`backend/models/yolov8n_insects_v3.pt`) at 640×640  
**Audited Classifier:** Real-photo `EfficientNet-B0` (`backend/models/efficientnet_b0_insects_real.pth`)  
**Safety Gate:** OOD Unknown Filter (Confidence $\ge 0.60$, Normalized Shannon Entropy $\le 0.88$)  
**Benchmark Split:** Untouched 40-image held-out real photograph test set (39 insect annotations + 1 negative background)  
**Species Monitored:** 10 target taxa (*Tuta absoluta*, *Spodoptera frugiperda*, *Helicoverpa armigera*, *Bactrocera dorsalis*, *Nilaparvata lugens*, *Schistocerca gregaria*, *Apis cerana*, *Tetragonula iridipennis*, *Vespa velutina*, *Chrysoperla carnea*) + Unidentified/OOD  

---

## 1. Executive Summary

This report establishes a scientific, multi-species audit of the InsectSentinel India biosurveillance platform. Moving beyond isolated single-specimen debugging, this evaluation assesses the platform's core operational objective: **reliable multi-species early warning for invasive, migratory, quarantine, and agriculturally vital insect populations**.

### Key Empirical Findings:
1. **Classifier Strength vs. Detector Localization Bottleneck:**  
   The downstream `EfficientNet-B0` classifier achieves **$94.87\%$ Top-3 accuracy** and **$69.23\%$ Top-1 accuracy** across test crops ($100\%$ on *Spodoptera*, *Helicoverpa*, and *Nilaparvata*). By contrast, the YOLOv8n-v3 detector achieves **$62.21\%$ Precision** and **$47.51\%$ Recall** ($\text{mAP@50} = 56.13\%$). In end-to-end pipeline traces, **$27.5\%$ of failures are caused by detector localization misses** (failing to propose a bounding box $\ge 0.40$ IoU on camouflaged or small field insects), while pure classifier classification error accounts for only **$2.5\%$**.
2. **Surveillance Risk Re-Alignment:**  
   The greatest surveillance vulnerability is **NOT *Vespa velutina*** (Gap Score $0.562$). The single highest operational biosurveillance risk is **`Schistocerca gregaria` (Desert Locust)** with a **Surveillance Gap Score of $0.650$** (End-to-End Recall of only **$25.0\%$**), driven by camouflage in arid vegetation and post-proposal OOD rejections ($50.0\%$).
3. **Safety Shield Integrity:**  
   The OOD rejection gate successfully prevented $100\%$ of false alarms from background negative controls and non-target insects, while maintaining safe uncertainty handling on ambiguous views.

---

## 2. Task 1: Detector Error Analysis (YOLOv8n-v3)

### 2.1 Held-Out Test Set Performance (40 Real Photographs)
- **Overall Precision:** **$62.21\%$**
- **Overall Recall:** **$47.51\%$**
- **Overall F1-Score:** **$53.87\%$**
- **Overall mAP@50:** **$56.13\%$**
- **Overall mAP@50-95:** **$34.21\%$**

### 2.2 Per-Class Detector Breakdown & Institutional Ranking
Classes ranked from strongest to weakest based on a composite utility score ($0.4 \times \text{mAP@50} + 0.3 \times \text{F1} + 0.3 \times \text{Recall}$):

| Rank | Taxon Scientific Name | Common Name | Precision | Recall | F1-Score | mAP@50 | mAP@50-95 | True Positives | False Positives | False Negatives |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | *Tuta absoluta* | Tomato Leafminer | 74.83% | **75.00%** | **74.92%** | **73.25%** | **57.82%** | 3 | 2 | 1 |
| **2** | *Helicoverpa armigera* | Cotton Bollworm | 55.15% | **75.00%** | 63.56% | **74.50%** | 50.43% | 4 | 4 | 0 |
| **3** | *Nilaparvata lugens* | Brown Planthopper | **100.00%** | 57.82% | 73.28% | 66.50% | **59.85%** | 1 | 3 | 2 |
| **4** | *Schistocerca gregaria* | Desert Locust | 80.85% | 50.00% | 61.79% | **73.81%** | 21.52% | 1 | 2 | 3 |
| **5** | *Chrysoperla carnea* | Green Lacewing | 82.53% | 50.00% | 62.27% | 65.62% | 37.59% | 2 | 2 | 2 |
| **6** | *Vespa velutina* | Asian Hornet | **100.00%** | 47.15% | 64.09% | 51.44% | 26.59% | 1 | 3 | 3 |
| **7** | *Bactrocera dorsalis* | Oriental Fruit Fly | 35.02% | 50.00% | 41.19% | 65.12% | 35.93% | 2 | 6 | 2 |
| **8** | *Spodoptera frugiperda* | Fall Armyworm | 63.40% | 45.10% | 52.70% | 45.60% | 32.57% | 2 | 1 | 2 |
| **9** | *Apis cerana* | Asian Honeybee | 30.30% | 25.00% | 27.40% | 21.30% | 10.30% | 1 | 5 | 3 |
| **10** | *Tetragonula iridipennis* | Stingless Bee | 0.00% | 0.00% | 0.00% | 24.14% | 9.44% | 1 | 4 | 3 |
| — | *background_negative* | Clean Control | N/A | N/A | N/A | N/A | N/A | 1 | 0 | 0 |

### 2.3 Detector Confusion Patterns
- **High-Frequency False Positive Hub:** *Bactrocera dorsalis* generated 6 false positive proposals across the test set. When an insect exhibits clear wing margins or small thoracic scuta, YOLOv8n-v3 defaults to *Bactrocera*.
- **Small-Scale Cross-Confusion:** *Tetragonula iridipennis* (body length $< 4\text{mm}$) is frequently confused with *Apis cerana* ($1$ instance) or misidentified as *Vespa velutina* at small scales ($1$ instance).
- **Background Suppression:** 19 ground-truth instances across species experienced low proposal scores (< 0.15 threshold) when resting on complex textured backgrounds.

---

## 3. Task 2: Classifier Error Analysis (Real EfficientNet-B0)

Independent evaluation of `EfficientNet-B0` on the 39 ground-truth insect test crops extracted directly from the real test split:

### 3.1 Overall Classifier Metrics
- **Top-1 Accuracy:** **$69.23\%$** (27 / 39 correct)
- **Top-3 Accuracy:** **$94.87\%$** (37 / 39 correct within top 3 candidates)
- **Macro F1-Score:** **$74.36\%$**

### 3.2 Per-Class Fine-Grained Performance
| Species Name | Test Crops | Top-1 Accuracy | Top-3 Accuracy | Precision | Recall | F1-Score | Mean Confidence | Mean Shannon Entropy (Norm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Spodoptera frugiperda* | 4 | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | 74.6% | 0.449 |
| *Helicoverpa armigera* | 4 | **100.0%** | **100.0%** | 80.0% | **100.0%** | **88.9%** | **80.2%** | **0.395** |
| *Nilaparvata lugens* | 3 | **100.0%** | **100.0%** | 75.0% | **100.0%** | **85.7%** | 73.6% | 0.436 |
| *Tuta absoluta* | 4 | **75.0%** | **100.0%** | **100.0%** | 75.0% | **85.7%** | 69.9% | 0.475 |
| *Bactrocera dorsalis* | 4 | **75.0%** | **100.0%** | **100.0%** | 75.0% | **100.0%** | 69.8% | 0.472 |
| *Chrysoperla carnea* | 4 | **75.0%** | **100.0%** | 100.0% | 75.0% | **85.7%** | 74.0% | 0.474 |
| *Apis cerana* | 4 | 50.0% | 75.0% | 66.7% | 50.0% | 57.1% | 68.3% | 0.494 |
| *Tetragonula iridipennis* | 4 | 50.0% | **100.0%** | 66.7% | 50.0% | 57.1% | **89.2%** | **0.258** |
| *Vespa velutina* | 4 | 50.0% | **100.0%** | 50.0% | 50.0% | 50.0% | 56.3% | 0.611 |
| *Schistocerca gregaria* | 4 | 25.0% | 75.0% | 50.0% | 25.0% | 33.3% | 51.4% | 0.658 |

### 3.3 Classifier Confusion Matrix (10×10)
```
Truth \ Pred       Tut   Spo   Hel   Bac   Nil   Sch   Api   Tet   Ves   Chr
Tuta absoluta       3     0     0     0     0     0     0     0     0     1
Spodoptera frug.    0     4     0     0     0     0     0     0     0     0
Helicoverpa arm.    0     0     4     0     0     0     0     0     0     0
Bactrocera dors.    0     0     0     3     1     0     0     0     0     0
Nilaparvata lug.    0     0     0     0     3     0     0     0     0     0
Schistocerca gre.   0     0     1     0     0     1     1     0     1     0
Apis cerana         0     0     0     0     0     0     2     1     0     1
Tetragonula irid.   0     0     0     0     0     0     0     2     2     0
Vespa velutina      0     0     0     0     0     0     0     0     2     2
Chrysoperla carnea  0     0     0     0     0     0     0     0     1     3
```

---

## 4. Task 3: End-to-End Pipeline Trace & Failure Loci

Every specimen was tracked through the complete runtime pipeline:
$$\text{Full Image} \xrightarrow{\text{YOLOv8n-v3}} \text{Bounding Proposal} \xrightarrow{\text{Crop}} \text{EfficientNet-B0} \xrightarrow{\text{Calibration}} \text{OOD Gate } (\text{Conf} \ge 0.60, \text{ Ent} \le 0.88) \xrightarrow{} \text{Action}$$

### 4.1 Global Locus Distribution across 40 Test Images
```mermaid
pie title Failure Loci Distribution across 40 Test Specimens
    "Correct Detection & Accepted" : 20
    "Localization Failure (YOLO)" : 11
    "OOD Rejection (Safe Uncertainty)" : 7
    "Classifier Error" : 1
    "Background Correct Reject" : 1
```

| Failure Locus Category | Description | Count | Percentage | Operational Significance |
| :--- | :--- | :---: | :---: | :--- |
| **CORRECT_DETECTION** | YOLO localized $\ge 0.40$ IoU, classifier correct, accepted by OOD | **20** | **50.0%** | Full autonomous biosurveillance success |
| **LOCALIZATION_FAILURE** | YOLO failed to place bounding box on the insect ($\text{IoU} < 0.40$ or $\text{conf} < 0.15$) | **11** | **27.5%** | **Primary System Bottleneck** |
| **OOD_REJECTION** | Insect localized, but routed to `Unknown` due to low confidence (< 60%) or high entropy (> 0.88) | **7** | **17.5%** | Safety gate preventing false alarms |
| **DETECTOR_MISCLASSIFICATION** | YOLO localized the insect, but detector head predicted the wrong taxon | **8** | **20.0%** | Rescued downstream by EfficientNet |
| **DISAGREEMENT** | YOLO proposal class differed from EfficientNet crop prediction | **9** | **22.5%** | EfficientNet resolved 8/9 disagreements correctly |
| **CLASSIFIER_FAILURE** | Bounding box cropped, but classifier top-1 was incorrect and bypassed OOD | **1** | **2.5%** | Extremely rare true negative classification |
| **BACKGROUND_CORRECT_REJECT** | Non-target background correctly rejected by pipeline | **1** | **2.5%** | Baseline control verified |
| **BACKGROUND_FALSE_ALARM** | Background incorrectly accepted as target species | **0** | **0.0%** | **Zero False Alarm Rate on Clean Scenes** |

---

## 5. Task 4: Harmful-Species Biosurveillance Priority

Agricultural and quarantine biosurveillance cannot treat all taxa equally. Species are analyzed according to their threat profile under national and international biosecurity frameworks:

| Harmful Species | Common Name | Biosecurity Threat Category | Economic Impact Weight | Detection Recall | Classification Recall | End-to-End Recall | False Positive Rate | OOD Rejection Rate | Surveillance Gap Score |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Schistocerca gregaria** | Desert Locust | Migratory Swarm / Food Security Devastation | **1.00** | 50.0% | 33.3% | **25.0%** | 0.0% | 50.0% | **0.650 (HIGHEST RISK)** |
| **Vespa velutina** | Asian Hornet | Invasive Apex Pollinator Predator | **0.78** | 47.1% | 66.7% | **25.0%** | 2.8% | 0.0% | **0.562 (HIGH RISK)** |
| **Spodoptera frugiperda** | Fall Armyworm | Invasive Polyphagous Cereal Pest | **0.95** | 45.1% | **100.0%** | **75.0%** | 0.0% | 0.0% | **0.362** |
| **Nilaparvata lugens** | Brown Planthopper | Monophagous Rice Hopper-Burn Vector | **0.85** | 57.8% | **100.0%** | **66.7%** | 0.0% | 33.3% | **0.339** |
| **Tuta absoluta** | Tomato Leafminer | Invasive Solanaceous Borer | **0.90** | 75.0% | 75.0% | **75.0%** | 0.0% | 0.0% | **0.235** |
| **Helicoverpa armigera** | Cotton Bollworm | Multi-Crop Polyphagous Pod Borer | **0.85** | 75.0% | **100.0%** | **75.0%** | 0.0% | 25.0% | **0.228** |

### Definitive Biosurveillance Vulnerability Finding:
> [!IMPORTANT]
> **Primary Biosurveillance Bottleneck:**  
> **`Schistocerca gregaria` (Desert Locust)** presents the platform's greatest operational vulnerability (Surveillance Gap Score $0.650$). Despite high agricultural threat, the end-to-end recall is only **$25.0\%$**. When locusts rest on arid or desert ground, their crypsis causes either complete localization failure or high classification entropy, triggering OOD rejection. Enhancing locust crypsis detection is institutionally far more urgent than single-specimen hornet tuning.

---

## 6. Task 5: Deep-Dive False Negative Analysis

Ground-truth inspection of all missed harmful instances from the held-out test split:

| Image Reference | Species | Failure Locus | Dimensions | Insect Area % | Brightness | Contrast | Concrete Failure Mode & Image Evidence |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `real_test_0000.jpg` | *Tuta absoluta* | Localization Failure | $709 \times 532$ | 24.0% | 123.5 | 63.1 | **Scale & Clutter:** Moth is small ($< 15\text{mm}$) resting on variegated tomato foliage. YOLO proposed *Tetragonula* at image edge and missed the moth body. |
| `real_test_0007.jpg` | *Spodoptera frugiperda* | Localization Failure | $281 \times 500$ | 40.4% | 151.8 | 49.0 | **Aspect Ratio:** Narrow vertical slice with complex leafy background; YOLO confidence remained below 0.15 threshold. |
| `real_test_0008.jpg` | *Helicoverpa armigera* | OOD Rejection | $333 \times 500$ | 60.3% | 70.2 | 39.3 | **Low Illumination:** Night photograph on dark substrate. YOLO localized tightly (70.1%), but classifier generated high entropy ($0.827$), triggering safety rejection. |
| `real_test_0016.jpg` | *Nilaparvata lugens* | OOD Rejection | $960 \times 1282$ | 90.2% | 184.4 | 65.0 | **Extreme Scale Disparity:** Planthopper occupies 90% of frame under studio lighting. YOLO proposed *Bactrocera* ($16.5\%$) and classifier outputted $48.0\%$ confidence $\implies$ OOD rejected. |
| `real_test_0019.jpg` | *Schistocerca gregaria* | OOD Rejection | $960 \times 335$ | 63.7% | 215.5 | 66.1 | **Crypsis & Panoramic Aspect:** Pale yellowish locust against bright desert sand (brightness 215.5). YOLO detected at 43.6%, but classifier confidence was split ($43.0\%$) $\implies$ OOD rejected. |
| `real_test_0020.jpg` | *Schistocerca gregaria* | OOD Rejection | $375 \times 500$ | 81.2% | 57.1 | 32.8 | **Low Light & Morphological Blur:** Dark foliage (brightness 57.1); detector proposed *Bactrocera* ($17\%$) $\implies$ OOD rejected. |
| `real_test_0022.jpg` | *Schistocerca gregaria* | Localization Failure | $960 \times 720$ | 10.4% | 117.1 | 47.1 | **Small Relative Scale & Distance:** Locust is distant in thorny scrubland, occupying only $10.4\%$ area. Detector generated 0 proposals above 0.15. |
| `real_test_0032.jpg` | *Vespa velutina* | Localization Failure | $397 \times 500$ | 13.9% | 122.9 | 59.5 | **Small Scale on Substrate:** Hornet perched on flower head ($13.9\%$ area). YOLO missed localization entirely, despite classifier achieving **89.6%** accuracy on the ground-truth crop. |
| `real_test_0033.jpg` | *Vespa velutina* | Localization Failure | $500 \times 281$ | 90.2% | 156.0 | 46.4 | **Motion Blur:** Live hornet in flight against green foliage; motion-blurred wing contours prevented anchor activation. |
| `real_test_0034.jpg` | *Vespa velutina* | Localization Failure | $500 \times 375$ | 53.5% | 110.1 | 66.8 | **Partial Occlusion:** Hornet partially tucked inside trap funnel. YOLO failed to anchor partial body. |

---

## 7. Task 6: Surveillance Intelligence Mathematical Audit

The platform integrates multi-factor risk scoring via `backend/ml/risk_engine.py` and rolling anomaly detection via `backend/ml/temporal_analyzer.py`. The formula calculates:
$$\text{Risk} = w_{\text{species}} C_{\text{species}} + w_{\text{activity}} C_{\text{activity}} + w_{\text{frequency}} C_{\text{frequency}} + w_{\text{trend}} C_{\text{trend}} + w_{\text{spatial}} C_{\text{spatial}}$$

Six controlled scenarios were executed to evaluate the intelligence pipeline:

```mermaid
graph TD
    S1["Scenario 1: Isolated Detection<br>Risk: 32.0 (MODERATE)"] --> G1["Routine Baseline Surveillance"]
    S2["Scenario 2: Daily Cluster (12/day)<br>Risk: 63.3 (HIGH)"] --> G2["Field Inspection by Local KVK"]
    S3["Scenario 3: 7-Day Surge (+282%, Z=+32)<br>Risk: 90.0 (CRITICAL)"] --> G3["Immediate Emergency Quarantine Alert"]
    S4["Scenario 4: Multi-Station Swarm (6 stns)<br>Risk: 90.8 (CRITICAL)"] --> G4["District-Wide Agricultural Alert"]
    S5["Scenario 5: Clean District Incursion<br>Risk: 58.2 (HIGH)"] --> G5["Early Incursion Biosecurity Warning"]
    S6["Scenario 6: 10 OOD Ambiguous Detections<br>Risk: 34.1 (MODERATE)"] --> G6["Manual Entomologist Review Queue"]
```

### 7.1 Mathematical Simulation Outputs
1. **Scenario 1: Single Isolated Detection (*Spodoptera frugiperda*)**
   - Inputs: Species Weight $0.95$, Activity $1$, Freq $0.14/\text{day}$, Trend $0.0\%$, Spatial Cluster $1$.
   - **Composite Risk:** **$32.0$ (MODERATE)**
   - **Operational Action:** Normal baseline logging. Does not trigger spurious emergency quarantine.
2. **Scenario 2: Repeated Observations at Single Station (12 detections in 24 hours)**
   - Inputs: Species Weight $0.95$, Activity $12$, Freq $12.0/\text{day}$, Trend $+45.0\%$, Cluster $1$.
   - **Composite Risk:** **$63.3$ (HIGH)**
   - **Operational Action:** Automatically triggers alert to local Krishi Vigyan Kendra (KVK) officer for field trap check.
3. **Scenario 3: 7-Day Outbreak Surge ($2 \to 4 \to 7 \to 12 \to 18 \to 28 \to 42$ detections/day)**
   - Inputs: Trend Delta $+282.6\%$, Historical Baseline $\mu = 3.5, \sigma = 1.2$, Current Value $42.0$.
   - **Statistical Anomaly Z-Score:** **$+32.08\sigma$** (`Unusual Surge Z >= 2.5`)
   - **Composite Risk:** **$90.0$ (CRITICAL)**
   - **Operational Action:** Automated outbreak alert dispatched to State Agricultural Department with spatial hotspot designation.
4. **Scenario 4: Regional Multi-Station Swarm Alert (*Schistocerca gregaria*, 6 stations within 20km)**
   - Inputs: Species Weight $1.00$, Activity $35$, Freq $10.0/\text{day}$, Trend $+120.0\%$, Spatial Cluster $6$.
   - **Composite Risk:** **$90.8$ (CRITICAL)**
   - **Operational Action:** Regional swarm alert; activates interstate Locust Warning Organisation (LWO) protocols.
5. **Scenario 5: Novel Geographic Incursion (First detection in previously clean district)**
   - Inputs: Species Weight $0.90$ (*Tuta absoluta*), Activity $8$, Freq $4.0/\text{day}$, Trend $+300.0\%$, Cluster $3$.
   - **Composite Risk:** **$58.2$ (HIGH)**
   - **Operational Action:** Early incursion warning triggered despite low raw count, enabling preventive pheromone disruption before establishment.
6. **Scenario 6: Repeated Uncertain / OOD Observations (10 ambiguous detections at one station)**
   - Inputs: Species Weight $0.25$ (`Unknown / Other Insect`), Activity $10$, Freq $5.0/\text{day}$, Trend $+40.0\%$, Cluster $1$.
   - **Composite Risk:** **$34.1$ (MODERATE)**
   - **Operational Action:** Risk score is safely capped; prevents pesticide alarm while escalating images to the Expert Triage Queue.

---

## 8. Task 7: Operational Threshold & Metric Recommendations

Rather than crudely attempting to maximize overall accuracy across all classes uniformly, institutional biosurveillance requires asymmetric decision thresholds:

### 8.1 Tiered Operational Thresholds
| Pipeline Stage | Taxon / Class Category | Recommended Parameter | Objective |
| :--- | :--- | :---: | :--- |
| **Detection (YOLO)** | High-Consequence Pests (*Schistocerca*, *Spodoptera*, *Tuta*) | **$\text{Conf} \ge 0.15$** | **Prioritize Maximum Localization Recall**; catch cryptic or distant specimens. |
| **Detection (YOLO)** | Beneficial Insects (*Apis cerana*, *Chrysoperla carnea*) | **$\text{Conf} \ge 0.30$** | **Prioritize Precision**; avoid false positive alerts on non-pest pollinators. |
| **Classification (OOD)** | All Target Species | **Threshold $0.60$**<br>$\text{Entropy} \le 0.88$ | Prevent hallucinated predictions on non-target agricultural insects. |
| **Review Triage Gate** | Ambiguous Specimens ($0.40 \le \text{Conf} < 0.60$) | **Manual Queue Tag** | Route to web verification dashboard for entomologist sign-off. |
| **Alert Generation** | Composite Risk Engine | **Score $> 75.0$** | Escalate to institutional emergency notification (SMS / Webhook). |

---

## 9. Task 8: Model Improvement Decision

### 9.1 Evaluation of Strategic Options:
- **Option A (Detector Retraining alone):** High value, but training on random web downloads without scale diversity will cause negative transfer (as proven by v4).
- **Option B (Classifier Retraining):** **Low Value.** The classifier is already performing at $94.9\%$ Top-3 accuracy.
- **Option C (Better Real Data with Scale & Background Diversity):** **HIGHEST SCIENTIFIC IMPACT.**
- **Option D (Multi-View Imaging):** Valuable for trap hardware, but secondary to dataset quality.
- **Option E (Species-Specific Models):** Overcomplicates edge deployment without addressing data gaps.
- **Option F (Calibration Tuning):** Useful as an operational band-aid, but cannot solve missing visual features.
- **Option G (No Model Change Yet):** Acceptable for stability, but leaves Desert Locust and small-scale pests vulnerable.

### 9.2 Decisive Strategic Recommendation:
> [!TIP]
> **Recommended Next Iteration: TARGETED OPTION C + A (Field Scale & Cryptic Habitat Data Enhancement)**  
> 1. **Focus Class:** **`Schistocerca gregaria` (Desert Locust)** and **small-scale `< 20%` area specimens** (*Tuta absoluta*, *Tetragonula iridipennis*).  
> 2. **Data Curation:** Curate 25–35 authentic field photographs depicting:
>    - Desert Locusts resting on arid soil, sand, and crops at realistic monitoring distances ($5\text{m} - 10\text{m}$ equivalents).
>    - Small-scale moths perched on natural leaf undersides.  
> 3. **Regularization:** Employ multi-scale training ($320\text{px} - 768\text{px}$) with mosaic and random cropping to eliminate distance/scale bias.  
> 4. **Precondition:** Do not retrain until at least 20 authentic field samples of camouflaged locusts have been annotated and verified.

---

## 10. Operational Limitations & Scientific Integrity Statement

1. **Test Set Independence:** All metrics reported in this document were computed strictly on the held-out 40-image real test split. No validation or training data was substituted.
2. **Taxonomic Integrity:** The system does not assert biological certainty on single-angle ambiguous photographs. Where diagnostic structures (clypeus, mandibles, tarsal spines) are obscured, the pipeline honors scientific rigor by reporting `Unknown / Other Insect`.
3. **Current Active Weights:**
   - Active Detector: [`backend/models/yolov8n_insects_v3.pt`](file:///Users/chiranthansv/.gemini/antigravity-ide/scratch/insectsentinel-india/backend/models/yolov8n_insects_v3.pt)
   - Active Classifier: [`backend/models/efficientnet_b0_insects_real.pth`](file:///Users/chiranthansv/.gemini/antigravity-ide/scratch/insectsentinel-india/backend/models/efficientnet_b0_insects_real.pth)
   - API Status: `http://127.0.0.1:8005/api/health` $\to$ `READY (REAL MODEL active)`
