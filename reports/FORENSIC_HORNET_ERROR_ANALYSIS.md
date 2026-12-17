# Forensic Error Analysis: User Hornet Specimen Failure in YOLOv8n-v3

**Target Image:** `scratch/hornet_user_specimen.png`  
**Evaluation Target:** YOLOv8n-v3 Detector (`backend/models/yolov8n_insects_v3.pt`)  
**Investigated Taxa:** *Vespa velutina* (Asian Hornet) vs. *Bactrocera dorsalis* (Oriental Fruit Fly)  
**Date:** September 10, 2026  

---

## 1. Executive Summary & Core Finding

In YOLOv8n-v3, the user specimen photograph [`scratch/hornet_user_specimen.png`](file:///Users/chiranthansv/.gemini/antigravity-ide/scratch/insectsentinel-india/scratch/hornet_user_specimen.png) is localized with a tight, accurate bounding box, but the detector assigns **87.31% confidence to *Bactrocera dorsalis***, while **suppressing *Vespa velutina* to a secondary proposal of 7.85%**.

This forensic investigation reveals the root cause:
1. **Severe Training Domain Asymmetry for *Vespa velutina*:** Out of 38 *Vespa velutina* training images, **32 images (84.2%) depict live hornets in nature with wings folded longitudinally along their bodies**. Only **1 single training image** (`real_train_0218.jpg`) depicts a dorsal pinned specimen with horizontally spread wings on a light background.
2. **Morphological Convergence with *Bactrocera dorsalis*:** True flies (Diptera: Tephritidae) cannot fold their wings longitudinally; they consistently display outspread clear wings with dark costal veins. Multiple *Bactrocera dorsalis* training images (`real_train_0071`, `real_train_0075`, `real_train_0085`) depict fruit flies in dorsal perspective with wide outspread wings on light/neutral surfaces.
3. **Receptive Field Silhouette Matching:** At 640×640 resolution, YOLOv8n's downsampled feature maps respond to the macroscopic gestalt: a dark thoracic scutum flanked by lateral transparent wings with dark leading margins on a pale flat background. In the learned weight space, this specific visual pattern is strongly correlated with *Bactrocera dorsalis*, not *Vespa velutina*.
4. **Hierarchical Pipeline Discrepancy:** Downstream, the high-resolution crop classifier (`EfficientNet-B0`), which examines fine anatomical structures (head geometry, ocelli, curved antennae, abdominal segmentation), correctly ranks *Vespa velutina* as top-1 (40.93%) over *Bactrocera dorsalis* (26.34%). However, because the probability is split and sub-threshold (< 60.0%), the OOD gate safely routes the specimen to `Unknown / Other Insect`.

---

## 2. YOLOv8n-v3 Proposals & Confidence Breakdown

### 2.1 Multi-Threshold Proposal Audit
Inference was executed on `scratch/hornet_user_specimen.png` across four standard confidence thresholds:

| Confidence Threshold | Number of Proposals | Detected Class | Confidence | Bounding Box [x1, y1, x2, y2] |
| :---: | :---: | :--- | :---: | :---: |
| **$\ge 0.25$** | 1 | *Bactrocera dorsalis* | **87.31%** | [137.31, 17.63, 656.43, 388.89] |
| **$\ge 0.10$** | 1 | *Bactrocera dorsalis* | **87.31%** | [137.31, 17.63, 656.43, 388.89] |
| **$\ge 0.05$** | 2 | 1. *Bactrocera dorsalis*<br>2. *Vespa velutina* | **87.31%**<br>**7.85%** | [137.31, 17.63, 656.43, 388.89]<br>[139.82, 38.51, 641.42, 390.58] |
| **$\ge 0.01$** | 4 | 1. *Bactrocera dorsalis*<br>2. *Vespa velutina*<br>3. *Vespa velutina*<br>4. *Apis cerana* | **87.31%**<br>**7.85%**<br>**2.57%**<br>**2.21%** | [137.31, 17.63, 656.43, 388.89]<br>[139.82, 38.51, 641.42, 390.58]<br>[282.03, 57.33, 543.96, 336.54]<br>[140.35, 33.94, 648.39, 389.89] |

### 2.2 Appearance of *Vespa velutina* as Lower-Ranked Proposal
- **Yes, *Vespa velutina* does appear.**
- In the raw detector prediction tensor, *Vespa velutina* is the **#2 ranked class** across all 10 candidate species.
- The *Vespa velutina* proposal at 7.85% confidence shares an IoU overlap of **$0.94$** with the *Bactrocera dorsalis* proposal, proving they represent the exact same spatial object anchor.
- Under standard Non-Maximum Suppression (NMS IoU threshold 0.70) and operational confidence thresholds ($\ge 0.25$), the dominant 87.31% *Bactrocera* candidate suppresses *Vespa velutina*.

### 2.3 Peak Confidence Across All 10 Taxa (Raw Proposals $\ge 0.001$)
1. **Bactrocera dorsalis:** 87.31% (Box: [137.3, 17.6, 656.4, 388.9])
2. **Vespa velutina:** 7.85% (Box: [139.8, 38.5, 641.4, 390.6])
3. **Apis cerana:** 2.21% (Box: [140.4, 33.9, 648.4, 389.9])
4. **Nilaparvata lugens:** 0.62% (edge proposal)
5. **Tuta absoluta:** 0.58% (edge proposal)
6. **Tetragonula iridipennis:** 0.44% (edge proposal)
7. **Schistocerca gregaria:** 0.20% (edge proposal)
8. **Spodoptera frugiperda:** 0.18% (edge proposal)
9. **Chrysoperla carnea:** 0.15% (edge proposal)
10. **Helicoverpa armigera:** 0.12% (edge proposal)

---

## 3. Visual Embedding & Similarity Analysis

Visual feature representations were computed using an ImageNet-pretrained ResNet-50 deep embedding extractor ($2048$-dimensional feature vectors) across all 323 images in `data/real_detector/` compared to `scratch/hornet_user_specimen.png`.

### 3.1 Most Similar *Vespa velutina* Images in Dataset
| Rank | Filename | Split | Cosine Similarity | Source / Collection | Annotation Bounding Box |
| :---: | :--- | :---: | :---: | :--- | :---: |
| 1 | `real_train_0218.jpg` | Train | **0.7539** | Muséum de Toulouse (Didier Descouens, Pinned Dorsal, White BG) | [0.500, 0.534, 0.900, 0.689] |
| 2 | `real_train_0219.jpg` | Train | **0.7047** | Muséum de Toulouse (Didier Descouens, Pinned Ventral, White BG) | [0.500, 0.521, 0.900, 0.661] |
| 3 | `real_train_0221.jpg` | Train | **0.6969** | Muséum de Toulouse (Didier Descouens, Pinned Lateral, White BG) | [0.500, 0.742, 0.905, 0.380] |
| 4 | `real_train_0171.jpg` | Train | **0.6838** | Vespa-Watch Collection (Neutral Board Macro) | [0.457, 0.510, 0.586, 0.725] |
| 5 | `real_train_0230.jpg` | Train | **0.6634** | iNaturalist Field Macro on Pale Concrete | [0.472, 0.589, 0.836, 0.715] |

### 3.2 Most Similar *Bactrocera dorsalis* Images in Dataset
| Rank | Filename | Split | Cosine Similarity | Source / Collection | Annotation Bounding Box |
| :---: | :--- | :---: | :---: | :--- | :---: |
| 1 | `real_test_0014.jpg` | Test | **0.6612** | iNaturalist Macro on Pale Surface, Spread Clear Wings | [0.515, 0.574, 0.797, 0.728] |
| 2 | `real_train_0071.jpg` | Train | **0.6456** | iNaturalist Macro on Beige Surface, Splayed Clear Wings | [0.500, 0.569, 0.487, 0.383] |
| 3 | `real_train_0069.jpg` | Train | **0.6344** | iNaturalist Macro with Prominent Costal Wing Vein | [0.566, 0.500, 0.518, 0.950] |
| 4 | `real_train_0078.jpg` | Train | **0.6143** | iNaturalist Macro on Pale Foliage | [0.458, 0.557, 0.220, 0.253] |
| 5 | `real_train_0066.jpg` | Train | **0.6019** | Wikimedia Commons Macro, Distinct Black Thoracic Scutum | [0.499, 0.449, 0.809, 0.738] |

### 3.3 Key Insight from Similarity Analysis
- In purely visual feature space, the user specimen is **closest to `real_train_0218.jpg` (similarity 0.7539)**, the museum pinned dorsal specimen.
- However, while `real_train_0218.jpg` is in the training set, it is the **only single pinned dorsal instance** in the *Vespa* class.
- By contrast, *Bactrocera dorsalis* has numerous images (`real_train_0071`, `real_train_0075`, `real_train_0076`, `real_train_0080`, `real_train_0085`) displaying the exact same combination of a pale flat background, wide horizontal aspect ratio ($W/H \ge 1.0$), and outspread wings with costal margins.

---

## 4. Multi-Factor Comparative Morphological Audit

| Analytical Factor | User Specimen (`scratch/hornet_user_specimen.png`) | *Vespa velutina* Detector Training Domain (38 images) | *Bactrocera dorsalis* Detector Training Domain (22 images) |
| :--- | :--- | :--- | :--- |
| **Background** | Light beige/off-white flat plane with lateral black letterbox bands ($x \in [71, 704]$ active). | **32/38 (84.2%)** natural vegetation/bark/dark foliage; only 6 light/neutral background instances. | **5/22 (22.7%)** pale surfaces (paper, traps, walls, studio white). |
| **Pose & Orientation** | Pure planar dorsal view; vertical body axis along columns 320–330. | Predominantly oblique, lateral, or rear angles; almost never resting flat in planar dorsal alignment. | Frequently photographed resting flat on leaves or flat surfaces in planar dorsal view. |
| **Wing Configuration** | **Wings fully outspread horizontally to sides** ($W/H \approx 1.40$), exposing transparent membranes with dark costal veins. | **Folded longitudinally along abdomen.** (Vespidae fold wings lengthwise when perched; only 1 pinned instance has spread wings). | **Permanently outstretched/splayed laterally.** (Diptera cannot fold wings; always held out from body). |
| **Specimen State** | Dead, dried, or curated pinned specimen placed on a flat surface. | Live, active, foraging hornets gripping surfaces or flying. | Live flies resting on surfaces or macro studio specimens. |
| **Aspect Ratio & Box Area** | Aspect ratio $W/H = 1.40$; relative insect area $\approx 44.9\%$. | Bounding box average area: **42.1%**; average $W = 61.7\%$, $H = 59.2\%$. Narrower when wings folded. | Bounding box average area: **49.0%**; average $W = 68.8\%$, $H = 65.7\%$. Wider due to permanent wing splay. |
| **Thoracic & Costal Pattern** | Broad black thoracic scutum flanked by clear wings with dark brown anterior costal veins. | Black thorax with orange head/legs; wings folded so costal veins lie along dorsal midline. | **Black thoracic scutum with clear wings and distinct dark anterior costal stripes.** |

---

## 5. Audit of All *Vespa velutina* Detector Annotations

An audit of all 46 *Vespa velutina* entries in `data/real_detector/dataset_manifest_v3.json` confirms:
- **Total Images:** 46 (38 Train, 4 Val, 4 Test)
- **Museum / Pinned Specimen Images:** Exactly 4 images (all in Train):
  - `real_train_0218.jpg`: Muséum de Toulouse, pinned dorsal view, pure white background (`[0.4998, 0.5337, 0.8999, 0.6886]`)
  - `real_train_0219.jpg`: Muséum de Toulouse, pinned ventral view, pure white background (`[0.4998, 0.5205, 0.8999, 0.6606]`)
  - `real_train_0220.jpg`: Muséum de Toulouse, pinned dorsal view, dark textured background (`[0.4309, 0.4372, 0.5973, 0.4400]`)
  - `real_train_0221.jpg`: Muséum de Toulouse, pinned lateral view, pure white background (`[0.4998, 0.7424, 0.9045, 0.3799]`)
- **Dorsal Spread-Wing on Light Background:** Exactly **1 image** (`real_train_0218.jpg`).
- **Conclusion on Class Diversity:** The *Vespa velutina* class in the detector dataset **lacks sufficient diversity** in specimen preparation state. A single pinned sample out of 243 total training instances ($0.41\%$) is insufficient for a convolutional anchor head to overcome the strong geometric prior that a wide, splayed-wing silhouette on a pale background belongs to the fruit fly class.

---

## 6. Verification of Dataset Isolation & Non-Contamination

- **SHA-256 Hash of User Specimen:** `31a8af447689c5b7f60b8f506a74537dc126b0ab9cc9630a1f9a5ee90f4dfb70`
- **Hash Collisions in Dataset:** **0 matches** across all 323 train, validation, and test images.
- **Derivative Crop Search:** No cropped or scaled version of `scratch/hornet_user_specimen.png` exists anywhere in `data/real_detector/` or the training pipeline.
- **Specimen Isolation:** **VERIFIED (100% genuine held-out user specimen).**

---

## 7. Entomological & Taxonomic Identity Assessment

> [!IMPORTANT]
> **Scientific Identification Constraint:**  
> The specimen in `scratch/hornet_user_specimen.png` cannot be definitively established as *Vespa velutina* solely from this photograph.

### Entomological Reasons:
1. **Genus-Level Certainty:** The specimen is unequivocally a vespine hornet belonging to the genus *Vespa* (Hymenoptera: Vespidae), as evidenced by the broad vertex behind the compound eyes, sessile metasoma, and robust thoracic architecture.
2. **Species-Level Ambiguity:** India is home to at least 7 *Vespa* species (*Vespa velutina*, *Vespa tropica*, *Vespa affinis*, *Vespa basalis*, *Vespa mandarinia*, *Vespa orientalis*, *Vespa soror*).
3. **Obscured Diagnostic Morphologies:**
   - The diagnostic bright yellow/orange distal leg segments (tarsi) of *Vespa velutina nigrithorax* are partially curled or obscured beneath the body.
   - The clypeus (facial plate), mandibular tooth arrangement, and vertex ocellar triangle—the definitive morphological keys used in dichotomous keys by entomologists—are invisible in this planar dorsal photograph.
   - Multiple color morphs of *Vespa crabro* and *Vespa simillima* display similar dorsal abdominal banding under non-calibrated white-balance conditions.
4. **Appropriate Pipeline Behavior:** When an AI biosurveillance system is presented with an ambiguous photograph of a dead specimen lacking clear diagnostic features, routing it to `Unknown / Other Insect` via the OOD safety gate is the scientifically correct response, rather than asserting false taxonomic certainty.

---

## 8. Synthesis: What is Working vs. What is Failing

### What is Working:
1. **Spatial Localization:** YOLOv8n-v3 localizes the insect with high geometric precision inside bounding box `[137.31, 17.63, 656.43, 388.89]`, ignoring the black letterboxing.
2. **Proposal Detection:** *Vespa velutina* is actively recognized as a valid candidate (#2 ranked class across all 10 taxa, peaking at 7.85% confidence).
3. **Downstream Fine-Grained Perception:** EfficientNet-B0 correctly ranks *Vespa velutina* top-1 on the extracted crop (40.93%), demonstrating that fine taxonomic features favor the hornet over the fly.
4. **OOD Safety Shield:** The OOD gate prevents false agricultural or biosecurity alarms by safely rejecting the specimen (calibrated confidence 43.0% < 60.0% threshold).

### What is Failing:
1. **Detector-Level Class Disambiguation:** YOLOv8n-v3 gives an overwhelming 87.31% confidence to *Bactrocera dorsalis* on the full image frame.
2. **NMS Suppression:** Because *Bactrocera dorsalis* confidence is so high (87.31%) and its IoU overlap with *Vespa velutina* is 0.94, standard NMS completely deletes the *Vespa velutina* proposal before downstream processing.

---

## 9. Justification & Recommendations for Potential Future Iteration

### Is Another Training Iteration Justified?
- **Conditionally Justified.**
- **If the platform is intended strictly for automated field monitoring (smart traps, pheromone stations, bait traps):** Another iteration is **NOT required**, because wild foraging hornets enter traps alive with folded wings, and the detector already detects authentic field hornets at 69.6%–87.6% confidence and the pipeline accepts them at 90.1% (`real_test_0031.jpg`).
- **If the platform must support citizen science, biosecurity submissions, and dead pinned/carded specimen triage:** Another detector iteration is **JUSTIFIED** to expand the detector's domain coverage to dead/pinned specimens with outspread wings.

### Exact Recommended Dataset Changes (If Iteration is Authorized):
1. **Curate 6–8 Authentic Pinned/Dorsal *Vespa velutina* Photographs:**
   - Source from verified entomological museum digitization projects (Muséum National d'Histoire Naturelle Paris, Natural History Museum London, or iNaturalist research-grade pinned specimens under CC licenses).
   - Ensure planar dorsal views with horizontally spread wings on white/beige card surfaces.
2. **Annotation Quality:**
   - Apply GrabCut segmentation to tightly enclose the splayed wings and antennae.
3. **Preserve Split Independence:**
   - Add these images strictly to the training split (`data/real_detector/images/train/`).
   - Leave the 40-image held-out test split untouched to maintain benchmark integrity.
4. **Data Augmentations:**
   - Incorporate `mosaic` and `mixup` on pinned samples to prevent background color (white/paper) from acting as a shortcut feature for Diptera.
