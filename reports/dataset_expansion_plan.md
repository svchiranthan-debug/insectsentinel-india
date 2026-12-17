# InsectSentinel India: Dataset Expansion & Strategic Curation Plan
## Academic Research Framework for Expanding the Indian Insect Surveillance Dataset

**Document Version:** 4.0  
**Status:** Approved Research Strategy  
**Lead Architecture:** InsectSentinel India Curation Working Group  

---

## 1. Current Dataset Limitations
The Phase 3 curated dataset consists of **276 images across 102 unique observation sessions**, partitioned into:
- **India Field Partition:** 153 images (50 sessions)
- **Global Reference Partition:** 99 images (40 sessions)
- **Out-of-Distribution (OOD) Partition:** 24 images (12 sessions)

While this dataset established zero-leakage session quarantine and enabled real training for YOLOv8n and deep classifiers, several key limitations exist:
1. **Sample Density:** Averaging 21–28 images per species is sufficient for initial proof-of-concept convergence, but insufficient for robust generalization across extreme environmental variances.
2. **Backdrop Heterogeneity:** While synthetic background textures simulate leaf canopy, soil, and sticky trap backgrounds, real Indian field stations face dynamic weather elements, wet foliage specularities, and debris accumulation.
3. **Macro Scale Disparities:** Bounding boxes currently average 5–15% of frame dimensions. Real field sensors encounter tiny planthoppers ($< 3.5\text{ mm}$, occupying $< 0.8\%$ of a 12MP frame) and large locusts ($> 55\text{ mm}$, occupying $> 35\%$).

---

## 2. Species-Wise Sample Deficits & Priority Targets
An analysis of class distribution in `data/dataset_manifest_phase3.json` reveals the following deficits:

| Monitored Species | Current Images | Target Deficit | Current Bounding Box Precision Status | Priority Action |
|---|---|---|---|---|
| *Tuta absoluta* (Tomato Pinworm) | 21 | **+60 images** | Bounding box coordinates often obscure tail margins on curled leaves | High priority; solanaceous crop pest in Karnataka & Maharashtra |
| *Nilaparvata lugens* (Brown Planthopper) | 25 | **+75 images** | Extremely small aspect ratio; prone to detector false negatives | Urgent; major pest in delta paddy fields (Telangana, TN) |
| *Bactrocera dorsalis* (Fruit Fly) | 22 | **+50 images** | High lateral occlusion on spherical mango/guava fruit surfaces | Medium priority; horticultural pest |
| *Schistocerca gregaria* (Desert Locust) | 22 | **+40 images** | Strong dorsal visibility, but lacking crowded swarm overlap imagery | High priority; transboundary threat across Rajasthan/Gujarat |
| *Tetragonula iridipennis* (Stingless Bee) | 25 | **+50 images** | Minute size ($3–4\text{ mm}$); requires high-contrast entrance tube photos | Critical beneficial baseline |
| *Chrysoperla carnea* (Green Lacewing) | 28 | **+30 images** | Delicate lace-wing venation requires macro focal calibration | Beneficial predator baseline |

---

## 3. Bounding-Box Annotation Precision Analysis
- Current annotations in `data/labels/` use normalized YOLO coordinates ($x_c, y_c, w, h$).
- **Deficit Identified:** Bounding boxes for active fliers (*Apis cerana*, *Vespa velutina*) occasionally include extended motion blur trails.
- **Remediation:** Tighten bounding box envelopes strictly to the chitin exoskeleton boundary, excluding translucent wing blur trails to prevent anchor box aspect distortion during YOLO training.

---

## 4. Presentation Viewpoint Imbalances
Current viewpoint representation across 276 curated images:
- **Top (Dorsal):** 47 images (17.0%)
- **Rear (Caudal):** 46 images (16.7%)
- **Left Lateral:** 41 images (14.9%)
- **Diagonal (45°):** 41 images (14.9%)
- **Front (Cephalic):** 36 images (13.0%)
- **Bottom (Ventral):** 33 images (12.0%)
- **Right Lateral:** 32 images (11.6%)

**Underrepresented Viewpoints:**
- **Bottom (Ventral):** Only 12.0% representation. Insects resting underneath trap ceilings or foliage undersides exhibit ventral sternites that are heavily shadowed.
- **Right Lateral:** Only 11.6% representation.
- **Remediation:** In upcoming collection sweeps, prioritize inverted camera angles and lateral camera mounts at hive entrances and foliage underside brackets.

---

## 5. Agro-Climatic Lighting and Background Deficits
The following field conditions are currently underrepresented:
1. **Tropical Monsoon Overcast:** Low ambient illumination with diffuse grey skies (diffuse lighting reduces specular reflection but decreases edge contrast).
2. **Midday Cuticle Specularity:** Direct overhead solar radiation creating high-intensity white specular highlights on glossy hornet and beetle elytra.
3. **Dew & Raindrop Occlusion:** Water droplets on camera lenses or sticky trap sheets acting as optical lenses, distorting localized bounding box features.
4. **Soil Dust Coating:** Fine red laterite soil dust deposited on wings and dorsal plates in semi-arid zones (e.g., Kolar, Warangal).

---

## 6. Indian Geographic Regions Requiring Enhanced Sampling
Current stations represent Karnataka, Maharashtra, Telangana, and Tamil Nadu. The following critical agro-ecological zones require targeted expansion:
- **Western Indo-Gangetic Plains (Punjab & Haryana):** Rice-wheat cropping system (*Nilaparvata lugens*, *Helicoverpa armigera*).
- **Arid Western Corridor (Rajasthan & Gujarat):** Locust transit corridors (*Schistocerca gregaria*).
- **Eastern Coastal Delta (Andhra Pradesh & Odisha):** Intensive chili, cotton, and paddy pest complexes.
- **North-Eastern Sub-Himalayan Apiaries (Assam & Meghalaya):** Natural habitat of *Apis cerana* and endemic hornets.

---

## 7. Confusion Matrix Diagnostic: Inter-Class Taxonomic Overlaps
Phase 3 empirical classification revealed three recurring confusion clusters:
1. **Cluster 1: *Tuta absoluta* vs *Spodoptera frugiperda* (Early Instars/Damaged Moths)**
   - Both are nocturnal lepidopteran pests with mottled brown forewings.
   - *Diagnostic Key Needed:* Clear dorsal views of labial palps and antenna length relative to body length.
2. **Cluster 2: *Helicoverpa armigera* vs *Spodoptera frugiperda***
   - Field trap specimens often lose wing scales, reducing distinctive reniform spot patterns.
   - *Diagnostic Key Needed:* Hindwing margin dark band inspection.
3. **Cluster 3: *Apis cerana* vs Hoverfly Mimics (*Syrphidae*)**
   - Color similarity (yellow/black abdominal bands) causes false acceptance at $\tau < 0.50$.
   - *Diagnostic Key Needed:* Single pair of wings (Diptera) vs two pairs of hooked wings (Hymenoptera).

---

## 8. Legally Usable Public Datasets for Future Integration
The following publicly available academic datasets comply with licensing requirements for non-commercial educational and academic research:

| Dataset Name | Academic Citation & Source | Target Species Covered | License Type | Integration Protocol |
|---|---|---|---|---|
| **IP102 Benchmark** | Wu et al., CVPR 2019 (*Large-Scale Benchmark Dataset for Insect Pest Recognition*) | *Tuta absoluta*, *Spodoptera frugiperda*, *Helicoverpa armigera*, *Nilaparvata lugens* | CC-BY 4.0 | Extract bounding box subsets, normalize to YOLO format, add `source="IP102"` |
| **Pest24 Dataset** | Wang et al., *Computers & Electronics in Agriculture* 2020 | *Helicoverpa*, *Spodoptera*, *Bactrocera* | Academic Research License | Parse XML Pascal VOC annotations, convert to YOLO format |
| **iNaturalist India Research-Grade** | GBIF / iNaturalist Community (API via `pygbif`) | *Apis cerana*, *Vespa velutina*, *Schistocerca gregaria* | CC-BY 4.0 / CC0 | Download research-grade specimens geocoded within India bounds; annotate with expert review |
| **CropPest-1M** | Agricultural Vision Consortium 2022 | Polyphagous pests on solanaceous and brassica crops | CC-BY-NC 4.0 | Filter for Indian invasive classes |
| **Insect-1M** | Ecological Arthropod Benchmark 2023 | Non-target beneficials and OOD arthropods | CC0 Public Domain | Use exclusively as negative class evaluation partition |

---

## 9. License and Attribution Requirements
All integrated dataset manifests must enforce metadata fields compliant with Open Science standards:
- `source`: Formal academic publication citation or DOI.
- `license`: Explicit legal license identifier (e.g., `CC-BY 4.0`, `CC0`, `Academic Non-Commercial`).
- `attribution`: Author credit string displayed in the data explorer.
- `curation_date`: Timestamp of ingestion and validation.

---

## 10. Data Partitioning & Leakage Prevention Rules
To ensure scientific integrity:
1. **Partition 1 (Global Reference):** Standard laboratory and international reference imagery.
2. **Partition 2 (India Field):** Native Indian field captures.
3. **Partition 3 (Out-of-Distribution):** Verified non-target species.
4. **Mandatory Leakage Quarantine:** Grouped strictly by `session_id`. No burst captures, multi-camera synchronized frames, or repeated sweeps of the same physical specimen may ever bridge the train/val/test boundary.
