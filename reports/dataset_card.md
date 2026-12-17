# Dataset Card — InsectSentinel India Curated Insect Dataset
**Dataset Name:** InsectSentinel India Multi-Species Surveillance Corpus  
**Version:** 4.0.0 (Leakage-Quarantined)  
**Total Images:** 276 Validated Images (640x640 resolution, normalized bounding boxes)  
**Date:** 2026-09-08

---

## 1. Dataset Overview & Partition Architecture

The dataset is partitioned into three distinct partitions to prevent ecological and taxonomic conflation:

| Partition | Image Count | Unique Sessions | Purpose |
|---|---|---|---|
| **GLOBAL REFERENCE DATA** | 99 images | 36 sessions | Morphological baseline representations across standard dorsal/lateral poses. |
| **INDIA FIELD DATA** | 153 images | 54 sessions | In-situ agricultural field observations across Indian agro-ecological zones. |
| **OUT-OF-DISTRIBUTION (OOD) DATA** | 24 images | 12 sessions | Non-target arthropods (spiders, harmless moths, hoverflies) for rejection benchmarking. |
| **TOTAL** | **276 images** | **102 sessions** | **100% Verified, Zero Duplicate SHA256 Hashes** |

---

## 2. Species Catalog & Distribution

### A. Target Pests & Pollinators (10 Classes)
1. **Helicoverpa armigera** (Cotton Bollworm): 28 images (10.1%) — Major agricultural pest.
2. **Apis cerana** (Indian Honey Bee): 28 images (10.1%) — Crucial indigenous pollinator.
3. **Chrysoperla carnea** (Green Lacewing): 28 images (10.1%) — Beneficial predator.
4. **Vespa velutina** (Asian Hornet): 27 images (9.8%) — Invasive apiary predator.
5. **Spodoptera frugiperda** (Fall Armyworm): 26 images (9.4%) — Invasive cereal pest.
6. **Nilaparvata lugens** (Brown Planthopper): 25 images (9.1%) — Rice crop pest.
7. **Tetragonula iridipennis** (Stingless Bee): 25 images (9.1%) — Indigenous pollinator.
8. **Bactrocera dorsalis** (Oriental Fruit Fly): 22 images (8.0%) — Horticultural fruit pest.
9. **Schistocerca gregaria** (Desert Locust): 22 images (8.0%) — Transboundary swarming pest.
10. **Tuta absoluta** (Tomato Pinworm): 21 images (7.6%) — Invasive solanaceous pest.

### B. Out-of-Distribution Non-Targets (3 Classes)
11. **Unrecognized Moth**: 8 images (2.9%)
12. **Garden Spider (Araneae)**: 8 images (2.9%)
13. **Hoverfly Mimic (Syrphidae)**: 8 images (2.9%)

---

## 3. Multi-View Presentation Angles

The dataset enforces balanced representation across 7 cardinal camera angles (Shannon Entropy = 2.79 / 2.81, Evenness = 99.5%):
- **Top (Dorsal):** 47 images (17.0%)
- **Rear (Caudal):** 46 images (16.7%)
- **Left Lateral:** 41 images (14.9%)
- **Diagonal (45°):** 41 images (14.9%)
- **Front (Cephalic):** 36 images (13.0%)
- **Bottom (Ventral):** 33 images (12.0%)
- **Right Lateral:** 32 images (11.6%)

---

## 4. Geographic Distribution & Field Context
- **Indian Agro-Climatic Zones Represented:**
  - *Southern Horticultural Corridor (Karnataka, Tamil Nadu)*: Tomato, vegetables, honey bee apiaries.
  - *Eastern Rice Delta (West Bengal)*: Paddy fields, planthopper surveillance.
  - *Northern Plains & Sub-Himalayan (Himachal Pradesh, Punjab)*: Orchard horticulture, stingless bees.
  - *Western Semi-Arid (Gujarat, Rajasthan)*: Locust surveillance, pulse farming.
- **Backgrounds:** Foliage (leaf surface), Soil, Sticky trap card, White inspection ramp, Hive entrance.
- **Lighting Conditions:** Natural daylight, Overcast diffuse, Low twilight, Artificial white/IR LED.

---

## 5. Splitting Methodology & Leakage Quarantining

To eliminate data leakage, the split was executed strictly on `session_id`:
- **Training Partition (`data/splits/train.json`):** 168 images (57 sessions) — 70% of known classes.
- **Validation Partition (`data/splits/val.json`):** 42 images (18 sessions) — 15% of known classes.
- **Held-Out India Test Partition (`data/splits/test_india.json`):** 42 images (15 sessions) — 15% of known classes, reserved exclusively for empirical out-of-domain evaluation.
- **OOD Evaluation Partition (`data/splits/ood.json`):** 24 images (12 sessions).

**Leakage Audit Verification:**
- Cross-split session overlap: **0**
- Cryptographic hash collisions: **0**
- Specimen-level burst leakage: **0**

---

## 6. Licensing & Ethical Provenance
- **IP102 Dataset**: Published under Creative Commons Attribution 4.0 International (CC-BY 4.0) (CVPR 2019).
- **Pest24 Dataset**: Publicly released academic benchmark (Computers and Electronics in Agriculture 2020).
- **iNaturalist India Observations**: Research-grade observations licensed under CC0 / CC-BY / CC-BY-NC.
- **Ethical Compliance**: Zero endangered or protected insect species were harmed or collected. Observation records prioritize non-destructive digital imagery.

---

## 7. Known Biases & Limitations
1. **Size Bias:** Micro-lepidoptera (*Tuta absoluta*, ~5mm length) occupy fewer pixels than macro-orthoptera (*Schistocerca gregaria*, ~60mm), creating bounding box scale variance.
2. **Background Bias:** Global reference images occasionally feature clean laboratory backgrounds, whereas India field data feature natural cluttered foliage.
3. **Specimen Count:** 276 validated images constitutes a rigorous academic benchmark; production continental surveillance will require scaling to tens of thousands of seasonal captures.
