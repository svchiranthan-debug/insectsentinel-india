# INSECTSENTINEL INDIA — FINAL UX, INFORMATION ARCHITECTURE & FUNCTIONALITY AUDIT

## 1. Navigation & Routing Matrix

| Primary / Tool Route | URL Hash | Operational Scope | Unique Purpose |
| :--- | :--- | :--- | :--- |
| **Overview** | `#/overview` / `#/dashboard` | Operational (Primary Nav #1) | High-level situational awareness (Compact 5-KPI strip, 72% dominant satellite map, 28% active signals, 14-day trend, recent observations). |
| **Live Map** | `#/map` | Operational (Primary Nav #2) | Geospatial surveillance radar (Esri World Imagery satellite default, layer toggles, geographic search, in-context observation/station/hotspot drawers). |
| **Observations** | `#/observations` | Operational (Primary Nav #3) | Scientific observation ledger (search, category, risk, verification filter, direct RFC-4180 CSV export, observation evidence inspection drawer). |
| **Alerts** | `#/alerts` | Operational (Primary Nav #4) | Potential early-warning investigation queue (priority, species, location, surge delta, detected at, status, ground scouting verification actions). |
| **Stations** | `#/stations` | Operational (Primary Nav #5) | Physical Host Proxy (`BLR-001`) vs 5 Field-Emulated Station telemetry and mini locator map. |
| **Analytics** | `#/analytics` | Operational (Primary Nav #6) | Unified analysis workspace with 5 integrated tabs (Activity & Risk, Species & Seasonality, Spatial Hotspots, Model Evaluation, Multi-View Research). |
| **Species Catalogue** | `#/species` | Research & Tools (Group: Research) | Agricultural taxa browse catalogue (search, category, family, risk filter) with progressive disclosure deep-dive species dossiers. |
| **AI Inference Lab** | `#/lab` | Research & Tools (Group: Research) | Interactive computer-vision pipeline testbed (upload image or select specimen, bounding box overlay, OOD rejection, direct ledger ingestion). |
| **Model Evaluation** | `#/model-perf` | Research & Tools (Group: Research) | Empirical ML benchmarks (YOLOv8 vs YOLOv11, EfficientNet vs ResNet vs MobileNet) with explicit "REAL EXPERIMENT" vs "NOT YET VALIDATED ON RASPBERRY PI" status. |
| **Multi-View Research** | `#/research` | Research & Tools (Group: Research) | Peer-reviewed experiment workspace (3-angle optical fusion vs single-view baseline, macro F1 comparison, geometric consistency). |
| **System Architecture** | `#/architecture` | Research & Tools (Group: System) | 10-stage end-to-end technical pipeline (Camera &rarr; Edge AI &rarr; Detection &rarr; Species &rarr; OOD &rarr; Obs &rarr; Analytics &rarr; Risk &rarr; Early Warning &rarr; Human Verification) with technical inspector. |
| **Edge Diagnostics** | `#/edge-diag` | Research & Tools (Group: System) | Detailed edge telemetry, CPU/RAM footprint, NVMe spool queue, and target hardware specifications (clearly distinguishing host proxy from RPi5/Hailo-8). |
| **Demo Mode** | `#/demo` | Research & Tools (Group: System) | Deterministic viva scenario testbed, activity spike simulation, and database reset controls. |

---

## 2. Duplicate Functionality Removed
- **Removed Duplicate Destinations from Research & Tools**:
  - Eliminated *Analytics*, *Data Explorer*, *Stations*, *Alerts*, and *Observations* from the secondary dropdown.
  - Research & Tools is now strictly reserved for non-duplicate research workspaces (*Species Catalogue*, *AI Inference Lab*, *Model Evaluation*, *Multi-View Research*) and system tools (*System Architecture*, *Edge Diagnostics*, *Demo Mode*).
- **Consolidated Data Explorer**:
  - Removed "Data Explorer" as a competing navigation destination; unified it into **Observations** with a prominent CSV export action on the page.
- **Removed Front-Page Banner Noise**:
  - Removed the large "Scientific Protocol" disclaimer banner from the Overview page to ensure clean situational awareness. Relegated scientific protocol notices to research workspaces (*Analytics*, *Model Evaluation*, *Inference Lab*).

---

## 3. Broken Interactions & State Bugs Fixed
- **Fixed `SpeciesBarChart` TypeError**:
  - Resolved `TypeError: data.map is not a function` by safely extracting `top_species` from the API response payload.
- **Fixed Routing Hash Desynchronization**:
  - Implemented normalized hash mapping (`#/overview`, `#/map`, `#/observations`, `#/alerts`, `#/stations`, `#/analytics`, `#/species`, `#/lab`, `#/model-perf`, `#/research`, `#/architecture`, `#/edge-diag`, `#/demo`) supporting browser back/forward and direct URL bookmarking.
- **Fixed In-Place Analytics Tab Switching**:
  - Made Analytics a single unified workspace where clicking tabs (*Activity & Risk*, *Species & Seasonality*, *Spatial Hotspots*, *Model Evaluation*, *Multi-View Research*) switches views immediately without unexpected redirects.

---

## 4. Map Verification
- **Default Basemap**: Opens in **Satellite View** (`Esri World Imagery`).
- **Basemap Switcher**: `[ SATELLITE ]` `[ HYBRID ]` `[ STREET ]` switches tile layers smoothly.
- **Layer Controls**:
  - Monitoring Stations toggle.
  - Observations toggle.
  - Potential Hotspots toggle (DBSCAN 18km core + 35km buffer).
  - Verified Observations Only filter.
  - AI Detections filter.
- **GIS Drawer Interactions**:
  - Clicking an observation opens the in-context observation evidence drawer.
  - Clicking a station opens the station telemetry drawer.
  - Clicking a hotspot opens the DBSCAN cluster density drawer.
  - Map never navigates away during entity inspection.

---

## 5. Species Catalogue Verification
- Rebuilt from card-grid into a high-efficiency scientific catalogue table (*Scientific Name | Common Name | Ecological Category | Taxonomic Family | Surveillance Risk | Total Observations*).
- Integrated multi-parameter filtering: Species search, Category filter, Family filter, Risk severity filter.
- Progressive disclosure: Clicking any species row slides in a comprehensive dossier drawer with macro specimen reference, family taxonomy, risk weighting, seasonal phenology, and geographic corridors.

---

## 6. Architecture Verification
- Visually dominant 10-stage linear pipeline:
  $$\text{Camera} \rightarrow \text{Edge AI} \rightarrow \text{Detection} \rightarrow \text{Species Classification} \rightarrow \text{OOD Rejection} \rightarrow \text{Observation} \rightarrow \text{Temporal/Spatial Analysis} \rightarrow \text{Risk Engine} \rightarrow \text{Early-Warning Signal} \rightarrow \text{Human Verification}$$
- Interactive node selection with sticky inspector detailing: Stage Purpose, Input Schema, Algorithm Engine, Output Artifact, Failure Mode/Edge Fallback, and Real vs. Simulated status.

---

## 7. Responsive Layout Verification
- Verified clean layout rendering across:
  - **1536 × 864** (Desktop standard)
  - **1440 × 900** (MacBook Pro standard)
  - **1280 × 800** (Laptop compact)
- No horizontal scrollbar overflow.
- Dominant 72% / 28% split maintains usable map canvas and readable intelligence feeds.

---

## 8. Test Execution Verification
- **Production Bundle**: `npm run build` passes with zero errors (1862 modules transformed, 257ms build time).
- **Backend Test Suite**: `PYTHONPATH=. python3 -m pytest backend/tests/ -v` passed all 18 test cases.
