# InsectSentinel India — Final GIS Functionality & UX Audit Report
**Audit Date:** September 8, 2026  
**Auditor:** Antigravity AI Autonomous Engineering & Quality Assurance Agent  
**Environment:** macOS (ARM64), Python 3.12 (Uvicorn 0.30+), Node.js (Vite 8.2), SQLite3, Leaflet 1.9.4  

---

## Executive Summary
This audit verifies the comprehensive remediation of the **Live Map GIS Surveillance Workspace** and **Information Architecture** for **InsectSentinel India**. Previously, map filtering appeared static because:
1. Database queries were constrained by legacy limits (80 observations) rather than accessing the full dataset.
2. Multiple optical trap detections shared identical sensor GPS coordinates, causing dozens of markers to collapse onto the exact same screen pixel without clustering.
3. Layer checkboxes lacked live connection to Leaflet layer groups.
4. Administrative boundaries and dynamic bound auto-fitting were unimplemented.

All issues have been resolved. The Live Map is now a fully functional, highly responsive GIS workspace with real Leaflet spatial clustering, auto-fitting bounds, multi-parameter filtering, layer toggles, Esri satellite imagery by default, and an in-context inspection drawer.

---

## 1. Current Map Data Source
- **Primary Database:** SQLite database (`insectsentinel.db`) containing 211 validated field and simulated observations across 6 regional monitoring stations.
- **Geospatial Reference:** WGS84 coordinates derived strictly from hardware sensor GPS metadata. Satellite imagery provides visual geospatial context only; no satellite artificial interpolation is performed.
- **Node Classification:**
  - `BLR-001` (13.0768° N, 77.5753° E): Physical Host Development Proxy.
  - `KOL-002`, `MYS-003`, `PNA-004`, `HYD-005`, `COI-006`: Field-Emulated Regional Surveillance Nodes.

---

## 2. Backend Endpoints Used
The system eliminates fake frontend arrays and connects directly to the production FastAPI backend:
1. `GET /api/observations?limit=500`
   - Returns full observation records including `id`, `species`, `category`, `confidence`, `latitude`, `longitude`, `location_name`, `state`, `camera_id`, `risk_level`, `verification_status`, `image_url`, `viewpoint`, and `timestamp`.
   - Query limit extended to `1000` (`limit: int = Query(250, le=1000)`).
2. `GET /api/analytics/spatial`
   - Returns all 211 active observation points mapped with `camera_id`, `station_id`, and `image_path` for geospatial rendering.
3. `GET /api/analytics/spatial-clusters`
   - Executes real DBSCAN clustering ($Eps = 35\text{ km}, MinSamples = 3$) on active coordinates to return high-density surveillance hotspot centroids and buffer zones.
4. `GET /api/stations`
   - Supplies metadata, active crops, telemetry, and hardware classification for all 6 monitoring nodes.

---

## 3. Filter Implementation
Multi-parameter filtering is implemented with pure reactivity in `SpatialMapView.jsx`:
- **Species Filter:** Supports all 10 distinct taxa (*Tuta absoluta*, *Spodoptera frugiperda*, *Apis cerana*, *Vespa velutina*, etc.). Selecting *Tuta absoluta* filters the dataset down from 211 to 35 records, updating the marker layer and smoothly fitting map bounds to the remaining observations.
- **Ecological Role Filter:** Filters by *Agricultural Pest*, *Invasive / Agricultural Pest*, *Beneficial (Pollinators)*, *Predatory*, and *Unknown / Other*.
- **Risk Priority Filter:** Filters by *Critical Priority*, *High Priority*, *Moderate*, and *Low*.
- **Verification Status Filter:** Filters by *Field Verified Only* (114 records), *AI Detected (Unverified)*, *Pending Review*, and *False Alert*.
- **Monitoring Station Filter:** Dynamically populated from backend stations (`BLR-001`, `KOL-002`, `MYS-003`, `PNA-004`, `HYD-005`, `COI-006`).
- **Date Range Window:** Implements *All Historical*, *Last 24 Hours* (16 records), *Last 7 Days* (110 records), and *Last 30 Days*.
- **Search Query:** Live cross-field search supporting scientific name, station identifier, state, location, and observation ID (`#104`).
- **Clear Filters:** A prominent reset button restores all filters to their default state (`ALL`), restoring the full 211 records instantly.

---

## 4. Layer Implementation
All layer toggles in the top-right flyout menu have immediate, observable effects on Leaflet `layerGroup`:
- **Monitoring Stations:** Toggles station markers on/off.
- **Observations Layer:** Toggles all observation markers and cluster badges on/off.
- **Potential Hotspots:** Toggles the 35km outer buffer (`fillOpacity: 0.12`, dashed stroke) and 18km inner core (`fillOpacity: 0.22`) DBSCAN density regions.
- **Verified Observations Only:** Filters observation layer to only `FIELD_VERIFIED` points.
- **AI Detections (Unverified):** Filters observation layer to only `AI_DETECTED` and `PENDING_REVIEW` points.
- **Administrative Boundaries:** Renders vector polygons representing major agricultural zones for Karnataka, Maharashtra, Telangana, and Tamil Nadu.

---

## 5. Basemap Implementation
The Live Map opens by default in **SATELLITE VIEW**:
1. **SATELLITE (Default):** Esri World Imagery (`https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}`).
2. **HYBRID:** CartoDB Voyager (`https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}{r}.png`).
3. **STREET:** CartoDB Positron (`https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png`).

Unnecessary map providers have been removed. Basemap switching is instant and preserves all overlay layers.

---

## 6. Marker Clustering & Symbology
- **Dynamic Distance-Based Clustering:** Evaluates container pixel distance between observations at the current map zoom level.
  - At national zoom ($Z = 4-7$): Groups regional observations into clean dark-forest badges showing detection counts (e.g. `47`, `39`, `35`, `31`). Clusters containing high/critical risk observations feature an alert red tint (`#881337`).
  - Cluster Click: Smoothly flies into cluster bounds (`map.fitBounds(bounds.pad(0.35))`), automatically breaking the cluster into smaller groups or individual points.
  - Local Zoom ($Z \ge 15$): Overlapping points sharing identical sensor GPS coordinates automatically expand via a radial spiderfy dispersion filament, ensuring every specimen is distinctly hoverable and clickable.
- **Individual Point Symbology:**
  - High/Critical Risk: Crimson Red (`#DC2626`) with halo ring.
  - Moderate Risk: Amber (`#D97706`).
  - Verified Observation: Emerald Green (`#16A34A`) with double verification border.
  - Beneficial / Low Risk: Slate Blue (`#3B82F6`).
- **Station Symbology:** Distinct square badge with station initial; Physical Host Proxy `BLR-001` features a green active status beacon ring.

---

## 7. Inspection Drawer
Clicking any observation marker opens a dedicated, slide-out drawer on the right side of the workspace without covering the map:
- Observation ID (e.g. `Record #211`)
- Species Scientific Name (*Tuta absoluta*)
- Ecological Category (*Invasive / Agricultural Pest*)
- Risk Classification Badge (*HIGH RISK*)
- Verification Status Badge (*AI DETECTION* / *FIELD VERIFIED*)
- Detection Confidence (*91.5%*)
- Monitoring Station Node (*HYD-005*)
- Geographic Location (*ICRISAT Agro-Ecological Testbed*)
- GPS Coordinates (*17.5144° N, 78.2793° E*)
- Viewpoint Angle (*Dorsal / Lateral*)
- Evidence Image Crop Preview with fallback handling
- **"Open Observation" Action Button:** Triggers the in-depth taxonomic verification workflow modal.

---

## 8. Empty-State Behavior
When filter criteria yield zero matching observations (e.g. selecting an impossible combination of species, station, and verification status):
1. Observation markers visibly drop to 0.
2. A prominent centered empty-state card appears directly over the map canvas:
   > **No observations match the current filters.**  
   > *Zero observation records match the active criteria. Clear filters to restore the full surveillance dataset.*  
   > `[Clear Filters]` button immediately restores the full dataset.
3. The bottom indicator accurately displays `Showing 0 of 211 observations`.

---

## 9. Functional Test Results (14 Scenarios)
All 14 operational scenarios specified in Section 21 were verified using an automated test runner against the live backend:

| Test ID | Scenario | Expected Behavior | Actual Result | Status |
|---|---|---|---|---|
| **TEST 1** | Load Map | All observations and stations visible | 211 observations, 6 stations loaded | **PASS** |
| **TEST 2** | Species Filter: *Tuta absoluta* | Isolate *Tuta* observations | Exactly 35 *Tuta* markers visible | **PASS** |
| **TEST 3** | Risk Filter: High Priority | Isolate high/critical risk points | Exactly 45 high-risk markers visible | **PASS** |
| **TEST 4** | Verification Filter: Field Verified | Isolate verified points | Exactly 114 verified markers visible | **PASS** |
| **TEST 5** | Observations Layer Toggle | Toggle off observations | 0 observation markers rendered | **PASS** |
| **TEST 6** | Stations Layer Toggle | Toggle off stations | 0 station markers rendered | **PASS** |
| **TEST 7** | Hotspots Layer Toggle | Toggle off hotspots | 0 DBSCAN buffer circles rendered | **PASS** |
| **TEST 8** | Date Range Filter (7 Days) | Filter points by timestamp | 110 observations visible | **PASS** |
| **TEST 9** | Impossible Filter | Zero records match | 0 observations + Empty State card displayed | **PASS** |
| **TEST 10** | Clear Filters | Reset all filters | Full 211 observations restored | **PASS** |
| **TEST 11** | Click Marker | Open inspection drawer | Drawer displays complete specimen metadata | **PASS** |
| **TEST 12** | Basemap: Satellite $\to$ Street | Switch tile provider | Street tile layer rendered | **PASS** |
| **TEST 13** | Basemap: Street $\to$ Hybrid | Switch tile provider | Hybrid tile layer rendered | **PASS** |
| **TEST 14** | Search Station/Species (`HYD-005`) | Filter/highlight matches | Exactly 26 matching records isolated | **PASS** |

---

## 10. Before/After Information Architecture
The product hierarchy now strictly separates operational surveillance from scientific analysis and research:

```
InsectSentinel Platform
│
├── Operational Primary Navigation (6 Core Views)
│   ├── [Overview]        National situation awareness summary (KPIs, compact map, active alerts)
│   ├── [Live Map]        Dedicated Full-Screen GIS Surveillance Workspace (Filters, Clustering, Layers)
│   ├── [Observations]    Complete Scientific Ledger & Evidence Verification Modal
│   ├── [Alerts]          Surveillance Early-Warning Investigation Queue
│   ├── [Stations]        Sensor Hardware & Edge Node Network Telemetry
│   └── [Analytics]       Scientific Trends, Seasonality, Hotspots & Research Tabs
│
└── Secondary "Research & Tools" Menu (Zero Duplication)
    ├── [Species Catalogue]  Taxonomic reference directory & species dossier drawers
    ├── [AI Inference Lab]   Live specimen upload & edge YOLOv8 detection tester
    ├── [System Architecture] 10-Stage linear pipeline guide
    ├── [Edge Diagnostics]   Host Proxy vs Field Target diagnostic console
    └── [Simulation Console] Ingestion testing & demo data generator
```

---

## 11. Known Limitations & Technical Notes
1. **Offline Basemap Caching:** Esri Satellite imagery requires an active internet connection to stream raster tiles. When operating in strictly air-gapped field environments, an offline MBTiles or GeoTIFF tile server (e.g. TileServer GL) should be configured.
2. **Spiderfy Performance:** The radial spiderfy algorithm operates efficiently for up to ~100 co-located points at a single optical trap. For extreme counts (>500 at the exact same coordinate), pagination or sub-clustering is recommended.
3. **Empirical Research Preservation:** No ML model weights, detection thresholds ($\tau = 0.50$), risk formulas, or benchmark figures (YOLOv8n $mAP_{50}=0.884$, EfficientNet $Acc=84.3\%$) were altered during this UX correction pass.
