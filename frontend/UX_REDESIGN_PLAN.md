# INSECTSENTINEL INDIA — VISUAL & UX SYSTEM REBUILD PLAN

## 1. Current UX Problems Identified
- **AI-Dashboard Aesthetics**: Electric blues, gradients, glowing badges, rounded pills, and card grids make the interface look like an AI SaaS template rather than a scientific agricultural surveillance workstation.
- **Weak Hierarchy & Information Density**: Everything is presented with equal visual weight. The Control Room displays 5 floating cards, multiple charts, and map controls competing for user attention.
- **Generic Leaflet Appearance**: The map defaults to generic OSM/Carto light street tiles without full GIS workflow capabilities (satellite default, layer toggles, geographic search, dedicated slide-out drawers).
- **Misaligned Terminology**: Overuse of alarming phrases ("Infestation Detected", "Attack") rather than epistemologically defensible surveillance indicators ("Potential Early-Warning Signals", "Surveillance Hotspots").
- **Card-Grid Anti-Pattern**: Alerts and Observations are presented as repetitive stacked cards or multi-column grids rather than high-efficiency scientific investigation tables with row-level progressive disclosure drawers.
- **Simulated vs Physical Ambiguity**: Visual elements previously blurred the boundary between the 1 physical development host node (`BLR-001`) and the simulated prototype nodes.

---

## 2. New Information Architecture (IA)

### Primary Navigation (Strictly 6 Operational Views)
1. **Overview (`dashboard`)**: Tactical Control Room with the Satellite GIS map as the dominant element (~75% width) + Active Signals list (~25% width) + Compact KPI strip at top + Secondary trend/observation ledger at bottom.
2. **Live Map (`map`)**: Dedicated full-bleed professional GIS workstation with Satellite by default, Hybrid and Street switchers, layers control, location search, and slide-out drawers for stations, observations, and hotspots.
3. **Observations (`observations`)**: Scientific observation ledger table with timestamp, species, category, station, confidence, risk, and verification status, with slide-out evidence drawer.
4. **Alerts (`alerts`)**: Anomaly investigation table with priority, species, location, activity change, detected time, verification, and status.
5. **Stations (`stations`)**: Hardware telemetry console clearly distinguishing physical development proxy (`BLR-001`) from field-emulated nodes.
6. **Analytics (`analytics`)**: Structured scientific analysis workspace with whitespace and tabs for activity trends, species distribution, seasonality, and model performance.

### Secondary Menu ("Research & Tools")
Moved to an institutional dropdown menu:
- **Species Catalogue** (`species`)
- **AI Inference Lab** (`lab`)
- **Model Performance & Benchmarks** (`research`)
- **Multi-View Research** (`analytics`)
- **Data Explorer & Live Export** (`explorer`)
- **System Architecture Pipeline** (`architecture`)
- **Edge Diagnostics** (`stations`)
- **Demo Simulator Cockpit** (`demo`)

---

## 3. Restrained Scientific GIS Colour System

| Role | Hex | Usage |
| :--- | :--- | :--- |
| **Primary Background** | `#F5F6F3` | Calm institutional light background |
| **Surface / Cards** | `#FFFFFF` | Workstation panels, drawers, tables |
| **Primary Text** | `#17221C` | High-contrast readable typography |
| **Secondary Text** | `#66716A` | Subdued metadata and descriptive labels |
| **Borders** | `#DDE2DC` | Crisp, thin 1px structural dividers |
| **Primary Accent** | `#20402E` | Deep forest green for primary actions & branding |
| **Secondary Accent** | `#2B3E4A` | Dark slate blue for secondary controls & telemetry |
| **Low Risk** | `#3D7A53` | Muted green indicator (bg: `#EAF3ED`, border: `#C6DEC9`) |
| **Moderate Risk** | `#966814` | Muted amber indicator (bg: `#F9F3E8`, border: `#E8D5B5`) |
| **High Risk** | `#A85517` | Muted orange indicator (bg: `#FAF0E9`, border: `#ECCBB5`) |
| **Critical Risk** | `#A32D2D` | Muted crimson indicator (bg: `#FAEEEE`, border: `#EBB9B9`) |

*Design Rules*:
- No electric blue branding.
- No gradients, no glowing elements, no excessive box-shadows.
- Subtle 4–8px corner radii; 1px borders; generous whitespace.
- Risk colors applied semantically to small indicators/badges, never filling entire cards.

---

## 4. New Navigation Bar
- **Left**: Subtle institutional emblem (`#20402E`), title `INSECTSENTINEL INDIA`, subtitle `National Insect Surveillance & Early-Warning Platform`.
- **Center**: Primary navigation tabs (Overview, Live Map, Observations, Alerts, Stations, Analytics).
- **Right**:
  - `Research & Tools` dropdown menu.
  - Telemetry badge: `BLR-001 Real Proxy` vs `Demo Fallback`.
  - Stakeholder role selector (Entomologist / KVK Officer, Agricultural Authority, Progressive Farmer, ML Engineer).
  - Indian Standard Time (IST) live clock.

---

## 5. Overview Layout (Dominant GIS Control Room)
```
+---------------------------------------------------------------------------------------------------+
| HEADER: INSECTSENTINEL INDIA | National Insect Surveillance | IST Time | Status: Active           |
+---------------------------------------------------------------------------------------------------+
| COMPACT KPI STRIP (Inline metrics, no floating cards):                                            |
| Observations: 225  |  Signals: 7 Active  |  Hotspots: 6 Zones  |  Stations: 1 Real/5 Emu  | Verified: 80.1% |
+-----------------------------------------------------------------+---------------------------------+
| LARGE INDIA GIS MAP (72% Width)                                 | ACTIVE SIGNALS (28% Width)      |
| - Satellite view default (Esri World Imagery)                   | - Ranked early-warning signals  |
| - Street / Hybrid toggle                                        | - Delta vs baseline (+42%)      |
| - Station markers (BLR physical vs emulated)                    | - Species & location tags       |
| - DBSCAN density rings & observation markers                    | - Click row to inspect          |
+-----------------------------------------------------------------+---------------------------------+
| SECONDARY OPERATIONAL INTELLIGENCE (Bottom Tabs/Sections with Whitespace):                        |
| [14-Day Activity Trend Line Chart]          | [Recent Field Observations Ledger Table]            |
+---------------------------------------------------------------------------------------------------+
```

---

## 6. Live Map Layout (Full GIS Workstation)
- **Default Basemap**: **Satellite View** (Esri World Imagery tiles).
- **Controls & Overlays**:
  - *Top Left*: Search input: `"Search India, state, district or station"`.
  - *Top Right*: Basemap Switcher: `[ SATELLITE ] [ HYBRID ] [ STREET ]`.
  - *Right Side Panel*: Layer Control Toggles:
    - `☑ Monitoring Stations`
    - `☑ Observations`
    - `☑ Potential Hotspots`
    - `☐ Activity Heatmap`
    - `☐ Species Distribution`
    - `☐ Administrative Boundaries`
    - `☐ Verified Observations`
    - `☐ AI Observations`
  - *Filter Bar*: Species (`All`), Risk Level (`All`), Verification Status (`All`), Time Period (`Last 7 Days`).
  - *Bottom Left*: Subtle GIS symbology legend.
  - *Bottom Right*: Legal attribution banner (`Tiles © Esri, CARTO, OSM; Coordinates derive strictly from sensor GPS`).
- **Progressive Disclosure Drawers**:
  - Clicking a **Station** slides in the Station Telemetry Drawer.
  - Clicking an **Observation** slides in the Observation & Taxonomic Verification Drawer.
  - Clicking a **Hotspot** slides in the DBSCAN Cluster Density Analysis Drawer.
  - Map never navigates away during entity exploration.

---

## 7. Architecture Page Layout
- Single unified linear pipeline diagram:
  $$\text{Camera} \rightarrow \text{Edge AI} \rightarrow \text{Object Detection} \rightarrow \text{Species Classification} \rightarrow \text{OOD Rejection} \rightarrow \text{Observation} \rightarrow \text{Temporal/Spatial Analysis} \rightarrow \text{Risk Engine} \rightarrow \text{Potential Early-Warning Signal} \rightarrow \text{Human Verification}$$
- Clean connected nodes with active highlight.
- Right-side inspection panel revealing purpose, technical input schema, model/algorithm details, output format, failure handling, and real vs simulated demarcation.

---

## 8. Component Reuse Plan
- `IndiaMapView.jsx`: Rebuild internally to support Satellite default, clean GIS symbology, layers toggles, and drawer integrations without breaking Leaflet dependencies.
- `VerificationModal.jsx`: Preserve verification API interaction while styling into a clean drawer/modal adhering to the institutional palette.
- `ChartComponents.jsx`: Restyle to use `#20402E` (forest green), `#2B3E4A` (slate), `#DDE2DC` gridlines, and eliminate neon gradients.

---

## 9. Components to Deprecate / Replace
- Floating colorful `.kpi-card` in `MetricCard.jsx` $\rightarrow$ Replace with inline institutional KPI strip component.
- Card grid in `AlertCenterView.jsx` $\rightarrow$ Replace with tabular investigation workstation.
- Redundant badges and sparkle icons across all views $\rightarrow$ Remove.

---

## 10. Components to Rebuild
1. `index.css`: Rebuilt from scratch with `#F5F6F3` background, `#FFFFFF` surface, `#20402E` primary green, `#DDE2DC` borders, and table/drawer utilities.
2. `Navbar.jsx`: Clean institutional layout with 6 primary items and 1 `Research & Tools` dropdown.
3. `DashboardView.jsx`: Dominant GIS Map (75%) + Active Signals (25%) + Compact KPI strip.
4. `SpatialMapView.jsx`: Full-bleed GIS workstation with Satellite default, layer toggles, and multi-drawer support.
5. `IndiaMapView.jsx`: Re-engineered Leaflet renderer with GIS symbology, Esri World Imagery default, and drawer hooks.
6. `AlertCenterView.jsx`: High-density investigation table with row drawer.
7. `DataExplorerView.jsx`: Scientific observation ledger table.
8. `ArchitectureGuideView.jsx`: Interactive connected SVG/CSS pipeline with side inspector.
