# PHYSICAL EDGE SURVEILLANCE STATION DESIGN & SPECIFICATION
## InsectSentinel India — Station Identifier: BLR-001
**Deployment Site**: GKVK Agricultural Research Farm, University of Agricultural Sciences, Bengaluru, Karnataka (13.0827° N, 77.5877° E, Elev. 920m)  
**Status**: SOFTWARE-READY / HARDWARE SPECIFICATION (Field Trial Prototype Architecture)  
**Hardware Claim Notice**: *Zero synthetic hardware benchmarks. Physical Raspberry Pi 5 measurements will be recorded upon hardware field commissioning and are labeled "NOT YET BENCHMARKED ON RASPBERRY PI".*

---

## 1. Physical Station Architecture Diagram

```
                              ┌──────────────────────────────────────────────┐
                              │            SOLAR POWER HARVESTING            │
                              │  50W Monocrystalline PV Panel + MPPT Module   │
                              │       12V 20Ah LiFePO4 Battery Bank          │
                              └──────────────────────┬───────────────────────┘
                                                     │ 5V / 5A Step-down (USB-C PD)
                                                     ▼
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                      IP66 WEATHERPROOF MODULAR STATION HOUSING (BLR-001)                    │
│                                                                                             │
│   ┌─────────────────────────────────────────────────────────────────────────────────────┐   │
│   │                               RASPBERRY PI 5 (8GB RAM)                              │   │
│   │               Broadcom BCM2712 Quad-Core ARM Cortex-A76 @ 2.4 GHz                   │   │
│   │   ┌─────────────────────────────────────────────────────────────────────────────┐   │   │
│   │   │                     LOCAL EDGE AI PIPELINE (edge/)                          │   │   │
│   │   │  [1] Frame Ingestion (USB / MIPI CSI-2 Sony IMX708)                         │   │   │
│   │   │  [2] YOLOv8n Candidate Detector (320x320 ONNX / FP32)                       │   │   │
│   │   │  [3] Dynamic Crop Extraction & Bounding Box Annotation                      │   │   │
│   │   │  [4] EfficientNet-B0 Fine-Grained 10-Class Species Classifier               │   │   │
│   │   │  [5] Out-of-Distribution (OOD) Softmax Threshold Filter (τ = 0.60)          │   │   │
│   │   │  [6] Local Evidence Image Serialization (JPEG, 90% Quality)                 │   │   │
│   │   └──────────────────────────────────────┬──────────────────────────────────────┘   │   │
│   │                                          │                                          │   │
│   │                                          ▼                                          │   │
│   │   ┌─────────────────────────────────────────────────────────────────────────────┐   │   │
│   │   │                   OFFLINE-FIRST BUFFER (`edge_buffer.db`)                   │   │   │
│   │   │     Local SQLite Database (Persistent FIFO Storage for >50,000 Events)      │   │   │
│   │   │     Records: timestamp, station, species, conf, OOD, bbox, evidence_path    │   │   │
│   │   └──────────────────────────────────────┬──────────────────────────────────────┘   │   │
│   │                                          │                                          │   │
│   │                                          ▼                                          │   │
│   │   ┌─────────────────────────────────────────────────────────────────────────────┐   │   │
│   │   │                     EDGE SYNC DAEMON (`sync_service.py`)                    │   │   │
│   │   │     Automated Heartbeat Testing (/api/health) & Exponential Backoff Sync    │   │   │
│   │   └──────────────────────────────────────┬──────────────────────────────────────┘   │   │
│   └──────────────────────────────────────────┼──────────────────────────────────────────┘   │
│                                              │                                              │
│   ┌──────────────────────────┐               │ 4G LTE HAT / Dual-Band Wi-Fi                 │
│   │    SENSORS & PERIPHERALS │               ▼                                              │
│   │ - Sony IMX708 CSI Camera ├───────────────┤                                              │
│   │ - 850nm IR LED Ring      │               │                                              │
│   │ - Waveshare SIM7600G-H 4G│               │                                              │
│   │ - Active PWM Cooling Fan │               │                                              │
│   └──────────────────────────┘               │                                              │
└──────────────────────────────────────────────┼──────────────────────────────────────────────┘
                                               │ Cellular / Internet Uplink
                                               ▼
                              ┌──────────────────────────────────────────────┐
                              │       CENTRAL INSECTSENTINEL PLATFORM        │
                              │  FastAPI Backend -> PostgreSQL/SQLite Ledger │
                              │   Temporal Z-Score -> Haversine DBSCAN Spatial│
                              │    5-Factor Risk Engine -> Human Verification│
                              └──────────────────────────────────────────────┘
```

---

## 2. Eleven Detailed Physical Engineering Specifications

### 1. Compute Module (Raspberry Pi 5)
- **Processor**: Broadcom BCM2712, 16nm Quad-core ARM Cortex-A76 @ 2.4 GHz, 512KB L2 cache per core, 2MB shared L3 cache.
- **System Memory**: 8GB LPDDR4X-4267 SDRAM, providing sufficient memory bandwidth to hold both YOLOv8n and EfficientNet-B0 simultaneously in cache alongside OS overhead.
- **Thermal Mitigation**: Official Raspberry Pi 5 Active Cooler (anodized aluminum heatsink + temperature-controlled 5V PWM blower fan) maintaining operating temperatures below 65°C under sustained midday ambient field temperatures of up to 42°C in Karnataka and Gujarat.

### 2. Camera Subsystem & Optical Presentation
- **Primary Sensor**: Raspberry Pi Camera Module 3 (Sony IMX708 back-illuminated CMOS sensor, 11.9 Megapixels, 4608 × 2592 native resolution).
- **Optics & Focusing**: Phase Detection Auto-Focus (PDAF) combined with Contrast Auto-Focus (CDAF), capable of focusing from 10cm to infinity. This autofocus capability is crucial for resolving miniature agricultural pests (*Tuta absoluta*, ~6mm) landing at variable depths within the trap chamber.
- **Illumination**: Dual 850nm semi-covert Infrared (IR) LED rings with ambient light photocell sensor for nocturnal surveillance, preventing insect attraction distortion caused by visible white light traps.

### 3. Power Architecture & Solar Autonomy
- **Daily Energy Budget**:
  - Raspberry Pi 5 peak inference draw: 5.5W (1.1A @ 5V).
  - Idle standby power: 2.2W (0.44A @ 5V).
  - Daily consumption at 10-second capture intervals: $\sim 78\,\text{Wh/day}$.
- **Solar Harvesting**: 50W Monocrystalline PV panel mounted at a 15° south-facing tilt (optimized for 13°N Bengaluru latitude).
- **Charge Controller & Storage**: MPPT solar charge controller with $98\%$ conversion efficiency paired with a 12V 20Ah ($240\,\text{Wh}$) Lithium Iron Phosphate ($\text{LiFePO}_4$) battery pack, guaranteeing **72 continuous hours (3 days) of complete cloud/monsoon autonomy** without sunlight.
- **Voltage Regulation**: Synchronous buck converter (12V $\to$ 5V @ 5A continuous, USB-C PD compliant).

### 4. Storage Subsystem & Data Retention
- **Primary OS & Weights**: 64GB Industrial-grade High Endurance MicroSD card (pSLC mode, $>100\,\text{TBW}$ write endurance) hosting Alpine/Raspberry Pi OS Lite 64-bit.
- **Local Observation Buffer**: Fast M.2 NVMe SSD (256GB via PCIe Gen 2.0 1x HAT) dedicated to SQLite event logging (`edge_buffer.db`) and raw JPEG evidence image archives. Storage capacity exceeds 120,000 high-resolution insect frames before FIFO purging.

### 5. Telemetry & Uplink Connectivity
- **Primary Uplink**: Waveshare SIM7600G-H 4G/LTE CAT4 HAT (USB interface) providing multi-band Indian cellular coverage (Airtel, Jio, Vi across Bands 1, 3, 5, 8, 40, 41) with fallback to 2G GSM in remote rural farms.
- **Secondary Uplink**: Dual-band 802.11ac Wi-Fi (2.4 GHz / 5.0 GHz) for automated high-speed data offloading when station is deployed near KVK or farm research Wi-Fi gateways.
- **Geolocation**: Integrated high-sensitivity multi-GNSS receiver (GPS, GLONASS, BeiDou, Galileo) providing sub-3-meter spatial coordinates embedded directly into observation EXIF and database records.

### 6. Physical Enclosure & Thermal Protection
- **Material**: Heavy-duty UV-stabilized Polycarbonate/ABS blend with light gray finish (RAL 7035) to maximize solar reflection.
- **Ingress Protection**: Certified **IP66 rating** (dust-tight seal and protection against high-pressure water jets from monsoon downpours and agricultural sprayers).
- **Ventilation**: GORE Automotive Pressure Vent membrane permitting gas exchange and pressure equalization while preventing moisture ingress and interior condensation.
- **Cable Glands**: PG9 and PG11 nickel-plated brass glands with neoprene sealing rings for solar cable, external antenna, and optional soil probe entry.

### 7. Field Mounting & Structural Rigidity
- **Mast Specification**: 2.5-meter galvanized steel pole (48mm outer diameter) secured via a triangular ground anchor system or concrete footing at field margins.
- **Bracketry**: Anodized aluminum 3-axis universal clamp permitting independent pan, tilt, and height adjustment relative to crop canopy height.
- **Vibration Damping**: Neoprene isolation bushings between enclosure and pole clamp to dampen wind-induced oscillation and agricultural tractor ground vibrations.

### 8. Camera Presentation Geometry & Viewpoint Control
- **Optical Orientation**: The camera is housed in a downward-facing shroud angled at **45° oblique depression** toward an illuminated white presentation stage (Teflon PTFE plate).
- **Scale Reference**: A high-contrast millimeter grid (10mm × 10mm fiducial grid) is laser-etched into the presentation stage margin, allowing automated pixel-to-millimeter metric calibration.
- **Single vs Multi-View Mode**: The initial BLR-001 prototype uses a single wide-depth-of-field camera labeled `"SINGLE-VIEW FIELD PROTOTYPE"`. The enclosure chassis features pre-drilled sealed ports for dual-camera (Top + 45° Oblique) expansion in Phase 6.

### 9. Environmental Protection & Agricultural Hardening
- **Lens Protection**: Optical-grade AR-coated Gorilla Glass window with hydrophobic and oleophobic nano-coating to prevent dust accumulation, morning dew adhesion, and pesticide mist film.
- **Pest Deterrence**: Ultrasonic pest repeller circuitry surrounding the electronic chamber preventing ants, geckos, and nesting spiders from inhabiting the enclosure.
- **Lightning & Surge Protection**: TVS diode arrays on DC power inputs and external antenna leads connected to a copper grounding rod driven 1.5m into the earth.

### 10. End-to-End Data Flow
1. Interval timer or optical threshold triggers Sony IMX708 sensor capture.
2. Raw 1080p frame transferred via MIPI CSI-2 directly to VideoCore VII / ARM memory.
3. Python `inference_service.py` runs YOLOv8n detector @ 320x320.
4. Bounding box candidate extracted, cropped, and resized to 224x224.
5. EfficientNet-B0 outputs class probabilities across 10 species.
6. Max softmax score compared to $\tau = 0.60$; if $< 0.60$, flagged as `Non-target Arthropod / OOD`.
7. High-resolution evidence image saved to `evidence_crops/` with bounding box overlay.
8. Event written to `edge_buffer.db` with status `PENDING`.
9. `sync_service.py` background daemon queries `/api/health`. If 200 OK, batches pending events and POSTs to `/api/observations`.
10. Server acknowledges receipt; local SQLite marks record `SYNCED`.

### 11. Field Maintenance Protocols & Reliability
- **Bi-Weekly Cleaning**: Wipe optical window with isopropanol cloth; inspect presentation plate for debris accumulation.
- **Monthly Inspection**: Verify battery terminal voltages, inspect desiccator silica gel pack (blue-to-pink color check), and review local disk buffer utilization.
- **Quarterly Software Verification**: Execute remote zero-downtime OTA health check via SSH over cellular reverse tunnel (WireGuard / Tailscale).
