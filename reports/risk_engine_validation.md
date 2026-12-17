# RISK ENGINE EMPIRICAL VALIDATION REPORT — INSECTSENTINEL INDIA (PHASE 4J)

**Governing Equation**:  
$$\text{Risk Score} = 0.25 \cdot \text{SpeciesRisk} + 0.25 \cdot \text{Activity} + 0.20 \cdot \text{Frequency} + 0.20 \cdot \text{Trend} + 0.10 \cdot \text{SpatialConcentration}$$

**Regulatory & Scientific Framing Notice**:  
> [!IMPORTANT]
> **Epistemological Constraint**: The system computes and communicates a **POTENTIAL EARLY-WARNING SIGNAL**.
> Under no circumstances does the system state *'Infestation confirmed'*, *'Invasion confirmed'*, or *'Species outbreak confirmed'* solely from automated AI telemetry. Definitive bio-security determinations require on-site entomological field verification.

---

## 1. Scenario Validation Matrix

| Scenario ID | Operational Description | Composite Risk (0-100) | Computed Tier | Expected Tier | Validation Status |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Scenario_1** | Single Isolated Detection | **32.1** | `MODERATE` | `MODERATE` | **PASS** |
| **Scenario_2** | Repeated Detections of Same Species | **49.0** | `MODERATE` | `MODERATE` | **PASS** |
| **Scenario_3** | Increasing 7-Day Activity Surge | **81.9** | `CRITICAL` | `CRITICAL` | **PASS** |
| **Scenario_4** | Regional Spatial Hotspot Cluster | **98.7** | `CRITICAL` | `CRITICAL` | **PASS** |
| **Scenario_5** | High-Confidence OOD Rejection | **12.8** | `LOW` | `LOW` | **PASS** |
| **Scenario_6** | Human Field-Verified High Risk Observation | **81.8** | `CRITICAL` | `CRITICAL` | **PASS** |
| **Scenario_7** | False Alert Retraction | **9.7** | `LOW` | `LOW` | **PASS** |

## 2. In-Depth Operational Behavior Analysis

### Scenario_1: Single Isolated Detection
- **Context**: One single detection of Tuta absoluta (pest) at an isolated station with no history.
- **Mathematical Decomposition**: Species: `95.0`, Activity: `3.3`, Frequency: `1.3`, Trend: `30.0`, Spatial: `12.5`
- **Scientific Justification**: A solitary sighting should register biological concern but NOT trigger emergency protocols.
- **Guidance String**: *"Noticeable activity. Routine monitoring station check advised."*

### Scenario_2: Repeated Detections of Same Species
- **Context**: 12 detections of Spodoptera frugiperda over 3 days at steady frequency (4/day).
- **Mathematical Decomposition**: Species: `95.0`, Activity: `40.0`, Frequency: `26.7`, Trend: `37.0`, Spatial: `25.0`
- **Scientific Justification**: Sustained presence elevates activity component while trend remains moderate.
- **Guidance String**: *"Noticeable activity. Routine monitoring station check advised."*

### Scenario_3: Increasing 7-Day Activity Surge
- **Context**: 30 detections of Helicoverpa armigera with a +150% week-over-week activity spike.
- **Mathematical Decomposition**: Species: `85.0`, Activity: `100.0`, Frequency: `53.3`, Trend: `100.0`, Spatial: `50.0`
- **Scientific Justification**: A rapid acceleration in daily arrival rate significantly drives trend and frequency components into critical early-warning tier.
- **Guidance String**: *"Potential surveillance hotspot alert. Immediate field inspection recommended."*

### Scenario_4: Regional Spatial Hotspot Cluster
- **Context**: 45 detections of Schistocerca gregaria (Locust) clustered across 12 co-located monitoring stations.
- **Mathematical Decomposition**: Species: `100.0`, Activity: `100.0`, Frequency: `93.3`, Trend: `100.0`, Spatial: `100.0`
- **Scientific Justification**: High species hazard combined with saturated spatial concentration warrants maximum surveillance alert.
- **Guidance String**: *"Potential surveillance hotspot alert. Immediate field inspection recommended."*

### Scenario_5: High-Confidence OOD Rejection
- **Context**: Detection of a non-target wandering spider / beneficial arthropod rejected by OOD filter.
- **Mathematical Decomposition**: Species: `5.0`, Activity: `16.7`, Frequency: `6.7`, Trend: `24.0`, Spatial: `12.5`
- **Scientific Justification**: Non-target arthropods must suppress risk score to prevent false alarm fatigue.
- **Guidance String**: *"Routine baseline surveillance. No intervention needed."*

### Scenario_6: Human Field-Verified High Risk Observation
- **Context**: Senior Entomologist verifies Tuta absoluta infestation presence during field scouting.
- **Mathematical Decomposition**: Species: `95.0`, Activity: `93.3`, Frequency: `50.0`, Trend: `86.0`, Spatial: `75.0`
- **Scientific Justification**: Verified observations provide high-fidelity inputs to the risk engine with verified provenance.
- **Guidance String**: *"Potential surveillance hotspot alert. Immediate field inspection recommended."*

### Scenario_7: False Alert Retraction
- **Context**: Initial AI candidate flagged as Fall Armyworm later identified by expert as harmless moth.
- **Mathematical Decomposition**: Species: `15.0`, Activity: `6.7`, Frequency: `3.3`, Trend: `12.0`, Spatial: `12.5`
- **Scientific Justification**: Human rejection resets the species risk weight, cleanly de-escalating the alert tier.
- **Guidance String**: *"Routine baseline surveillance. No intervention needed."*

## 3. Human-in-the-Loop Feedback Coupling (Phase 4K)

The verification loop directly modulates risk engine inputs:
```
AI_DETECTED ──► PENDING_REVIEW ──┬──► FIELD_VERIFIED (Locks verified weight, seeds ground-truth)
                                 ├──► FALSE_ALERT    (De-escalates alert tier, corrects label)
                                 └──► UNCERTAIN      (Maintains baseline surveillance)
```

- When an observation transitions to `FALSE_ALERT`, species risk weight drops to benign level ($w \le 0.15$), de-escalating active alerts immediately.
- When confirmed as `FIELD_VERIFIED`, observation telemetry gains highest provenance weighting in spatial clustering calculations.

