# REAL END-TO-END PIPELINE VALIDATION REPORT — INSECTSENTINEL INDIA (PHASE 4I)

**Execution Timestamp**: 2026-09-08T06:26:55.025295+00:00  
**Target System**: Central Database & AI Engine (`insectsentinel.db`)  

---

## 1. 11-Step Pipeline Execution Summary

```
[1] IMAGE CAPTURE ........... PASS  [Loaded real frame (640x640)]
[2] DETECTION ............... PASS  [YOLO detected box in 43.34ms]
[3] CLASSIFICATION .......... PASS  [Identified 'Spodoptera frugiperda' (68.0%)]
[4] OOD ..................... PASS  [tau=0.60 check -> ACCEPTED (KNOWN TARGET)]
[5] EVIDENCE ................ PASS  [Saved annotated bounding-box crop]
[6] OBSERVATION ............. PASS  [Created observation #219]
[7] TEMPORAL ANALYSIS ....... PASS  [Z-score=+3.75 (Unusual Surge (Z >= 2.5))]
[8] SPATIAL ANALYSIS ........ PASS  [Formed 1 DBSCAN cluster(s)]
[9] RISK ENGINE ............. PASS  [Score 67.0 (HIGH)]
[10] ALERT .................. PASS  [Generated alert ALT-E2E-1788848815]
[11] VERIFICATION ........... PASS  [Record #219 updated to FIELD_VERIFIED]
```

## 2. Component Verification Details

- **Real Input Image**: Loaded from held-out Indian field test directory (`data/images/test`).
- **Detection & Localization**: Trained YOLOv8n detector extracted bounding box.
- **OOD Discrimination**: Softmax maximum confidence evaluated against $\tau = 0.60$.
- **Evidence Storage**: Annotated crop saved locally with bounding box.
- **Database Ingestion**: Created Observation record `#219` with GPS coordinates and station ID `BLR-001`.
- **Spatiotemporal Analytics**: 7-day rolling window computed Z-score trend; Haversine DBSCAN aggregated regional cluster.
- **Explainable Risk**: 5-component weighted formula computed composite risk **67.0/100** (`HIGH`).
- **Early Warning Alert**: Generated alert `#ALT-E2E-1788848815` triggering protocol recommendations.
- **Human-in-the-Loop Audit**: Observation `#219` was submitted for entomological review and verified as `FIELD_VERIFIED`, successfully modifying persistent state in the database.

