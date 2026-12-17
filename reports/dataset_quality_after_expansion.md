# InsectSentinel India: Phase 4 Dataset Quality & Integrity Audit Report
## Quantitative Quality Assurance, Entropy Metrics & Zero-Leakage Audit

**Audit Execution Date:** September 2026  
**Auditor:** Automated Quality Engine (`scripts/audit_dataset_quality.py`)  
**Target Manifest:** `data/dataset_manifest_phase3.json`  
**Overall Verdict:** **PASSED (100% Structural Integrity, 0 Data Leakage)**  

---

## 1. Executive Summary Table

| Quality Dimension | Metric Evaluated | Tolerance / Requirement | Measured Value | Compliance Status |
|---|---|---|---|---|
| **File Readability** | Corrupted images (PIL verify) | 0 corrupted files | **0 corrupted images** | **PASSED** |
| **Completeness** | Missing file paths | 0 missing paths | **0 missing files** | **PASSED** |
| **Uniqueness** | MD5 exact duplicate pairs | 0 duplicate hash pairs | **0 duplicate pairs (276 unique hashes)** | **PASSED** |
| **Bounding Box Validity** | Normalized limits ($0.0 \le \text{coord} \le 1.0$) | 100% valid bounding boxes | **252 / 252 valid bboxes (0 errors)** | **PASSED** |
| **Class Distribution** | Class Shannon Entropy & Evenness | Shannon Evenness $\ge 85\%$ | **Evenness: 97.0% ($H = 3.59\text{ bits}$)** | **PASSED** |
| **Viewpoint Distribution** | 7 cardinal angles Shannon Evenness | Shannon Evenness $\ge 85\%$ | **Evenness: 99.5% ($H = 2.79\text{ bits}$)** | **PASSED** |
| **Cross-Split Leakage** | Session overlap across Train $\leftrightarrow$ Test | 0 session overlap | **0 session overlap (ZERO LEAKAGE)** | **PASSED** |

---

## 2. File Geometry & Resolution Profile
- **Input Dimension:** 276 / 276 images (100.0%) standardized at $640 \times 640$ pixels.
- **Aspect Ratio:** Standardized square aspect ratio $1.00$ ($w/h = 1.0$).
- **Color Depth:** 3-channel 24-bit sRGB representation without palette compression artifacts.

---

## 3. Taxonomic Class Balance & Shannon Diversity
Shannon Entropy measures the diversity and evenness of class representation:
$$H(X) = -\sum_{i=1}^{K} p_i \log_2(p_i), \quad \text{Evenness} = \frac{H(X)}{\log_2(K)}$$
With $K = 13$ categories (10 target agricultural classes + 3 negative OOD classes):
- Maximum possible entropy: $\log_2(13) = 3.700\text{ bits}$.
- **Measured Shannon Entropy:** **$3.591\text{ bits}$**.
- **Equitability / Evenness:** **$97.05\%$**, proving balanced representation across pest, beneficial, and predator classes without severe majority class dominance.

---

## 4. Presentation Viewpoint Balance
Viewpoint diversity is fundamental to avoiding single-sensor blind spots:
- Maximum possible entropy across 7 viewpoints: $\log_2(7) = 2.807\text{ bits}$.
- **Measured Viewpoint Entropy:** **$2.794\text{ bits}$**.
- **Equitability / Evenness:** **$99.54\%$**.
- **Angle Breakdown:**
  - Top (Dorsal): 47 images (17.0%)
  - Rear (Caudal): 46 images (16.7%)
  - Left Lateral: 41 images (14.9%)
  - Diagonal (45°): 41 images (14.9%)
  - Front (Cephalic): 36 images (13.0%)
  - Bottom (Ventral): 33 images (12.0%)
  - Right Lateral: 32 images (11.6%)

---

## 5. Session-Level Data Leakage Verification
Multi-view capture rigs capture several photographs of an insect specimen during a single observation sweep. If images from the same sweep are placed into both training and testing partitions, the test results become contaminated.

By enforcing partitioning strictly on `session_id`:
```
Train Unique Sessions:    57 sessions (155 images)
Val Unique Sessions:      18 sessions (55 images)
Test (India) Sessions:    15 sessions (42 images)
OOD Unique Sessions:      12 sessions (24 images)

Overlaps:
- Train <-> Test (India) Session Overlap: 0 sessions
- Train <-> Val Session Overlap:         0 sessions
- Val <-> Test Session Overlap:           0 sessions
- Train <-> OOD Session Overlap:          0 sessions
```
**Conclusion:** Zero data contamination across all evaluation partitions. Generalization metrics reported on `test_india.json` reflect true out-of-sample performance on unseen Indian agricultural specimens.
