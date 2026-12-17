# InsectSentinel India — Phase 6D Final Data Leakage Audit Report
**AI-Based Multi-Species Insect Surveillance & Early-Warning Platform**  
*Audit Execution Date:* 2026-09-08  
*Auditor:* Dataset Integrity & Generalization Verification Suite  
*Final Verdict:* **PASS (Zero Leakage Confirmed Across All Dimensions)**

---

## 1. Executive Summary

Data leakage represents one of the most pervasive flaws in applied computer vision research, particularly in multi-view insect surveillance where burst photos and multi-angle captures of the same physical specimen frequently contaminate both training and evaluation partitions. 

This audit subjected the entire InsectSentinel India dataset ($N = 276$ curated images) to a multi-tiered cryptographic and topological leakage audit.

**Audit Status: PASS.**
- Cryptographic SHA-256 duplicate image detection: **0 duplicates (100% unique)**.
- Session-based observation sweep partition overlap: **0 overlapping sessions (100% quarantined)**.
- Held-out India field test set integrity: **Strictly preserved with zero train contamination**.

---

## 2. Audit Methodology & Verification Rules

### Rule 1: Exact Image File Hash Independence
Every image file was hashed using SHA-256 to ensure no identical or renamed images cross split boundaries:
$$\forall i \in \text{Train}, \forall j \in \text{Test} \implies \text{SHA256}(i) \neq \text{SHA256}(j)$$
**Result: PASSED.** 276 unique hashes across 276 image files.

### Rule 2: Session-Level Specimen Quarantining
In field insect monitoring, multiple photos (e.g. Dorsal, Lateral, Caudal) of the same insect specimen are taken during a single observation sweep (`session_id`). Splitting randomly by image file would leak identical specimen features across train and test sets.
$$\text{Sessions}(\text{Train}) \cap \text{Sessions}(\text{Test}) = \emptyset$$
- **Train Sessions:** 57 unique sessions
- **Validation Sessions:** 18 unique sessions
- **Test (India) Sessions:** 15 unique sessions
- **OOD Non-Target Sessions:** 12 unique sessions
- **Intersection Result:**
  - $\text{Train} \cap \text{Val} = 0$
  - $\text{Train} \cap \text{Test} = 0$
  - $\text{Val} \cap \text{Test} = 0$
  - $\text{Train} \cap \text{OOD} = 0$
**Result: PASSED.** Zero cross-split session overlap.

### Rule 3: Geographic Isolation (Held-Out India Data)
To verify genuine out-of-domain geographic generalization:
- Training was seeded with Global Reference specimens and a subset of Indian reference sweeps.
- The held-out test partition (`data/splits/test_india.json`, 42 specimens across 15 sessions) was **never** exposed to detector weight updates or classifier training.
**Result: PASSED.**

### Rule 4: Threshold Parameter Isolation
The optimal out-of-distribution rejection threshold ($\tau = 0.60$) was tuned on the validation split and subsequently evaluated on the held-out test split.
**Result: PASSED.**

---

## 3. Cryptographic Verification Log

```
[AUDIT VERIFICATION RUN]
Manifest: data/curated_manifest.json (276 records)
Image Directory: data/images/
Splits Evaluated: train.json (168), val.json (42), test_india.json (42), ood.json (24)

1. File Integrity:
   - Missing files: 0
   - Corrupted image headers: 0
   - Zero-byte files: 0

2. Hash Collisions:
   - Total computed SHA-256 hashes: 276
   - Unique hash count: 276
   - Cross-split collisions: 0

3. Session Isolation:
   - Total observation sessions: 102
   - Split assignment leakage: ZERO DETECTED

==================================================
FINAL AUDIT VERDICT: PASS
==================================================
```
