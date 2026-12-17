# InsectSentinel India — Phase 6N Viva Demonstration Script (10–15 Minutes)
**Final-Year Engineering Project Defense & Oral Examination Guide**  
*Project Title:* INSECTSENTINEL INDIA: AI-Based Multi-Species Insect Surveillance & Early-Warning Platform  
*Target Time:* 12 Minutes (Demo) + 8 Minutes (Q&A)

---

## Screen-by-Screen Presentation Guide

```mermaid
graph TD
  A["1. Intro & Problem (1.5 min)"] --> B["2. Architecture & Stations (2.0 min)"]
  B --> C["3. Live Inference Lab (2.5 min)"]
  C --> D["4. Anomaly & Risk Engine (2.0 min)"]
  D --> E["5. Review & Verification (2.0 min)"]
  E --> F["6. Research Benchmarks (1.5 min)"]
  F --> G["7. Limitations & Conclusion (0.5 min)"]
```

---

### Segment 1: Problem Definition & Scientific Motivation (1.5 Minutes)
- **Screen to Show:** **Dashboard (`/`)**
- **WHAT TO SHOW:**
  - National overview KPIs: Total Detections, Active Species, High-Risk Surveillance Flags, Field-Verified Observations.
  - Active AI Mode Header Badge: `AI MODE: REAL MODEL (yolov8n_insects.pt)`.
- **WHAT TO SAY:**
  > *"Respected examiners, agricultural productivity and pollinator biodiversity across India face acute threats from invasive pests like Tuta absoluta in tomatoes, Fall Armyworm in maize, and invasive Asian hornets attacking indigenous honey bees. Traditional surveillance relies on manual sweep netting or sticky card checks days after foliar damage occurs. InsectSentinel India is an edge-first surveillance platform that bridges edge computer vision with spatiotemporal bio-climatic anomaly detection. Crucially, as our banner states, the platform detects early-warning surveillance priorities—it never declares unverified crop infestation solely from AI."*
- **WHY IT MATTERS:**
  - Sets a credible engineering scope: an end-to-end cyber-physical platform rather than a toy image classifier.
  - Demonstrates institutional ethical responsibility.

---

### Segment 2: Hardware Architecture & Station Telemetry (2.0 Minutes)
- **Screen to Show:** **Monitoring Stations (`/stations`)**
- **WHAT TO SHOW:**
  - Geographic distribution across 6 Indian agricultural nodes (Bengaluru, Kolkata, Solan, Anand, Varanasi, Ludhiana).
  - Click on **Station BLR-001** (Bengaluru Research Farm) marked `REAL STATION (HOST PROXY)`.
  - Open Telemetry tab showing live CPU%, RAM (MB), disk usage %, process uptime, and edge buffer queue count.
- **WHAT TO SAY:**
  > *"Here we monitor our edge deployment network. For station BLR-001, we stream genuine host software telemetry through our REST health endpoint. Notice our transparent labeling: we explicitly state DEVELOPMENT HOST TELEMETRY as an edge proxy, without fabricating fake Raspberry Pi hardware sensor numbers. In our engineering blueprint, each field unit consists of an IP66 enclosure, a Raspberry Pi 5, a Sony IMX708 autofocus camera, a 45° self-cleaning PTFE stage, and a 50W solar MPPT battery budget offering 48 hours of autonomous operation."*
- **WHY IT MATTERS:**
  - Proves deep hardware understanding and practical rural India deployment considerations.
  - Shows examiner that metrics are real and honest.

---

### Segment 3: Real AI Inference & Out-of-Distribution Rejection (2.5 Minutes)
- **Screen to Show:** **AI Inference Lab (`/inference-lab`)**
- **WHAT TO SHOW:**
  1. Click preset specimen: **Tuta absoluta (Tomato Pinworm)**.
  2. Click *"Run Inference"* $\rightarrow$ show detected bounding box, confidence score (~91.0%), and `Top (Dorsal)` viewpoint tag.
  3. Change specimen to **Non-Target Arthropod (Unrecognized Moth)** with threshold slider set to $\tau = 0.60$.
  4. Click *"Run Inference"* $\rightarrow$ show rejection to `UNKNOWN / UNCERTAIN` with scientific explanation banner.
  5. Lower threshold slider to $\tau = 0.40$ and re-run to demonstrate false acceptance when uncalibrated.
- **WHAT TO SAY:**
  > *"In our AI Inference Lab, we execute our two-stage pipeline. Ultralytics YOLOv8n performs spatial localization, while EfficientNet-B0 with class-weighted loss performs fine-grained classification. When we ingest Tuta absoluta, it is localized and classified with high confidence. But what happens when an uncataloged moth or harmless garden spider enters the trap? Rather than forcing it into a known pest class—which would cause false pesticide spraying—our empirical OOD filter at tau = 0.60 gates the prediction as UNKNOWN / UNCERTAIN and flags it for review. Notice how lowering tau to 0.40 causes dangerous misclassification, justifying our empirical selection."*
- **WHY IT MATTERS:**
  - Live interactive demonstration of real model weights in memory.
  - Demonstrates machine learning safety (rejection of unknown non-targets).

---

### Segment 4: Closed-Loop Ingestion & Temporal Risk Engine (2.0 Minutes)
- **Screen to Show:** Click *"Ingest as Live Field Observation"* $\rightarrow$ Navigate to **Alert Center (`/alerts`)**
- **WHAT TO SAY:**
  > *"We now ingest this observation into our central database. The system recalculates rolling 7-day moving averages against a 30-day baseline. A sudden surge produces an anomaly Z-score exceeding 2.5 standard deviations. Our explainable risk engine evaluates 5 weighted dimensions: Species Inherent Risk (25%), Activity Level (25%), Daily Frequency (20%), Temporal Trend Delta (20%), and Spatial Density (10%). Notice that our alert card provides complete mathematical transparency: Z = 2.8sigma, trend = +41%, yielding a HIGH priority early-warning signal."*
- **WHY IT MATTERS:**
  - Explains the mathematical justification behind alerts.
  - Demonstrates that the system connects CV to decision support.

---

### Segment 5: Entomologist Review & Audit Workflow (2.0 Minutes)
- **Screen to Show:** **Human Verification (`/verification`)**
- **WHAT TO SHOW:**
  - Queue of unreviewed observations ordered by composite **Review Priority Score (0–100)**.
  - Open verification modal on the new *Tuta absoluta* record.
  - Submit decision as `FIELD_VERIFIED` with notes: *"Confirmed via foliar pinhole examination"*.
  - Show status badge turning green and audit ledger entry recorded in SQLite.
- **WHAT TO SAY:**
  > *"Crucially, automated AI detections alone do not trigger public alerts. They enter our Human Verification ledger, sorted by our composite Review Prioritizer Score. When an entomologist inspects the evidence frame, they record an immutable audit log entry. Only verified records escalate to high-confidence agricultural bulletins."*
- **WHY IT MATTERS:**
  - Closes the human-in-the-loop surveillance loop.
  - Proves compliance with institutional agricultural workflows.

---

### Segment 6: Empirical Research Benchmarks & Edge Resilience (1.5 Minutes)
- **Screen to Show:** **Research Analytics (`/research`)**
- **WHAT TO SHOW:**
  - Section A: Multi-detector comparison (YOLOv8n vs YOLOv11s).
  - Section C: Multi-view analysis (+14.55% Macro F1 gain from lateral views).
  - Section D: 11-threshold OOD curve (100% TNR at $\tau = 0.60$).
  - Section F: 10 Field failure recoveries.
- **WHAT TO SAY:**
  > *"Every metric displayed originates from our 276-image curated dataset evaluated on our held-out India test partition. We rigorously quarantined sessions to guarantee zero data leakage. Our multi-view experiment proved that lateral angles capture diagnostic wing venation, boosting Macro F1 by +14.55%. Furthermore, on our edge software, local SQLite buffering guarantees zero observation loss across 10 distinct field failure modes including 4G dropouts and lens glare."*
- **WHY IT MATTERS:**
  - Direct academic defensibility with experimental numbers.

---

### Segment 7: Transparent Limitations & Conclusion (0.5 Minutes)
- **WHAT TO SAY:**
  > *"In summary, we do not claim InsectSentinel is a finished commercial product. Its current limitations include a prototype dataset scale of 276 images and detector sensitivity limitations on micro-insects against foliage. However, we have successfully validated the complete, reproducible software, ML, and hardware deployment pipeline. Thank you, and we welcome your questions."*
- **WHY IT MATTERS:**
  - Mature scientific self-awareness leaves an outstanding impression on examiners.
