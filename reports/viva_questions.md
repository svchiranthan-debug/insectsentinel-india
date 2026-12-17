# InsectSentinel India — Phase 6O Viva Voce Comprehensive Question & Answer Bank
**Final-Year Engineering Project Viva Preparation**  
*Total Questions:* 44 Detailed Technical Questions & Concise Answers across 9 Disciplines

---

## Category 1: Project & Motivation (5 Questions)

### Q1: Why did you choose insect surveillance as your final-year engineering project?
**Answer:** Agricultural pests cause up to 25–30% yield loss in Indian crops, while invasive predators like the Asian hornet threaten indigenous honey bees (*Apis cerana*). Existing manual scouting and pheromone trap checking are labor-intensive, reactive, and delayed. Building an automated, edge-first surveillance system provides timely early-warning alerts before widespread infestation occurs.

### Q2: What is the primary novelty of InsectSentinel India compared to existing apps like Plantix or iNaturalist?
**Answer:** Plantix and iNaturalist are passive, single-image crowdsourcing apps for farmers with smartphones. InsectSentinel is an **unattended, edge-first, autonomous surveillance infrastructure** combining physical trap optics, local real-time inference, offline SQLite buffering, spatiotemporal moving averages ($Z$-scores), multi-factor risk scoring, and a human entomologist verification audit loop.

### Q3: Why focus specifically on India?
**Answer:** India possesses diverse agro-ecological zones with severe pest pressures (*Tuta absoluta* in tomato, *Spodoptera frugiperda* in maize, desert locusts in Rajasthan) and intermittent rural 4G connectivity. Designing for India requires addressing rugged field conditions, extreme temperatures, cellular dropouts, and low-cost solar hardware budgets.

### Q4: Why multi-species surveillance rather than a single pest detector?
**Answer:** Traps in open fields attract diverse arthropods simultaneously—including beneficial pollinators (*Apis cerana*), predators (*Chrysoperla carnea*), invasive pests, and harmless non-targets. A single-pest detector causes false alarms whenever a non-target insect lands, leading to unnecessary chemical spraying. Multi-species classification with OOD filtering ensures ecological discrimination.

### Q5: Why not just use existing public APIs like Google Cloud Vision or Clarifai?
**Answer:** Commercial cloud APIs lack fine-grained entomological taxonomies for Indian pests, require constant high-bandwidth internet (unviable in rural fields), incur prohibitive recurring cloud subscription costs, and cannot execute local edge inferencing in remote farm stations.

---

## Category 2: Machine Learning Architecture & Computer Vision (10 Questions)

### Q6: Why did you adopt a two-stage detection + classification pipeline rather than end-to-end classification?
**Answer:** Trap inspection cameras capture a wide field-of-view where insects occupy only a small fraction (e.g. 5–15%) of the image against white PTFE ramps or foliage. A two-stage pipeline uses a high-recall YOLO detector to locate and crop regions of interest, and a specialized classifier (EfficientNet-B0) to perform fine-grained morphological feature extraction on normalized crops.

### Q7: Why choose YOLOv8n as the active edge baseline detector?
**Answer:** YOLOv8n has a minimal footprint (3.01M parameters, 5.92MB weights) and achieves 11.06ms inference under ONNX Runtime on CPU (90.4 FPS), fitting well within the thermal and memory constraints of a Raspberry Pi 5.

### Q8: What is mAP@50 and mAP@50-95?
**Answer:** mAP (Mean Average Precision) measures object detection accuracy. mAP@50 is the mean AP calculated at an Intersection-over-Union (IoU) threshold of 0.50. mAP@50-95 averages the AP across 10 IoU thresholds from 0.50 to 0.95 in steps of 0.05, rewarding precise bounding box localization.

### Q9: Why is YOLOv8n's mAP@50 relatively low (9.86%) on the held-out India test set?
**Answer:** Three main reasons: (1) Extreme scale variation—micro-pests like *Tuta absoluta* (~5mm) occupy very few pixels; (2) Cluttered, unstructured field backgrounds; (3) Strict zero-leakage held-out testing on unseen Indian farm observation sessions without fine-tuning on test specimens. YOLOv11s achieved 42.00% mAP@50 on the same partition.

### Q10: Why did you choose EfficientNet-B0 over MobileNetV3 for species classification?
**Answer:** While MobileNetV3 is slightly lighter (1.53M vs 4.02M params), its accuracy collapsed to 16.67% on complex natural field backgrounds. EfficientNet-B0 uses compound scaling (depth, width, resolution) and inverted residual blocks with squeeze-and-excitation, achieving 78.57% top-1 accuracy and 63.41% weighted Macro F1.

### Q11: What is Out-of-Distribution (OOD) rejection and why is it necessary?
**Answer:** Standard softmax classifiers assume a closed world: they force any input into one of the known training classes with probabilities summing to 1.0. When an uncataloged moth, spider, or debris enters the trap, the model would misclassify it as a dangerous pest. OOD rejection filters low-confidence predictions ($\tau < 0.60$) to `UNKNOWN / UNCERTAIN` to prevent false alarms.

### Q12: Why was $\tau = 0.60$ chosen as the empirical threshold?
**Answer:** Across an 11-threshold sweep ($\tau \in [0.40, 0.90]$) evaluated against 42 known pests and 24 non-target arthropods, $\tau = 0.60$ achieved the optimal balanced operating point: **100.0% rejection of unknown non-targets (TNR)** and **92.9% retention of known agricultural pests (TPR)** with zero false accepts.

### Q13: What is multi-view learning and how does it help in insect identification?
**Answer:** Insects are three-dimensional organisms whose diagnostic features vary by angle. For example, dorsal views show wing venation and thoracic patterns, while lateral views show leg spines, ovipositor structure, and abdominal banding. Training on mixed multi-view data improved Macro F1 by **+14.55%** over dorsal-only models.

### Q14: How does class-weighted loss improve classifier performance?
**Answer:** In nature and datasets, common species outnumber rare or seasonal pests. Class-weighted cross-entropy assigns higher loss penalties to underrepresented classes inversely proportional to class frequency ($w_c = \frac{N}{K \cdot N_c}$). This prevented the model from collapsing to majority classes, boosting Macro F1 by +3.12%.

### Q15: Did you consider vision transformers (ViTs)?
**Answer:** ViTs (e.g. ViT-Base, Swin) require tens of millions of parameters and significant FLOPs, resulting in high latency and power draw on ARM CPU edge boards without dedicated NPU acceleration. EfficientNet-B0 provided the optimal trade-off of accuracy and edge efficiency.

---

## Category 3: Dataset Integrity & Leakage Prevention (5 Questions)

### Q16: How large is the curated dataset?
**Answer:** 276 validated images with normalized bounding boxes, partitioned into Global Reference Data (99 images), India Field Data (153 images), and Out-of-Distribution Data (24 images).

### Q17: What is data leakage and how did you mathematically prevent it?
**Answer:** Data leakage occurs when test data features leak into the training process. In insect monitoring, taking burst shots or multi-angle photos of the same specimen produces nearly identical backgrounds and lighting. We partitioned our dataset strictly on `session_id`. All images from the same physical capture session were quarantined into the same split, ensuring zero session overlap across train, validation, and test.

### Q18: Why did you hold out the Indian field test dataset?
**Answer:** Evaluating models only on random i.i.d. splits overestimates generalization. Holding out an entire geographic partition (`test_india.json`, 15 unique field sessions) tests how the model performs on unseen specimens in real-world Indian agricultural environments.

### Q19: Did you perform duplicate detection?
**Answer:** Yes, via `scripts/audit_dataset_quality.py`. Every image was verified using SHA-256 cryptographic hashing, confirming 276 unique hashes across 276 files with zero collisions.

### Q20: What are the main dataset limitations?
**Answer:** 276 images is an academic prototype scale. While sufficient for proof-of-concept validation, production agricultural deployment across 15 agro-climatic zones will require seasonal data expansion into thousands of specimens.

---

## Category 4: Spatial Analytics & Geospatial Clustering (4 Questions)

### Q21: Why did you use DBSCAN instead of K-Means for spatial clustering?
**Answer:** K-Means requires specifying the number of clusters $K$ in advance, assumes spherical clusters of equal size, and cannot handle arbitrary noise. DBSCAN (Density-Based Spatial Clustering of Applications with Noise) automatically discovers the number of clusters based on density and identifies isolated single detections as noise rather than forcing them into clusters.

### Q22: What is epsilon ($\varepsilon$) and why is it set to 35–45 km?
**Answer:** Epsilon is the maximum physical distance between two observations to be considered in the same neighborhood. 35–45 km corresponds to the regional dispersal range of major flying pests (*Spodoptera frugiperda*, *Helicoverpa armigera*) across adjacent rural taluks or district blocks.

### Q23: Why is the Haversine metric required instead of Euclidean distance?
**Answer:** GPS coordinates (latitude and longitude) lie on a spherical earth. Euclidean distance assumes a flat Cartesian plane, producing significant distortion over regional distances. Haversine calculates true great-circle distance accounting for earth's curvature.

### Q24: What does a spatial hotspot mean in InsectSentinel?
**Answer:** A spatial hotspot indicates a localized geographic cluster of co-located detections exceeding the density threshold (`min_samples = 3`). It indicates potential regional pest pressure across contiguous farmland.

---

## Category 5: Temporal Analytics & Anomaly Detection (4 Questions)

### Q25: Why calculate both 7-day and 30-day moving averages?
**Answer:** The 7-day moving average captures short-term biological activity and emergence waves, while the 30-day window establishes a smoothed historical baseline mean ($\mu$) and standard deviation ($\sigma$) to control for weekly fluctuations.

### Q26: What is a $Z$-score and what formula do you use?
**Answer:** A $Z$-score measures how many standard deviations an observation count $X$ deviates from the baseline mean: $Z = \frac{X - \mu}{\sigma}$. It standardizes surge intensity across different species regardless of baseline abundance.

### Q27: Why set the surge threshold at $Z \ge 2.5$?
**Answer:** Under a normal distribution, $Z \ge 2.5$ corresponds to approximately the 99.4th percentile (a probability $< 0.006$), ensuring that only statistically significant population spikes trigger alerts, suppressing routine ecological noise.

### Q28: How does the system handle seasonality?
**Answer:** Moving averages adapt dynamically as the baseline shifts across seasons. Furthermore, degree-day biological thresholds can be cross-referenced with temperature telemetry to distinguish seasonal pest emergence from anomalous surges.

---

## Category 6: Explainable Risk Engine (4 Questions)

### Q29: How is the composite Risk Score calculated?
**Answer:** Using a calibrated 5-factor mathematical formula:
$$\text{Risk Score} = 0.25 \cdot C_{\text{species}} + 0.25 \cdot C_{\text{activity}} + 0.20 \cdot C_{\text{frequency}} + 0.20 \cdot C_{\text{trend}} + 0.10 \cdot C_{\text{spatial}}$$
where each component is normalized between 0 and 100.

### Q30: Why are these specific weights assigned?
**Answer:** Inherent species destructiveness ($w_1 = 0.25$) and current activity volume ($w_2 = 0.25$) represent immediate pest danger (50% combined). Temporal surge velocity ($w_4 = 0.20$) and daily frequency ($w_3 = 0.20$) represent exponential outbreak trajectory (40% combined). Spatial concentration ($w_5 = 0.10$) adds localized density context.

### Q31: Does an AI detection confirm an agricultural infestation?
**Answer:** **No.** As our strict scientific integrity guidelines enforce, the system detects observations and surveillance priorities. It **never claims** that an automated detection proves infestation, which requires manual field scouting and leaf examination by agricultural officers.

### Q32: What are the alert risk tiers?
**Answer:** Four tiers: `LOW` ($< 35$), `MODERATE` ($35–65$), `HIGH` ($65–85$), and `CRITICAL` ($> 85$). Alerts at `HIGH` and `CRITICAL` trigger automated early-warning notifications to registered KVK officers.

---

## Category 7: Edge Engineering & Field Resilience (5 Questions)

### Q33: Why Raspberry Pi 5 instead of a micro-controller like ESP32-CAM?
**Answer:** ESP32 microcontrollers have only a few megabytes of RAM and lack vector/SIMD units, making them incapable of running modern deep object detectors like YOLO at acceptable latency. The Raspberry Pi 5 provides a quad-core 2.4GHz ARM Cortex-A76 processor with 8GB RAM, capable of running local YOLO ONNX models at ~90 FPS.

### Q34: What happens when cellular 4G coverage disappears in remote fields?
**Answer:** The edge station never drops detections. Detections and evidence frames are committed to a local SQLite buffer (`edge_buffer.db`). The sync manager enters exponential backoff (2s $\rightarrow$ 60s) and automatically flushes the queue in batches once network connectivity restores.

### Q35: How do you prevent duplicate observations on network reconnection?
**Answer:** Every buffered observation is tagged with a unique cryptographic `local_id` (station ID + high-precision millisecond timestamp). The central database enforces a unique constraint on `local_id`, silently ignoring duplicate replay packets.

### Q36: What happens if the camera lens gets occluded by rain or dirt?
**Answer:** The optical capture service evaluates image variance and mean brightness. If a frame is occluded or corrupted, the system logs a hardware fault, quarantines the frame, and notifies central telemetry without crashing the surveillance loop.

### Q37: How is the physical station powered?
**Answer:** A 50W Monocrystalline solar panel connected via an MPPT charge controller to a 12V 20Ah (240Wh) LiFePO4 battery. Given a Raspberry Pi 5 average power draw of ~5W, the battery provides 48 hours of autonomous operation during continuous monsoon overcast conditions.

---

## Category 8: System Architecture & Database (5 Questions)

### Q38: Why FastAPI for the backend?
**Answer:** FastAPI provides native asynchronous request handling (ASGI), automatic OpenAPI/Swagger documentation, and high-performance Pydantic type validation.

### Q39: Why SQLite instead of PostgreSQL for this prototype?
**Answer:** SQLite is self-contained, zero-configuration, serverless, and stores data in a single file (`insectsentinel.db`). This makes the entire platform fully portable, reproducible, and easy to demonstrate during viva examination without external database daemon dependencies.

### Q40: How does the Human Verification loop work?
**Answer:** When early-warning alerts are generated, unreviewed observations enter the Verification queue. An entomologist reviews the bounding box, species crop, and telemetry, and records an immutable decision (`FIELD_VERIFIED`, `FALSE_ALERT`, or `UNCERTAIN`) into `verification_logs`.

### Q41: How does the Review Prioritizer score observations?
**Answer:** It computes a composite 0–100 score prioritizing observations with high risk level (25%), rapid surge trend (20%), spatial clustering (20%), classifier boundary uncertainty (15%), OOD threshold proximity (10%), and repeat unverified flags (10%).

### Q42: Is the backend scalable to hundreds of field stations?
**Answer:** Yes. FastAPI's asynchronous endpoints handle high concurrency. For production scaling, the SQLite backend can be seamlessly migrated to PostgreSQL with PostGIS for spatial queries, and observations can be ingested through an Apache Kafka or MQTT message broker.

---

## Category 9: Limitations & Future Work (2 Questions)

### Q43: What is the single biggest technical limitation of the current prototype?
**Answer:** The prototype has not yet been soaked in long-term physical outdoor field operation on actual Raspberry Pi 5 hardware in rural weather conditions. Host Apple M2 CPU was used as an edge proxy during development, and the dataset needs seasonal expansion.

### Q44: What are the three most important next steps for future work?
**Answer:** (1) Physical pilot deployment of 5 field stations across Karnataka horticultural corridors; (2) Seasonal dataset expansion targeting 10,000+ field images; (3) Hardware NPU acceleration using Hailo-8 or Google Coral M.2 accelerators to reduce edge power consumption below 2.5W.
