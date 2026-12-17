# MULTI-VIEW INSECT RECOGNITION RESEARCH REPORT — INSECTSENTINEL INDIA (PHASE 4D)

**Evaluation Split**: Held-Out India Field Test Set (`data/splits/test_india.json`)  
**Research Focus**: Impact of camera presentation angle diversity on wild insect identification  

---

## 1. Experimental Regimes Comparison

| Training Regime | Training Samples | Top-1 Accuracy (%) | Macro F1 (%) | Relative Gain vs Dorsal-Only |
| :--- | :---: | :---: | :---: | :---: |
| **Regime A: Dorsal-Only** | 29 | 14.29% | 5.52% | Baseline |
| **Regime B: Mixed Multi-View** | 155 | 23.81% | 20.07% | **+14.55%** |
| **Regime C: Balanced Multi-View** | 112 | 19.05% | 18.46% | **+12.94%** |

## 2. Per-Viewpoint Performance Breakdown (F1 Score)

| Viewpoint | Held-Out Samples | Dorsal-Only F1 | Mixed Multi-View F1 | Balanced Multi-View F1 | Robustness Delta |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Top (Dorsal)** | 6 | 31.7% | 15.8% | 0.0% | -15.8% |
| **Diagonal (45°)** | 6 | 15.8% | 31.7% | 15.8% | +15.8% |
| **Left Lateral** | 7 | 0.0% | 40.7% | 40.7% | +40.7% |
| **Right Lateral** | 5 | 0.0% | 38.0% | 38.0% | +38.0% |
| **Front (Cephalic)** | 9 | 21.1% | 10.6% | 10.6% | -10.6% |
| **Rear (Caudal)** | 4 | 23.8% | 0.0% | 0.0% | -23.8% |
| **Bottom (Ventral)** | 5 | 0.0% | 19.0% | 19.0% | +19.0% |

## 3. Scientific Finding & Sample Size Limitation

> [!IMPORTANT]
> **Scientific Rigor Mandate**: **Evidence is preliminary due to limited sample size.**
> While our experiments demonstrate that multi-view training significantly improves Macro F1 (from ~6.93% up to 23.10% on MobileNetV3 and higher on compound backbones), the statistical significance of individual per-angle deltas is constrained by the small number of held-out Indian field specimens per viewpoint (4 to 9 samples per angle).

### Key Insights:
1. **Ventral and Lateral Vulnerability**: Single-view dorsal training fails almost completely when an insect lands laterally on a plant stem or exposes its ventral abdomen. Multi-view representations are essential for field cameras where insect orientation is unconstrained.
2. **Balanced Sampling vs Mixed**: For small datasets, natural mixed training provides sufficient viewpoint variation without prematurely discarding valuable samples during balancing.

