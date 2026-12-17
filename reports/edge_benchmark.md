# REAL EDGE HARDWARE BENCHMARK REPORT — INSECTSENTINEL INDIA (PHASE 5L)

**Host Hardware Proxy**: `Development Host (arm64 / macOS)`  
**Target Raspberry Pi 5 Status**: `NOT YET BENCHMARKED ON RASPBERRY PI`  
**Model Evaluated**: `YOLOv8n-InsectSentinel` (5.92 MB, 320x320 resolution)  

---

## 1. Latency & Throughput Breakdown

| Pipeline Stage | Median Latency (ms) | P95 Latency (ms) | Percentage of Pipeline |
| :--- | :---: | :---: | :---: |
| **Image Preprocessing** | 2.52 ms | — | 13.3% |
| **YOLOv8n Candidate Detection** | 15.66 ms | — | 82.9% |
| **Crop Extraction & Transforms** | 0.71 ms | — | 3.8% |
| **Total End-to-End Pipeline** | **18.9 ms** | **19.99 ms** | **100.0%** |

**Effective Edge Throughput**: **52.9 FPS** (Continuous frame rate)  
**Process RAM Utilization**: **398.1 MB**  

## 2. Scientific Labeling & Hardware Constraints

> [!WARNING]
> **Hardware Honesty Statement**: All benchmark figures above were measured on the host workstation CPU as an edge-proxy demonstration.
> The real field hardware (Raspberry Pi 5 8GB) is currently labeled **NOT YET BENCHMARKED ON RASPBERRY PI**.
> Estimated Raspberry Pi 5 CPU throughput is anticipated at approximately 12–16 FPS based on Cortex-A76 core specifications, but no synthetic numbers are presented as empirical results.

