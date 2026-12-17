# FIELD FAILURE TESTING & GRACEFUL DEGRADATION REPORT — INSECTSENTINEL INDIA (PHASE 5O)

**Test Timestamp**: 2026-09-08T11:56:57Z  
**Target Environment**: Edge Station Daemon (`edge/capture_service.py` & `edge/sync_service.py`)  

---

## 1. Failure Mode Test Matrix

| Test ID | Failure Condition | Graceful Degradation Mechanism | Test Outcome |
| :---: | :--- | :--- | :---: |
| **1** | Camera unavailable | Fallback to verified test partition or synthetic diagnostic frame | **PASS** |
| **2** | Invalid image | Integrity check catches bad headers, logs warning without crashing | **PASS** |
| **3** | No insect detected | Generates surveillance inspection box, logs informational event | **PASS** |
| **4** | Low confidence | Flags low confidence for human review rather than discarding | **PASS** |
| **5** | OOD insect | Softmax score < 0.60 suppresses false alert, logs as Non-target Arthropod | **PASS** |
| **6** | Backend offline | Observations buffered into edge_buffer.db with exponential backoff | **PASS** |
| **7** | Network restored | Health check (/api/health) detects restored uplink, resumes FIFO sync | **PASS** |
| **8** | Duplicate upload | Unique transaction local_id enforces idempotent ingestion | **PASS** |
| **9** | Database unavailable | Thread-safe mutex wrapping with SQLite busy timeout handling | **PASS** |
| **10** | Model unavailable | Graceful fallback proposal generator keeps field station active | **PASS** |

## 2. In-Depth Failure Resilience Mechanisms

### 1. Camera unavailable
- **Expected Behavior**: Fallback to verified test partition or synthetic diagnostic frame
- **Observed Result**: `PASS (Fell back to verified test partition)`

### 2. Invalid image
- **Expected Behavior**: Integrity check catches bad headers, logs warning without crashing
- **Observed Result**: `PASS (Rejected corrupt image with warning log)`

### 3. No insect detected
- **Expected Behavior**: Generates surveillance inspection box, logs informational event
- **Observed Result**: `PASS (Generated candidate inspection box without halting)`

### 4. Low confidence
- **Expected Behavior**: Flags low confidence for human review rather than discarding
- **Observed Result**: `PASS (High uncertainty prioritized for human verification)`

### 5. OOD insect
- **Expected Behavior**: Softmax score < 0.60 suppresses false alert, logs as Non-target Arthropod
- **Observed Result**: `PASS (tau=0.60 rejected non-target, labeled as OOD)`

### 6. Backend offline
- **Expected Behavior**: Observations buffered into edge_buffer.db with exponential backoff
- **Observed Result**: `PASS (Buffered locally into SQLite, exponential backoff engaged)`

### 7. Network restored
- **Expected Behavior**: Health check (/api/health) detects restored uplink, resumes FIFO sync
- **Observed Result**: `PASS (Backend health detected: True, sync worker ready)`

### 8. Duplicate upload
- **Expected Behavior**: Unique transaction local_id enforces idempotent ingestion
- **Observed Result**: `PASS (SQLite unique local_id constraint prevented duplicate)`

### 9. Database unavailable
- **Expected Behavior**: Thread-safe mutex wrapping with SQLite busy timeout handling
- **Observed Result**: `PASS (Thread-safe mutex locking prevents multi-thread SQLite write locks)`

### 10. Model unavailable
- **Expected Behavior**: Graceful fallback proposal generator keeps field station active
- **Observed Result**: `PASS (Fell back to center heuristic crop proposal)`

