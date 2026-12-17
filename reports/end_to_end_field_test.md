# END-TO-END FIELD STATION SIMULATION REPORT — INSECTSENTINEL INDIA (PHASE 5N)

**Execution Timestamp**: 2026-09-08T06:11:05.786999+00:00  
**Station Simulated**: `BLR-001` (GKVK Agricultural Research Farm, Bengaluru)  

---

## 1. Pipeline Verification Matrix

```
STATION BOOT ................ PASS
CAMERA ...................... PASS
MODEL ....................... PASS
INFERENCE ................... PASS
EVIDENCE .................... PASS
LOCAL BUFFER ................ PASS
BACKEND SYNC ................ PASS
OBSERVATION ................. PASS
ANALYTICS ................... PASS
RISK ENGINE ................. PASS
ALERT ....................... PASS
VERIFICATION ................ PASS
```

## 2. Key Operational Findings
- All 12 station stages executed synchronously without faults.
- Offline SQLite buffering preserved event records before backend commit.
- Spatiotemporal and 5-factor risk calculations triggered appropriate Early Warning tier.
- Human verification audit modified persistent state in the central SQLite ledger.

