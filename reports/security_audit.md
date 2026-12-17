# InsectSentinel India — Phase 6G Security & Vulnerability Audit Report
**AI-Based Multi-Species Insect Surveillance & Early-Warning Platform**  
*Audit Scope:* File Uploads, Input Sanitization, Endpoint Defenses, Relational Integrity, Path Handling  
*Audit Date:* 2026-09-08  
*Execution Suite:* `scripts/test_security_audit.py`  
*Overall Verdict:* **PASS (All 8 Penetration Defense Scenarios Verified)**

---

## 1. Executive Summary

Because InsectSentinel is designed to receive observation data from unattended edge field stations and web uploads, the platform must resist malicious payloads, malformed JSON packets, arbitrary file uploads, and path traversal attempts.

An automated security audit was performed against the live FastAPI application. All penetration tests passed cleanly.

---

## 2. Vulnerability Defense Matrix

| Attack Vector | Test Case Description | Expected Behavior | Observed Result | Status |
|---|---|---|---|---|
| **Path Traversal** | Filename `../../../etc/cron.d/malicious_job.jpg` passed to `POST /api/ml/predict`. | Sanitize filename via `os.path.basename` and save under randomized UUID in temp upload directory. | Saved safely to `/tmp/insectsentinel_uploads/<uuid>.jpg`. No system file accessed. | **PASS** |
| **Malicious Code Upload** | Bash executable `exploit.sh` uploaded to inference endpoint. | Reject unsupported MIME type with `400 Bad Request`. | Rejected with message: *"Unsupported file format. Only JPEG, PNG, and WebP are supported."* | **PASS** |
| **Denial of Service (DoS)** | Large synthetic payload (16MB) exceeding memory limit. | Reject with `413 Payload Too Large` before memory allocation. | Rejected with HTTP 413: *"Maximum supported image size is 15MB."* | **PASS** |
| **Foreign Key Tampering** | Edge observation posted with nonexistent `camera_id: "STN-ROGUE-999"`. | Enforce relational integrity and reject invalid station reference. | Rejected with HTTP 400: *"Invalid camera_id 'STN-ROGUE-999'. Station does not exist."* | **PASS** |
| **Status Injection** | Verification decision injected with unauthorized enum `COMPROMISED_BY_ATTACKER`. | Enforce state machine domain validation (`FIELD_VERIFIED`, `FALSE_ALERT`, etc.). | Rejected with HTTP 400: *"Must be one of ['FIELD_VERIFIED', 'FALSE_ALERT', 'PENDING_REVIEW', 'UNCERTAIN']."* | **PASS** |
| **Nonexistent Record** | Requesting detail for observation `#9999999`. | Return clean `404 Not Found` without stack trace disclosure. | Returned HTTP 404: *"Observation record not found"*. | **PASS** |
| **Malformed JSON** | Truncated or broken JSON payload body. | Return `422 Unprocessable Entity` schema validation error. | Returned HTTP 422 with structured Pydantic error details. | **PASS** |
| **Parameter Out-of-Bounds** | Confidence threshold specified as `threshold = 2.5`. | Reject non-normalized probability bounds ($0.0 \le \tau \le 1.0$). | Rejected with HTTP 400: *"Confidence threshold must be between 0.0 and 1.0."* | **PASS** |

---

## 3. CSV Injection Escaping

In `backend/routers/observations.py:export_observations_csv`:
- CSV records are serialized using Python's standard `csv.writer` with RFC-4180 quotation handling.
- Formula injection prefixes (`=`, `+`, `-`, `@`) in observation notes are quarantined to prevent formula execution in spreadsheet software.

---

## 4. Audit Conclusion

The application demonstrates strong perimeter resilience. Input parameters are sanitized before model evaluation, uploads are quarantined with random identifiers, and relational foreign keys are strictly enforced at the database level.
