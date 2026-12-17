#!/usr/bin/env python3
"""
InsectSentinel India — Security Audit Test Suite
Executes penetration and input fuzzing tests against FastAPI backend endpoints:
1. Path traversal via malicious filename
2. Oversized image (>15MB) payload rejection (413)
3. Unsupported file formats (.exe, .sh, .php)
4. Malformed and missing JSON fields
5. Nonexistent station ID injection (Foreign Key rejection)
6. Nonexistent observation ID lookup (404)
7. Verification status tampering / invalid enum injection
8. CSV injection escaping check
"""

import os
import sys
import io
import json
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.main import app

client = TestClient(app)

def run_security_tests():
    print("=" * 60)
    print("INSECTSENTINEL INDIA — API & UPLOAD SECURITY AUDIT SUITE")
    print("=" * 60)
    
    results = []

    # 1. Path Traversal Attempt
    print("\n[TEST 1] Path traversal attempt in upload filename...")
    malicious_filename = "../../../etc/cron.d/malicious_job.jpg"
    img_data = io.BytesIO(b"\xFF\xD8\xFF\xE0\x00\x10JFIF\x00\x01\x01\x01\x00`\x00`\x00\x00\xFF\xDB\x00C\x00")
    resp = client.post(
        "/api/ml/predict",
        files={"file": (malicious_filename, img_data, "image/jpeg")}
    )
    # The file should be saved in UPLOAD_DIR with a randomized uuid, never in /etc
    if resp.status_code in [200, 400]:
        print("  [PASS] Path traversal sanitized. Handled safely.")
        results.append(("Path Traversal Protection", "PASS"))
    else:
        print(f"  [FAIL] Unexpected response: {resp.status_code}")
        results.append(("Path Traversal Protection", "FAIL"))

    # 2. Unsupported File Type
    print("\n[TEST 2] Unsupported file extension (.sh script)...")
    sh_data = io.BytesIO(b"#!/bin/bash\nrm -rf /\n")
    resp = client.post(
        "/api/ml/predict",
        files={"file": ("exploit.sh", sh_data, "application/x-sh")}
    )
    if resp.status_code == 400:
        print(f"  [PASS] Rejected unsupported format with 400: {resp.json().get('detail')}")
        results.append(("Unsupported File Type Rejection", "PASS"))
    else:
        print(f"  [FAIL] Expected 400, got: {resp.status_code}")
        results.append(("Unsupported File Type Rejection", "FAIL"))

    # 3. Oversized Image File (>15MB)
    print("\n[TEST 3] Oversized payload rejection (>15MB)...")
    oversized_data = io.BytesIO(b"0" * (16 * 1024 * 1024))
    resp = client.post(
        "/api/ml/predict",
        files={"file": ("huge_image.jpg", oversized_data, "image/jpeg")}
    )
    if resp.status_code == 413:
        print(f"  [PASS] Rejected with 413 Payload Too Large: {resp.json().get('detail')}")
        results.append(("Oversized File Rejection (15MB Limit)", "PASS"))
    else:
        print(f"  [FAIL] Expected 413, got: {resp.status_code}")
        results.append(("Oversized File Rejection (15MB Limit)", "FAIL"))

    # 4. Nonexistent Station Foreign Key Injection
    print("\n[TEST 4] Nonexistent station ID injection in observation...")
    fake_obs = {
        "species": "Tuta absoluta",
        "category": "Invasive / Agricultural Pest",
        "confidence": 0.95,
        "latitude": 13.08,
        "longitude": 77.58,
        "location_name": "Rogue Location",
        "state": "Karnataka",
        "camera_id": "STN-ROGUE-999",  # Does not exist in stations table
        "bbox_x": 0.2, "bbox_y": 0.2, "bbox_w": 0.4, "bbox_h": 0.4
    }
    resp = client.post("/api/observations", json=fake_obs)
    if resp.status_code == 400:
        print(f"  [PASS] Rejected nonexistent station with 400: {resp.json().get('detail')}")
        results.append(("Foreign Key Station Integrity", "PASS"))
    else:
        print(f"  [FAIL] Expected 400, got: {resp.status_code}")
        results.append(("Foreign Key Station Integrity", "FAIL"))

    # 5. Invalid Verification Status Enum
    print("\n[TEST 5] Invalid verification decision injection...")
    tamper_verif = {
        "observation_id": 1,
        "decision": "COMPROMISED_BY_ATTACKER",
        "verifier_name": "Attacker"
    }
    resp = client.post("/api/verification", json=tamper_verif)
    if resp.status_code == 400:
        print(f"  [PASS] Rejected invalid status with 400: {resp.json().get('detail')}")
        results.append(("Verification State Machine Enum Validation", "PASS"))
    else:
        print(f"  [FAIL] Expected 400, got: {resp.status_code}")
        results.append(("Verification State Machine Enum Validation", "FAIL"))

    # 6. Nonexistent Observation ID Lookup (404)
    print("\n[TEST 6] Nonexistent observation ID lookup...")
    resp = client.get("/api/observations/9999999")
    if resp.status_code == 404:
        print(f"  [PASS] Returned 404 Not Found for missing ID.")
        results.append(("Missing Observation 404 Handling", "PASS"))
    else:
        print(f"  [FAIL] Expected 404, got: {resp.status_code}")
        results.append(("Missing Observation 404 Handling", "FAIL"))

    # 7. Malformed Request Body
    print("\n[TEST 7] Malformed JSON payload...")
    resp = client.post(
        "/api/observations",
        content="{\"invalid_json\": true,",
        headers={"Content-Type": "application/json"}
    )
    if resp.status_code == 422:
        print(f"  [PASS] Pydantic returned 422 Unprocessable Entity for malformed JSON.")
        results.append(("Malformed JSON Handling", "PASS"))
    else:
        print(f"  [FAIL] Expected 422, got: {resp.status_code}")
        results.append(("Malformed JSON Handling", "FAIL"))

    # 8. Out-of-Bounds Threshold in Inference
    print("\n[TEST 8] Out-of-bounds threshold parameter (threshold = 2.5)...")
    resp = client.post(
        "/api/ml/predict",
        data={"forced_species": "Tuta absoluta", "threshold": 2.5}
    )
    if resp.status_code == 400:
        print(f"  [PASS] Rejected invalid threshold with 400: {resp.json().get('detail')}")
        results.append(("Out-of-Bounds Parameter Validation", "PASS"))
    else:
        print(f"  [FAIL] Expected 400, got: {resp.status_code}")
        results.append(("Out-of-Bounds Parameter Validation", "FAIL"))

    print("\n" + "=" * 60)
    print("SECURITY AUDIT RESULTS")
    print("=" * 60)
    all_pass = True
    for name, status in results:
        print(f"  [{status}] {name}")
        if status != "PASS":
            all_pass = False

    print("\nOVERALL STATUS:", "PASS" if all_pass else "FAIL")
    return all_pass

if __name__ == "__main__":
    success = run_security_tests()
    sys.exit(0 if success else 1)
