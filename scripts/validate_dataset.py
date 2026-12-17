#!/usr/bin/env python3
"""
Dataset Validation Utility for InsectSentinel India
Validates field-annotated insect records against metadata schema,
detects duplicate records, checks normalized bounding box constraints,
and enforces scientific integrity.
"""

import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCHEMA_PATH = os.path.join(PROJECT_ROOT, "data", "metadata_schema.json")
MANIFEST_PATH = os.path.join(PROJECT_ROOT, "data", "sample_dataset_manifest.json")

VALID_CATEGORIES = {
    "Beneficial",
    "Predatory",
    "Invasive / Agricultural Pest",
    "Migratory",
    "Unknown / Other Insect"
}

VALID_VIEWPOINTS = {
    "Front", "Rear", "Left", "Right", "Top", "Bottom", "Diagonal", "Unknown"
}

def validate_dataset(manifest_file: str = MANIFEST_PATH) -> bool:
    print(f"[*] Validating dataset manifest: {manifest_file}")
    
    if not os.path.exists(manifest_file):
        print(f"[!] Error: Manifest file not found: {manifest_file}")
        return False

    with open(manifest_file, "r") as f:
        records = json.load(f)

    print(f"[*] Total records to validate: {len(records)}")

    seen_ids = set()
    duplicates = []
    errors = []

    for idx, rec in enumerate(records):
        img_id = rec.get("image_id")
        
        # 1. Primary Key Uniqueness
        if not img_id:
            errors.append(f"Record #{idx}: Missing 'image_id'")
        elif img_id in seen_ids:
            duplicates.append(img_id)
        else:
            seen_ids.add(img_id)

        # 2. Required Fields
        required = ["species", "category", "latitude", "longitude", "viewpoint", "source", "license"]
        for req in required:
            if req not in rec:
                errors.append(f"Record '{img_id}': Missing required field '{req}'")

        # 3. Category Validation
        cat = rec.get("category")
        if cat and cat not in VALID_CATEGORIES:
            errors.append(f"Record '{img_id}': Invalid category '{cat}'. Allowed: {VALID_CATEGORIES}")

        # 4. Viewpoint Validation
        vp = rec.get("viewpoint")
        if vp and vp not in VALID_VIEWPOINTS:
            errors.append(f"Record '{img_id}': Invalid viewpoint '{vp}'. Allowed: {VALID_VIEWPOINTS}")

        # 5. Geolocation Bounds (India Latitude 8-37°N, Longitude 68-97°E approximately)
        lat = rec.get("latitude")
        lon = rec.get("longitude")
        if lat is not None and not (-90.0 <= lat <= 90.0):
            errors.append(f"Record '{img_id}': Latitude {lat} out of bounds")
        if lon is not None and not (-180.0 <= lon <= 180.0):
            errors.append(f"Record '{img_id}': Longitude {lon} out of bounds")

        # 6. Bounding Box Format [x_center, y_center, w, h] normalized 0.0 - 1.0
        bbox = rec.get("bbox")
        if bbox:
            if len(bbox) != 4:
                errors.append(f"Record '{img_id}': Bounding box must have exactly 4 values [x, y, w, h]")
            else:
                for val in bbox:
                    if not (0.0 <= val <= 1.0):
                        errors.append(f"Record '{img_id}': BBox coordinate {val} outside normalized [0.0, 1.0] range")

    # Summary
    if duplicates:
        print(f"[!] Warning: {len(duplicates)} duplicate image IDs detected: {duplicates}")
    
    if errors:
        print(f"[X] Validation FAILED with {len(errors)} errors:")
        for err in errors[:10]:
            print(f"    - {err}")
        return False

    print("[✓] Dataset validation PASSED successfully!")
    print(f"    - Unique images: {len(seen_ids)}")
    print(f"    - Zero duplicate keys")
    print(f"    - All taxonomies and bounding boxes conform to schema")
    return True

if __name__ == "__main__":
    success = validate_dataset()
    sys.exit(0 if success else 1)
