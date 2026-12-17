#!/usr/bin/env python3
"""
End-to-End Pipeline Validation Script
Tests complete production pipeline:
YOLO detector -> realistic bbox crop -> RealSpeciesClassifier (Real Weights) -> OOD math
on all demo specimens, OOD beetle, and user hornet specimen.
"""

import os
import sys
import json
from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from backend.ml.detector import RealYOLODetector
from backend.ml.classifier import RealSpeciesClassifier

def main():
    print("=" * 115)
    print("END-TO-END PRODUCTION PIPELINE VALIDATION (REAL YOLO + REAL EFFICIENTNET-B0)")
    print("=" * 115)

    detector = RealYOLODetector()
    classifier = RealSpeciesClassifier()

    print(f"Detector Status:   {detector.get_status()['framework']} ({detector.get_status()['weights_path']})")
    print(f"Classifier Status: {classifier.framework} ({classifier.weights_path})")
    print(f"OOD Confidence Threshold: 0.60 (60.0%) | Max Normalized Entropy: 0.88\n")

    specimens = [
        {"name": "Tuta absoluta", "path": os.path.join(BASE_DIR, "data", "demo", "sample_1_tuta_absoluta.jpg"), "vp": "Top"},
        {"name": "Spodoptera frugiperda", "path": os.path.join(BASE_DIR, "data", "demo", "sample_2_spodoptera_frugiperda.jpg"), "vp": "Lateral"},
        {"name": "Apis cerana indica", "path": os.path.join(BASE_DIR, "data", "demo", "sample_3_apis_cerana.jpg"), "vp": "Top"},
        {"name": "Vespa velutina", "path": os.path.join(BASE_DIR, "data", "real_detector", "images", "test", "real_test_0031.jpg"), "vp": "Dorsal"},
        {"name": "Helicoverpa armigera", "path": os.path.join(BASE_DIR, "data", "real_detector", "images", "test", "real_test_0008.jpg"), "vp": "Top"},
        {"name": "Unknown Forest Beetle", "path": os.path.join(BASE_DIR, "data", "demo", "sample_4_non_target_moth.jpg"), "vp": "Top"},
        {"name": "User Hornet Specimen", "path": os.path.join(BASE_DIR, "scratch", "hornet_user_specimen.png"), "vp": "Top"}
    ]

    print(f"{'Specimen':<24} | {'YOLO Detection':<22} | {'Classifier Pred':<22} | {'Conf':<7} | {'Entropy':<7} | {'OOD Decision'}")
    print("-" * 115)

    e2e_results = []

    for item in specimens:
        name = item["name"]
        p = item["path"]
        vp = item["vp"]

        if not os.path.exists(p):
            print(f"{name:<24} | ERROR: Image not found at {p}")
            continue

        # 1. Detector stage
        detections = detector.detect(p)
        primary = detections[0] if detections else None
        
        if primary:
            yolo_str = f"{primary['proposal']} ({primary['confidence']:.0%})"
            bx, by, bw, bh = primary["bbox"]
        else:
            yolo_str = "No detection (fallback)"
            bx, by, bw, bh = [0.25, 0.25, 0.50, 0.50]

        # 2. Extract bounding crop
        with Image.open(p) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            x1, y1 = max(0, int(bx * w)), max(0, int(by * h))
            x2, y2 = min(w, int((bx + bw) * w)), min(h, int((by + bh) * h))
            if (x2 - x1) > 10 and (y2 - y1) > 10:
                crop = rgb.crop((x1, y1, x2, y2))
            else:
                crop = rgb

        # 3. Classifier stage
        clf_res = classifier.classify(crop, viewpoint=vp, threshold=0.60)

        pred_species = clf_res["species"]
        conf = clf_res.get("confidence", 0.0)
        ent = clf_res.get("entropy", 0.0)
        is_ood = clf_res.get("is_ood_rejected", False)
        
        top1_raw = clf_res["top5"][0]["species"] if clf_res.get("top5") else pred_species

        decision = "REJECTED (OOD)" if is_ood else f"ACCEPTED ({pred_species})"

        print(f"{name:<24} | {yolo_str:<22} | {top1_raw:<22} | {conf:<7.1%} | {ent:<7.2f} | {decision}")

        e2e_results.append({
            "specimen": name,
            "yolo_detection": yolo_str,
            "classifier_prediction": top1_raw,
            "confidence": conf,
            "entropy": ent,
            "ood_decision": decision,
            "is_ood_rejected": is_ood,
            "final_species": pred_species
        })

    print("-" * 115)

    with open(os.path.join(BASE_DIR, "reports", "e2e_pipeline_validation.json"), "w") as f:
        json.dump(e2e_results, f, indent=2)

if __name__ == "__main__":
    main()
