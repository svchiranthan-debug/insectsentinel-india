#!/usr/bin/env python3
"""
scripts/evaluate_detector_pipeline.py

Independent Evaluation Script for the Improved YOLOv8n Detector and Production Pipeline:
1. Benchmarks Old Detector (v2 baseline) vs New Detector (v3) on the untouched held-out test split.
2. Evaluates specific target specimens:
   - authentic Vespa velutina (real_test_0031.jpg)
   - authentic Apis cerana (real_test_0023.jpg)
   - authentic Tuta absoluta (real_test_0000.jpg)
   - authentic Spodoptera frugiperda (real_test_0004.jpg)
   - authentic Helicoverpa armigera (real_test_0008.jpg)
   - unknown/non-target insect (sample_4_non_target_moth.jpg)
   - scratch/hornet_user_specimen.png
3. Runs the complete production pipeline: YOLO -> crop -> EfficientNet-B0 -> OOD.
4. Produces comparative metrics and JSON report.
"""

import os
import sys
import json
from PIL import Image
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

DATA_YAML = os.path.join(BASE_DIR, "data", "real_detector", "dataset.yaml")
MODELS_DIR = os.path.join(BASE_DIR, "backend", "models")
OLD_DETECTOR_PATH = os.path.join(MODELS_DIR, "yolov8n_insects_v2_baseline.pt")
NEW_DETECTOR_PATH = os.path.join(MODELS_DIR, "yolov8n_insects_v3.pt")
CLASSIFIER_PATH = os.path.join(MODELS_DIR, "efficientnet_b0_insects_real.pth")
HORNET_PATH = os.path.join(BASE_DIR, "scratch", "hornet_user_specimen.png")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

from backend.ml.classifier import RealSpeciesClassifier

def evaluate_test_split(weights_path):
    print(f"\nEvaluating detector weights: {weights_path}")
    model = YOLO(weights_path)
    val_res = model.val(
        data=DATA_YAML,
        split="test",
        device="cpu",
        verbose=False
    )
    m = val_res.results_dict
    p = float(m.get("metrics/precision(B)", 0.0))
    r = float(m.get("metrics/recall(B)", 0.0))
    map50 = float(m.get("metrics/mAP50(B)", 0.0))
    map50_95 = float(m.get("metrics/mAP50-95(B)", 0.0))
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    class_names = list(val_res.names.values())
    per_class = {}
    if hasattr(val_res.box, "p") and hasattr(val_res.box, "r"):
        for i, cname in enumerate(class_names):
            p_val = float(val_res.box.p[i]) if i < len(val_res.box.p) else 0.0
            r_val = float(val_res.box.r[i]) if i < len(val_res.box.r) else 0.0
            ap50_val = float(val_res.box.ap50[i]) if i < len(val_res.box.ap50) else 0.0
            ap_val = float(val_res.box.ap[i]) if i < len(val_res.box.ap) else 0.0
            per_class[cname] = {
                "precision": round(p_val, 4),
                "recall": round(r_val, 4),
                "map50": round(ap50_val, 4),
                "map50_95": round(ap_val, 4)
            }

    return {
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1_score": round(f1, 4),
        "map50": round(map50, 4),
        "map50_95": round(map50_95, 4),
        "per_class": per_class
    }

def detect_single(model, image_path, conf=0.25):
    results = model(image_path, conf=conf, verbose=False)
    detections = []
    for r in results:
        for box in r.boxes:
            coords = box.xyxyn[0].tolist()
            bx = round(coords[0], 3)
            by = round(coords[1], 3)
            bw = round(coords[2] - coords[0], 3)
            bh = round(coords[3] - coords[1], 3)
            c = float(box.conf[0])
            cls_idx = int(box.cls[0])
            cls_name = r.names[cls_idx] if hasattr(r, 'names') else "insect"
            detections.append({
                "class": cls_name,
                "confidence": round(c, 3),
                "bbox": [bx, by, bw, bh]
            })
    return detections

def main():
    print("=" * 115)
    print("INDEPENDENT DETECTOR PIPELINE BENCHMARK (OLD DETECTOR VS. NEW DETECTOR)")
    print("=" * 115)

    # 1. Test Split Benchmarking
    old_test = evaluate_test_split(OLD_DETECTOR_PATH)
    new_test = evaluate_test_split(NEW_DETECTOR_PATH)

    print("\n" + "=" * 80)
    print("OVERALL HELD-OUT REAL TEST SET COMPARISON")
    print("=" * 80)
    print(f"{'Metric':<20} | {'Old Detector (v2)':<20} | {'New Detector (v3)':<20} | {'Change':<10}")
    print("-" * 75)
    for k in ["precision", "recall", "f1_score", "map50", "map50_95"]:
        ov = old_test[k]
        nv = new_test[k]
        diff = nv - ov
        print(f"{k:<20} | {ov:<20.2%} | {nv:<20.2%} | {diff:+10.2%}")

    print("\n" + "=" * 80)
    print("PER-CLASS mAP@50 COMPARISON ON HELD-OUT TEST SET")
    print("=" * 80)
    print(f"{'Class Name':<25} | {'Old mAP50':<15} | {'New mAP50':<15} | {'Change':<10}")
    print("-" * 75)
    for cname in old_test["per_class"]:
        om50 = old_test["per_class"][cname]["map50"]
        nm50 = new_test["per_class"].get(cname, {}).get("map50", 0.0)
        diff = nm50 - om50
        print(f"{cname:<25} | {om50:<15.2%} | {nm50:<15.2%} | {diff:+10.2%}")

    # 2. Specific Specimen Detections
    print("\n" + "=" * 115)
    print("SPECIFIC AUTHENTIC SPECIMENS: OLD VS NEW DETECTOR INFERENCE")
    print("=" * 115)

    test_specimens = [
        ("Vespa velutina", os.path.join(BASE_DIR, "data", "real_detector", "images", "test", "real_test_0031.jpg"), "Dorsal"),
        ("Apis cerana", os.path.join(BASE_DIR, "data", "real_detector", "images", "test", "real_test_0023.jpg"), "Top"),
        ("Tuta absoluta", os.path.join(BASE_DIR, "data", "real_detector", "images", "test", "real_test_0000.jpg"), "Top"),
        ("Spodoptera frugiperda", os.path.join(BASE_DIR, "data", "real_detector", "images", "test", "real_test_0004.jpg"), "Lateral"),
        ("Helicoverpa armigera", os.path.join(BASE_DIR, "data", "real_detector", "images", "test", "real_test_0008.jpg"), "Top"),
        ("Unknown Forest Beetle", os.path.join(BASE_DIR, "data", "demo", "sample_4_non_target_moth.jpg"), "Top"),
        ("User Hornet Specimen", HORNET_PATH, "Top")
    ]

    old_model = YOLO(OLD_DETECTOR_PATH)
    new_model = YOLO(NEW_DETECTOR_PATH)
    classifier = RealSpeciesClassifier(weights_path=CLASSIFIER_PATH)

    specimen_results = []

    print(f"{'Specimen':<22} | {'Old YOLO Detection':<25} | {'New YOLO Detection':<25} | {'New Pipeline Output':<30}")
    print("-" * 115)

    for sp_name, img_path, vp in test_specimens:
        old_dets = detect_single(old_model, img_path, conf=0.15)
        new_dets = detect_single(new_model, img_path, conf=0.15)

        old_str = f"{old_dets[0]['class']} ({old_dets[0]['confidence']:.0%})" if old_dets else "None"
        new_str = f"{new_dets[0]['class']} ({new_dets[0]['confidence']:.0%})" if new_dets else "None"

        # Production pipeline execution using new detector
        if new_dets:
            bx, by, bw, bh = new_dets[0]["bbox"]
        else:
            bx, by, bw, bh = [0.25, 0.25, 0.50, 0.50]

        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            x1, y1 = max(0, int(bx * w)), max(0, int(by * h))
            x2, y2 = min(w, int((bx + bw) * w)), min(h, int((by + bh) * h))
            crop = rgb.crop((x1, y1, x2, y2)) if (x2 - x1 > 10 and y2 - y1 > 10) else rgb

        clf_res = classifier.classify(crop, viewpoint=vp, threshold=0.60)
        final_sp = clf_res["species"]
        conf = clf_res.get("confidence", 0.0)
        is_ood = clf_res.get("is_ood_rejected", False)
        pipe_str = f"{final_sp} ({conf:.1%}) [{'REJECTED' if is_ood else 'ACCEPTED'}]"

        print(f"{sp_name:<22} | {old_str:<25} | {new_str:<25} | {pipe_str:<30}")

        specimen_results.append({
            "specimen": sp_name,
            "old_yolo": old_dets[0] if old_dets else None,
            "new_yolo": new_dets[0] if new_dets else None,
            "pipeline_classification": clf_res
        })

    # Detailed report on user hornet specimen
    print("\n" + "=" * 80)
    print("USER HORNET SPECIMEN: DETAILED INFERENCE AUDIT")
    print("=" * 80)
    hornet_dets_old = detect_single(old_model, HORNET_PATH, conf=0.10)
    hornet_dets_new = detect_single(new_model, HORNET_PATH, conf=0.10)
    print(f"Old Detector detections (conf>=0.10): {hornet_dets_old}")
    print(f"New Detector detections (conf>=0.10): {hornet_dets_new}")

    comparison_report = {
        "old_detector_metrics": old_test,
        "new_detector_metrics": new_test,
        "specimens": specimen_results
    }

    with open(os.path.join(REPORTS_DIR, "detector_comparison_v3.json"), "w") as f:
        json.dump(comparison_report, f, indent=2)

if __name__ == "__main__":
    main()
