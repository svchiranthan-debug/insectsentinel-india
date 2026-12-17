#!/usr/bin/env python3
"""
scripts/evaluate_detector_v4_pipeline.py

Comprehensive Evaluation of YOLOv8n-v4 vs YOLOv8n-v3:
1. Benchmarks v3 vs v4 on the untouched 40-image held-out real test set.
2. Extracts per-class Precision, Recall, F1, mAP50, and mAP50-95.
3. Evaluates specific test specimens:
   - authentic Vespa (real_test_0031.jpg)
   - authentic Apis (real_test_0023.jpg)
   - Fall Armyworm (real_test_0004.jpg)
   - unknown/non-target (sample_4_non_target_moth.jpg)
   - scratch/hornet_user_specimen.png
4. Examines raw pre-NMS class proposals on scratch/hornet_user_specimen.png.
5. Runs the full production pipeline: YOLO -> crop -> EfficientNet-B0 (Real) -> OOD gate.
6. Saves results to reports/detector_comparison_v4.json.
"""

import os
import sys
import json
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

DATA_YAML = os.path.join(BASE_DIR, "data", "real_detector", "dataset.yaml")
MODELS_DIR = os.path.join(BASE_DIR, "backend", "models")
V3_PATH = os.path.join(MODELS_DIR, "yolov8n_insects_v3.pt")
V4_PATH = os.path.join(MODELS_DIR, "yolov8n_insects_v4.pt")
CLASSIFIER_PATH = os.path.join(MODELS_DIR, "efficientnet_b0_insects_real.pth")
HORNET_PATH = os.path.join(BASE_DIR, "scratch", "hornet_user_specimen.png")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

from backend.ml.classifier import RealSpeciesClassifier

def evaluate_test_split(weights_path):
    print(f"\nEvaluating detector weights on untouched test set: {weights_path}")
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
            f1_val = 2 * p_val * r_val / (p_val + r_val) if (p_val + r_val) > 0 else 0.0
            per_class[cname] = {
                "precision": round(p_val, 4),
                "recall": round(r_val, 4),
                "f1_score": round(f1_val, 4),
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

def evaluate_raw_and_pipeline(model_v3, model_v4, classifier, img_path, specimen_label):
    print(f"\n--- Evaluating Specimen: {specimen_label} ({img_path}) ---")
    img = Image.open(img_path).convert("RGB")
    w, h = img.size

    # 1. v3 detector
    r3 = model_v3(img_path, conf=0.10, verbose=False)[0]
    v3_det = None
    if len(r3.boxes) > 0:
        b = r3.boxes[0]
        cid = int(b.cls[0])
        v3_det = {
            "class": model_v3.names[cid],
            "confidence": round(float(b.conf[0]), 4),
            "bbox": [round(float(x), 4) for x in b.xywhn[0].cpu().numpy()]
        }

    # 2. v4 detector standard
    r4 = model_v4(img_path, conf=0.10, verbose=False)[0]
    v4_det = None
    crop_img = img
    if len(r4.boxes) > 0:
        b = r4.boxes[0]
        cid = int(b.cls[0])
        xyxy = b.xyxy[0].cpu().numpy().astype(int)
        x1, y1, x2, y2 = max(0, xyxy[0]), max(0, xyxy[1]), min(w, xyxy[2]), min(h, xyxy[3])
        if (x2 - x1) > 10 and (y2 - y1) > 10:
            crop_img = img.crop((x1, y1, x2, y2))
        v4_det = {
            "class": model_v4.names[cid],
            "confidence": round(float(b.conf[0]), 4),
            "bbox": [round(float(x), 4) for x in b.xywhn[0].cpu().numpy()],
            "bbox_xyxy": [int(x) for x in xyxy]
        }

    # 3. Raw proposals across all classes for this image in v4 (pre-NMS / low threshold)
    r4_raw = model_v4(img_path, conf=0.001, iou=0.9, verbose=False)[0]
    raw_proposals = {}
    for box in r4_raw.boxes:
        cid = int(box.cls[0])
        cname = model_v4.names[cid]
        cconf = float(box.conf[0])
        if cname not in raw_proposals or cconf > raw_proposals[cname]["conf"]:
            raw_proposals[cname] = {
                "conf": round(cconf, 4),
                "xyxy": [round(float(x), 1) for x in box.xyxy[0].cpu().numpy()]
            }
    ranked_raw = sorted(raw_proposals.items(), key=lambda x: x[1]["conf"], reverse=True)

    # 4. Downstream Real Species Classifier
    pipeline_res = classifier.classify(crop_img, viewpoint="Top", threshold=0.60)

    return {
        "specimen": specimen_label,
        "v3_detector": v3_det,
        "v4_detector": v4_det,
        "v4_raw_proposals": {k: v for k, v in ranked_raw},
        "pipeline_classification": pipeline_res
    }

def main():
    print("=================================================================")
    print("YOLOv8n-v4 vs YOLOv8n-v3 Targeted Biosurveillance Evaluation")
    print("=================================================================")

    v3_metrics = evaluate_test_split(V3_PATH)
    v4_metrics = evaluate_test_split(V4_PATH)

    print("\n--- TEST SET OVERALL METRICS ---")
    print(f"  Precision: v3={v3_metrics['precision']*100:.2f}% | v4={v4_metrics['precision']*100:.2f}% (Delta: {(v4_metrics['precision']-v3_metrics['precision'])*100:+.2f}%)")
    print(f"  Recall:    v3={v3_metrics['recall']*100:.2f}% | v4={v4_metrics['recall']*100:.2f}% (Delta: {(v4_metrics['recall']-v3_metrics['recall'])*100:+.2f}%)")
    print(f"  F1-Score:  v3={v3_metrics['f1_score']*100:.2f}% | v4={v4_metrics['f1_score']*100:.2f}% (Delta: {(v4_metrics['f1_score']-v3_metrics['f1_score'])*100:+.2f}%)")
    print(f"  mAP@50:    v3={v3_metrics['map50']*100:.2f}% | v4={v4_metrics['map50']*100:.2f}% (Delta: {(v4_metrics['map50']-v3_metrics['map50'])*100:+.2f}%)")
    print(f"  mAP50-95:  v3={v3_metrics['map50_95']*100:.2f}% | v4={v4_metrics['map50_95']*100:.2f}% (Delta: {(v4_metrics['map50_95']-v3_metrics['map50_95'])*100:+.2f}%)")

    model_v3 = YOLO(V3_PATH)
    model_v4 = YOLO(V4_PATH)
    classifier = RealSpeciesClassifier(weights_path=CLASSIFIER_PATH)

    specimens_to_test = [
        ("Vespa velutina", os.path.join(BASE_DIR, "data", "real_detector", "images", "test", "real_test_0031.jpg")),
        ("Apis cerana", os.path.join(BASE_DIR, "data", "real_detector", "images", "test", "real_test_0023.jpg")),
        ("Spodoptera frugiperda", os.path.join(BASE_DIR, "data", "real_detector", "images", "test", "real_test_0004.jpg")),
        ("Unknown Forest Beetle", os.path.join(BASE_DIR, "data", "demo", "sample_4_non_target_moth.jpg")),
        ("User Hornet Specimen", HORNET_PATH)
    ]

    specimen_results = []
    for label, path in specimens_to_test:
        if os.path.exists(path):
            res = evaluate_raw_and_pipeline(model_v3, model_v4, classifier, path, label)
            specimen_results.append(res)

    comparison_data = {
        "v3_metrics": v3_metrics,
        "v4_metrics": v4_metrics,
        "specimens": specimen_results
    }

    out_json = os.path.join(REPORTS_DIR, "detector_comparison_v4.json")
    with open(out_json, "w") as f:
        json.dump(comparison_data, f, indent=2)

    print(f"\nSaved complete comparative evaluation data to: {out_json}")

if __name__ == "__main__":
    main()
