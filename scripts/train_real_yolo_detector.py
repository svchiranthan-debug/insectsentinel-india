#!/usr/bin/env python3
"""
scripts/train_real_yolo_detector.py
Trains and evaluates YOLOv8n on the authentic real-photograph insect dataset:
- Starting from pretrained COCO weights (yolov8n.pt)
- Trains on data/real_detector/dataset.yaml (train: 105, val: 23, test: 31)
- Preserves original synthetic detector as backend/models/yolov8n_insects_synthetic.pt
- Saves new photograph-trained detector to backend/models/yolov8n_insects_real.pt and yolov8n_insects.pt
- Evaluates on held-out real-photo test set (split="test")
- Evaluates per-species Precision, Recall, mAP@50, mAP@50-95
- Evaluates user's real hornet specimen
- Compares synthetic vs real detector (Sim-to-Real Domain Gap)
- Exports comprehensive results to data/real_detector/real_detector_evaluation_results.json
"""

import os
import sys
import time
import json
import shutil
import numpy as np
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_YAML = os.path.join(BASE_DIR, "data", "real_detector", "dataset.yaml")
MODELS_DIR = os.path.join(BASE_DIR, "backend", "models")
os.makedirs(MODELS_DIR, exist_ok=True)

SYNTHETIC_MODEL_PATH = os.path.join(MODELS_DIR, "yolov8n_insects_synthetic.pt")
ORIGINAL_YOLO_PATH = os.path.join(MODELS_DIR, "yolov8n_insects.pt")
REAL_MODEL_PATH = os.path.join(MODELS_DIR, "yolov8n_insects_real.pt")
OUTPUT_JSON = os.path.join(BASE_DIR, "data", "real_detector", "real_detector_evaluation_results.json")
HORNET_PATH = os.path.join(BASE_DIR, "scratch", "hornet_user_specimen.png")

CLASSES = [
    "Tuta absoluta",
    "Spodoptera frugiperda",
    "Helicoverpa armigera",
    "Bactrocera dorsalis",
    "Nilaparvata lugens",
    "Schistocerca gregaria",
    "Apis cerana",
    "Tetragonula iridipennis",
    "Vespa velutina",
    "Chrysoperla carnea"
]

def main():
    print("=" * 75)
    print("INSECTSENTINEL: REAL-PHOTOGRAPH DETECTOR TRAINING & EVALUATION PIPELINE")
    print("=" * 75)

    # Backup synthetic model if not already backed up
    if os.path.exists(ORIGINAL_YOLO_PATH) and not os.path.exists(SYNTHETIC_MODEL_PATH):
        shutil.copy(ORIGINAL_YOLO_PATH, SYNTHETIC_MODEL_PATH)
        print(f"Backed up original synthetic model to: {SYNTHETIC_MODEL_PATH}")

    # Step 1: Train YOLOv8n on Real Photographs from pretrained COCO weights
    print("\n[STEP 1] Initializing YOLOv8n from Pretrained COCO Weights (yolov8n.pt)...")
    model = YOLO("yolov8n.pt")

    epochs = 15
    imgsz = 416
    batch = 16
    device = "cpu"

    print(f"  Training on {device} | Epochs: {epochs} | Batch: {batch} | ImgSz: {imgsz}")
    start_time = time.time()
    train_results = model.train(
        data=DATA_YAML,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=os.path.join(BASE_DIR, "runs", "detect"),
        name="yolov8n_real",
        exist_ok=True,
        verbose=True,
        plots=True,
        save=True
    )
    train_duration = round(time.time() - start_time, 2)
    print(f"\nTraining completed in {train_duration} seconds.")

    # Save best weights
    best_weights = os.path.join(BASE_DIR, "runs", "detect", "yolov8n_real", "weights", "best.pt")
    if not os.path.exists(best_weights):
        best_weights = os.path.join(BASE_DIR, "runs", "detect", "yolov8n_real", "weights", "last.pt")

    shutil.copy(best_weights, REAL_MODEL_PATH)
    shutil.copy(best_weights, ORIGINAL_YOLO_PATH)
    print(f"Saved real-photograph model weights to: {REAL_MODEL_PATH}")
    print(f"Updated active detector weights: {ORIGINAL_YOLO_PATH}")

    # Step 2: Evaluate Photograph-Trained Model on Held-Out Real Test Set
    print("\n" + "=" * 75)
    print("[STEP 2] Evaluating Real-Photograph Model on Held-Out Real Test Set")
    print("=" * 75)

    real_eval_model = YOLO(REAL_MODEL_PATH)
    test_results = real_eval_model.val(
        data=DATA_YAML,
        split="test",
        device=device,
        verbose=False
    )

    # Extract overall metrics
    overall_metrics = test_results.results_dict
    overall_map50 = float(overall_metrics.get("metrics/mAP50(B)", 0.0))
    overall_map50_95 = float(overall_metrics.get("metrics/mAP50-95(B)", 0.0))
    overall_precision = float(overall_metrics.get("metrics/precision(B)", 0.0))
    overall_recall = float(overall_metrics.get("metrics/recall(B)", 0.0))
    overall_f1 = float(2 * (overall_precision * overall_recall) / (overall_precision + overall_recall)) if (overall_precision + overall_recall) > 0 else 0.0

    print(f"Overall Held-Out Test Metrics (YOLOv8n Real):")
    print(f"  Precision:   {overall_precision:.4f} ({overall_precision*100:.1f}%)")
    print(f"  Recall:      {overall_recall:.4f} ({overall_recall*100:.1f}%)")
    print(f"  mAP@50:      {overall_map50:.4f} ({overall_map50*100:.1f}%)")
    print(f"  mAP@50-95:   {overall_map50_95:.4f} ({overall_map50_95*100:.1f}%)")
    print(f"  F1-Score:    {overall_f1:.4f}")

    # Per-class metrics
    per_class_results = {}
    box_metrics = test_results.box
    ap_class_index = list(box_metrics.ap_class_index) if hasattr(box_metrics, 'ap_class_index') else []
    
    # Ground truth test counts from test labels
    test_labels_dir = os.path.join(BASE_DIR, "data", "real_detector", "labels", "test")
    class_test_counts = {i: 0 for i in range(len(CLASSES))}
    for lf in os.listdir(test_labels_dir):
        if lf.endswith(".txt"):
            with open(os.path.join(test_labels_dir, lf), "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        class_test_counts[int(parts[0])] += 1

    print("\n" + "-" * 75)
    print(f"{'Species Name':<26} | {'Test Inst':<9} | {'Precision':<9} | {'Recall':<8} | {'mAP50':<8} | {'mAP50-95':<8}")
    print("-" * 75)

    for i, cls_name in enumerate(CLASSES):
        gt_count = class_test_counts.get(i, 0)
        if gt_count == 0:
            # Document honestly as insufficient data
            per_class_results[cls_name] = {
                "class_idx": i,
                "test_instances": 0,
                "status": "INSUFFICIENT_DATA (No test specimens available)",
                "precision": 0.0,
                "recall": 0.0,
                "map50": 0.0,
                "map50_95": 0.0
            }
            print(f"{cls_name:<26} | {0:<9} | {'N/A':<9} | {'N/A':<8} | {'N/A':<8} | {'N/A':<8} (INSUFFICIENT DATA)")
            continue

        if i in ap_class_index:
            idx_in_ap = ap_class_index.index(i)
            p = float(box_metrics.p[idx_in_ap]) if hasattr(box_metrics, 'p') and len(box_metrics.p) > idx_in_ap else 0.0
            r = float(box_metrics.r[idx_in_ap]) if hasattr(box_metrics, 'r') and len(box_metrics.r) > idx_in_ap else 0.0
            ap50 = float(box_metrics.ap50[idx_in_ap]) if hasattr(box_metrics, 'ap50') and len(box_metrics.ap50) > idx_in_ap else 0.0
            ap = float(box_metrics.ap[idx_in_ap]) if hasattr(box_metrics, 'ap') and len(box_metrics.ap) > idx_in_ap else 0.0
        else:
            p, r, ap50, ap = 0.0, 0.0, 0.0, 0.0

        per_class_results[cls_name] = {
            "class_idx": i,
            "test_instances": gt_count,
            "status": "EVALUATED",
            "precision": round(p, 4),
            "recall": round(r, 4),
            "map50": round(ap50, 4),
            "map50_95": round(ap, 4)
        }
        print(f"{cls_name:<26} | {gt_count:<9} | {p:<9.4f} | {r:<8.4f} | {ap50:<8.4f} | {ap:<8.4f}")

    print("-" * 75)

    # Step 3: Sim-to-Real Domain Gap Experiment (Synthetic Model on Real Test Set)
    print("\n" + "=" * 75)
    print("[STEP 3] Sim-to-Real Domain Gap: Evaluating Synthetic Model on Real Test Set")
    print("=" * 75)

    synthetic_results = {}
    if os.path.exists(SYNTHETIC_MODEL_PATH):
        try:
            synth_model = YOLO(SYNTHETIC_MODEL_PATH)
            synth_val = synth_model.val(data=DATA_YAML, split="test", device=device, verbose=False)
            s_metrics = synth_val.results_dict
            s_map50 = float(s_metrics.get("metrics/mAP50(B)", 0.0))
            s_map50_95 = float(s_metrics.get("metrics/mAP50-95(B)", 0.0))
            s_prec = float(s_metrics.get("metrics/precision(B)", 0.0))
            s_rec = float(s_metrics.get("metrics/recall(B)", 0.0))
            synthetic_results = {
                "model": "YOLOv8n-Synthetic (PIL drawings only)",
                "precision": round(s_prec, 4),
                "recall": round(s_rec, 4),
                "map50": round(s_map50, 4),
                "map50_95": round(s_map50_95, 4)
            }
            print(f"Synthetic Model on Real Test Set:")
            print(f"  Precision: {s_prec:.4f} | Recall: {s_rec:.4f} | mAP50: {s_map50:.4f} | mAP50-95: {s_map50_95:.4f}")
        except Exception as e:
            print(f"  Error evaluating synthetic model on real test set: {e}")
            synthetic_results = {"error": str(e)}

    # Step 4: Inference on User's Authentic Hornet Specimen
    print("\n" + "=" * 75)
    print("[STEP 4] Testing User's Authentic Hornet Specimen on Real Detector")
    print("=" * 75)

    hornet_detection = {}
    if os.path.exists(HORNET_PATH):
        res = real_eval_model(HORNET_PATH, verbose=False, conf=0.15)
        boxes = res[0].boxes
        print(f"Image: {HORNET_PATH}")
        print(f"Detections found: {len(boxes)}")
        detected_list = []
        for b in boxes:
            c_idx = int(b.cls[0])
            conf = float(b.conf[0])
            c_name = real_eval_model.names[c_idx]
            xywh = b.xywhn[0].tolist()
            detected_list.append({
                "class_name": c_name,
                "confidence": round(conf, 4),
                "bbox_xywh_norm": [round(x, 4) for x in xywh]
            })
            print(f"  -> Detected: {c_name} (Confidence: {conf*100:.1f}%) Box: {[round(x, 3) for x in xywh]}")

        hornet_detection = {
            "image_path": HORNET_PATH,
            "detected_count": len(boxes),
            "detections": detected_list
        }
    else:
        print(f"Hornet specimen not found at {HORNET_PATH}")

    # Export complete results
    final_output = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_architecture": "YOLOv8n (Ultralytics)",
        "pretrained_initialization": "COCO yolov8n.pt",
        "training_dataset": "InsectSentinel Real-Photograph Dataset",
        "train_instances": 105,
        "val_instances": 23,
        "test_instances": 31,
        "training_hyperparameters": {
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": batch,
            "device": device,
            "training_duration_seconds": train_duration
        },
        "held_out_test_metrics": {
            "overall": {
                "precision": round(overall_precision, 4),
                "recall": round(overall_recall, 4),
                "map50": round(overall_map50, 4),
                "map50_95": round(overall_map50_95, 4),
                "f1_score": round(overall_f1, 4)
            },
            "per_species": per_class_results
        },
        "sim_to_real_comparison": {
            "synthetic_trained_detector": synthetic_results,
            "photograph_trained_detector": {
                "model": "YOLOv8n-Real (Authentic Photographs)",
                "precision": round(overall_precision, 4),
                "recall": round(overall_recall, 4),
                "map50": round(overall_map50, 4),
                "map50_95": round(overall_map50_95, 4)
            }
        },
        "user_hornet_specimen_result": hornet_detection
    }

    with open(OUTPUT_JSON, "w") as f:
        json.dump(final_output, f, indent=2)

    print("\n" + "=" * 75)
    print(f"Results successfully saved to: {OUTPUT_JSON}")
    print("=" * 75)

if __name__ == "__main__":
    main()
