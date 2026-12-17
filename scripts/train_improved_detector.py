#!/usr/bin/env python3
"""
scripts/train_improved_detector.py

Trains improved YOLOv8n detector on the enriched real-photograph dataset at 640x640.
Uses pretrained COCO weights, data augmentations, validation monitoring, and early stopping.
Evaluates on the untouched held-out real test set.
Saves improved weights to backend/models/yolov8n_insects_v3.pt and updates active backend/models/yolov8n_insects.pt.
"""

import os
import sys
import json
import time
import shutil
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_YAML = os.path.join(BASE_DIR, "data", "real_detector", "dataset.yaml")
MODELS_DIR = os.path.join(BASE_DIR, "backend", "models")
V3_WEIGHTS_PATH = os.path.join(MODELS_DIR, "yolov8n_insects_v3.pt")
ACTIVE_WEIGHTS_PATH = os.path.join(MODELS_DIR, "yolov8n_insects.pt")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

def main():
    print("=" * 80)
    print("TRAINING IMPROVED YOLOV8N DETECTOR AT 640x640")
    print("=" * 80)

    # Initialize from pretrained COCO weights
    model = YOLO("yolov8n.pt")

    epochs = 30
    patience = 8
    imgsz = 640
    batch = 16
    import torch
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    print(f"Hyperparameters: epochs={epochs}, patience={patience}, imgsz={imgsz}, batch={batch}, device={device}")
    start_time = time.time()

    train_results = model.train(
        data=DATA_YAML,
        epochs=epochs,
        patience=patience,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=os.path.join(BASE_DIR, "runs", "detect"),
        name="yolov8n_real_v3_640",
        exist_ok=True,
        workers=2,
        val=True,
        plots=True,
        verbose=True
    )

    train_duration = round(time.time() - start_time, 2)
    print(f"\nTraining completed in {train_duration} seconds.")

    best_weights = os.path.join(BASE_DIR, "runs", "detect", "yolov8n_real_v3_640", "weights", "best.pt")
    if not os.path.exists(best_weights):
        best_weights = os.path.join(BASE_DIR, "runs", "detect", "yolov8n_real_v3_640", "weights", "last.pt")

    print(f"Best weights found at: {best_weights}")
    shutil.copyfile(best_weights, V3_WEIGHTS_PATH)
    shutil.copyfile(best_weights, ACTIVE_WEIGHTS_PATH)
    print(f"Saved improved detector weights to: {V3_WEIGHTS_PATH}")
    print(f"Updated active detector weights:    {ACTIVE_WEIGHTS_PATH}")

    # Copy plots
    run_dir = os.path.join(BASE_DIR, "runs", "detect", "yolov8n_real_v3_640")
    for f in ["confusion_matrix.png", "confusion_matrix_normalized.png", "BoxPR_curve.png", "BoxF1_curve.png", "results.png"]:
        src = os.path.join(run_dir, f)
        if os.path.exists(src):
            dst = os.path.join(REPORTS_DIR, f"detector_v3_{f}")
            shutil.copyfile(src, dst)
            print(f"  Copied {f} -> {dst}")

    # =========================================================================
    # Held-Out Real Test Set Evaluation
    # =========================================================================
    print("\n" + "=" * 80)
    print("EVALUATING IMPROVED DETECTOR ON HELD-OUT REAL TEST SPLIT")
    print("=" * 80)

    eval_model = YOLO(V3_WEIGHTS_PATH)
    test_results = eval_model.val(
        data=DATA_YAML,
        split="test",
        device="cpu",
        project=os.path.join(BASE_DIR, "runs", "detect"),
        name="val_v3_test",
        exist_ok=True,
        verbose=True
    )

    metrics_dict = test_results.results_dict
    new_p = float(metrics_dict.get("metrics/precision(B)", 0.0))
    new_r = float(metrics_dict.get("metrics/recall(B)", 0.0))
    new_map50 = float(metrics_dict.get("metrics/mAP50(B)", 0.0))
    new_map50_95 = float(metrics_dict.get("metrics/mAP50-95(B)", 0.0))
    new_f1 = 2 * new_p * new_r / (new_p + new_r) if (new_p + new_r) > 0 else 0.0

    print("\nHeld-Out Real Test Set Overall Metrics:")
    print(f"  Precision:   {new_p:.2%}")
    print(f"  Recall:      {new_r:.2%}")
    print(f"  F1-Score:    {new_f1:.2%}")
    print(f"  mAP@50:      {new_map50:.2%}")
    print(f"  mAP@50-95:   {new_map50_95:.2%}")

    # Per-class metrics
    class_names = list(test_results.names.values())
    per_class = {}
    if hasattr(test_results.box, "p") and hasattr(test_results.box, "r"):
        p_per_class = test_results.box.p
        r_per_class = test_results.box.r
        ap50_per_class = test_results.box.ap50
        ap_per_class = test_results.box.ap

        print("\nPer-Class Metrics on Held-out Real Test Set:")
        print(f"{'Class Name':<25} | {'P':<7} | {'R':<7} | {'mAP50':<7} | {'mAP50-95':<7}")
        print("-" * 65)
        for i, cname in enumerate(class_names):
            p_val = float(p_per_class[i]) if i < len(p_per_class) else 0.0
            r_val = float(r_per_class[i]) if i < len(r_per_class) else 0.0
            ap50_val = float(ap50_per_class[i]) if i < len(ap50_per_class) else 0.0
            ap_val = float(ap_per_class[i]) if i < len(ap_per_class) else 0.0
            per_class[cname] = {
                "precision": round(p_val, 4),
                "recall": round(r_val, 4),
                "map50": round(ap50_val, 4),
                "map50_95": round(ap_val, 4)
            }
            print(f"{cname:<25} | {p_val:<7.2%} | {r_val:<7.2%} | {ap50_val:<7.2%} | {ap_val:<7.2%}")

    eval_summary = {
        "overall": {
            "precision": round(new_p, 4),
            "recall": round(new_r, 4),
            "f1_score": round(new_f1, 4),
            "map50": round(new_map50, 4),
            "map50_95": round(new_map50_95, 4),
            "training_duration_seconds": train_duration
        },
        "per_class": per_class
    }

    with open(os.path.join(REPORTS_DIR, "detector_v3_evaluation.json"), "w") as f:
        json.dump(eval_summary, f, indent=2)

if __name__ == "__main__":
    main()
