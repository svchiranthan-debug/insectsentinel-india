#!/usr/bin/env python3
"""
scripts/train_and_evaluate_balanced_detector.py

Trains a new YOLOv8n insect detector on the balanced real-photograph dataset at 640x640
with pretrained COCO weights and early stopping (patience=8).
Evaluates on the held-out real test set (overall and per-class P, R, mAP50, mAP50-95, F1).
Benchmarks against baseline (P 39.81%, R 41.75%, mAP50 36.19%, mAP50-95 21.96%).
Runs inference on scratch/hornet_user_specimen.png at standard conf=0.25.
Saves confusion matrix and complete before-vs-after evaluation report.
"""

import os
import sys
import json
import time
import shutil
import cv2
import numpy as np
from ultralytics import YOLO

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_YAML = os.path.join(BASE_DIR, "data", "real_detector", "dataset.yaml")
MODELS_DIR = os.path.join(BASE_DIR, "backend", "models")
REAL_WEIGHTS_PATH = os.path.join(MODELS_DIR, "yolov8n_insects_real.pt")
ACTIVE_WEIGHTS_PATH = os.path.join(MODELS_DIR, "yolov8n_insects.pt")
HORNET_PATH = os.path.join(BASE_DIR, "scratch", "hornet_user_specimen.png")
OUTPUT_DIR = os.path.join(BASE_DIR, "reports", "evaluation_artifacts")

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

BASELINE_METRICS = {
    "precision": 0.3981,
    "recall": 0.4175,
    "map50": 0.3619,
    "map50_95": 0.2196,
    "f1_score": 0.4076
}

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("=" * 80)
    print("STEP 1: Training YOLOv8n on Balanced Real-Photograph Dataset at 640x640")
    print("=" * 80)

    # Initialize from pretrained COCO weights
    model = YOLO("yolov8n.pt")

    epochs = 30
    patience = 8
    imgsz = 640
    batch = 16
    device = "cpu"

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
        name="yolov8n_real_640",
        exist_ok=True,
        workers=2,
        val=True,
        plots=True,
        verbose=True
    )

    train_duration = round(time.time() - start_time, 2)
    print(f"\nTraining completed in {train_duration} seconds.")

    best_weights = os.path.join(BASE_DIR, "runs", "detect", "yolov8n_real_640", "weights", "best.pt")
    if not os.path.exists(best_weights):
        best_weights = os.path.join(BASE_DIR, "runs", "detect", "yolov8n_real_640", "weights", "last.pt")

    print(f"Best weights found at: {best_weights}")
    shutil.copyfile(best_weights, REAL_WEIGHTS_PATH)
    shutil.copyfile(best_weights, ACTIVE_WEIGHTS_PATH)
    print(f"Updated active detector weights: {ACTIVE_WEIGHTS_PATH}")

    # =========================================================================
    # STEP 2: Complete Evaluation on Held-Out Real Test Set
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 2: Evaluating New Model on Held-Out Real Test Set (split='test')")
    print("=" * 80)

    eval_model = YOLO(REAL_WEIGHTS_PATH)
    test_results = eval_model.val(
        data=DATA_YAML,
        split="test",
        device="cpu",
        project=os.path.join(BASE_DIR, "runs", "detect"),
        name="val_v2_test",
        exist_ok=True,
        verbose=True
    )

    # Copy evaluation plots to reports/evaluation_artifacts/
    val_run_dir = test_results.save_dir
    print(f"Saving evaluation plots from: {val_run_dir}")
    for fname in ["confusion_matrix.png", "confusion_matrix_normalized.png", "BoxPR_curve.png", "BoxF1_curve.png"]:
        src = os.path.join(val_run_dir, fname)
        if os.path.exists(src):
            dst = os.path.join(OUTPUT_DIR, f"v2_{fname}")
            shutil.copyfile(src, dst)
            print(f"  Copied {fname} -> {dst}")

    # Overall metrics
    metrics_dict = test_results.results_dict
    new_p = float(metrics_dict.get("metrics/precision(B)", 0.0))
    new_r = float(metrics_dict.get("metrics/recall(B)", 0.0))
    new_map50 = float(metrics_dict.get("metrics/mAP50(B)", 0.0))
    new_map50_95 = float(metrics_dict.get("metrics/mAP50-95(B)", 0.0))
    new_f1 = float(2 * (new_p * new_r) / (new_p + new_r)) if (new_p + new_r) > 0 else 0.0

    print("\nOVERALL HELD-OUT TEST METRICS (YOLOv8n-Real 640x640):")
    print(f"  Precision:   {new_p:.4f} ({new_p*100:.2f}%)")
    print(f"  Recall:      {new_r:.4f} ({new_r*100:.2f}%)")
    print(f"  mAP@50:      {new_map50:.4f} ({new_map50*100:.2f}%)")
    print(f"  mAP@50-95:   {new_map50_95:.4f} ({new_map50_95*100:.2f}%)")
    print(f"  F1-Score:    {new_f1:.4f}")

    # Per-class metrics
    box_metrics = test_results.box
    ap_class_index = list(box_metrics.ap_class_index) if hasattr(box_metrics, 'ap_class_index') else []

    test_labels_dir = os.path.join(BASE_DIR, "data", "real_detector", "labels", "test")
    class_test_counts = {i: 0 for i in range(len(CLASSES))}
    for lf in os.listdir(test_labels_dir):
        if lf.endswith(".txt"):
            with open(os.path.join(test_labels_dir, lf)) as f:
                for line in f:
                    p = line.strip().split()
                    if p:
                        class_test_counts[int(p[0])] += 1

    per_class_results = {}
    print("\n" + "-" * 85)
    print(f"{'Class':<26} | {'Test Inst':<9} | {'Precision':<9} | {'Recall':<8} | {'mAP50':<8} | {'mAP50-95':<8}")
    print("-" * 85)

    for i, cls_name in enumerate(CLASSES):
        count = class_test_counts.get(i, 0)
        if count == 0:
            per_class_results[cls_name] = {
                "class_idx": i,
                "test_instances": 0,
                "status": "INSUFFICIENT_DATA",
                "precision": 0.0,
                "recall": 0.0,
                "map50": 0.0,
                "map50_95": 0.0
            }
            print(f"{cls_name:<26} | {0:<9} | {'N/A':<9} | {'N/A':<8} | {'N/A':<8} | {'N/A':<8} (INSUFFICIENT DATA)")
            continue

        if i in ap_class_index:
            idx = ap_class_index.index(i)
            p = float(box_metrics.p[idx]) if hasattr(box_metrics, 'p') and len(box_metrics.p) > idx else 0.0
            r = float(box_metrics.r[idx]) if hasattr(box_metrics, 'r') and len(box_metrics.r) > idx else 0.0
            m50 = float(box_metrics.ap50[idx]) if hasattr(box_metrics, 'ap50') and len(box_metrics.ap50) > idx else 0.0
            m = float(box_metrics.ap[idx]) if hasattr(box_metrics, 'ap') and len(box_metrics.ap) > idx else 0.0
        else:
            p, r, m50, m = 0.0, 0.0, 0.0, 0.0

        per_class_results[cls_name] = {
            "class_idx": i,
            "test_instances": count,
            "status": "EVALUATED",
            "precision": round(p, 4),
            "recall": round(r, 4),
            "map50": round(m50, 4),
            "map50_95": round(m, 4)
        }
        print(f"{cls_name:<26} | {count:<9} | {p:<9.4f} | {r:<8.4f} | {m50:<8.4f} | {m:<8.4f}")
    print("-" * 85)

    # Confusion matrix extraction
    cm_matrix = None
    if hasattr(test_results, 'confusion_matrix') and test_results.confusion_matrix is not None:
        if hasattr(test_results.confusion_matrix, 'matrix'):
            cm_matrix = test_results.confusion_matrix.matrix.tolist()

    # =========================================================================
    # STEP 3: Before-vs-After Comparison Table
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 3: Before vs After Comparison (Held-Out Real Test Set)")
    print("=" * 80)
    print(f"{'Metric':<18} | {'Baseline (416x416)':<20} | {'New Model (640x640)':<20} | {'Delta':<12}")
    print("-" * 75)
    for k in ["precision", "recall", "map50", "map50_95", "f1_score"]:
        b_val = BASELINE_METRICS[k]
        n_val = {"precision": new_p, "recall": new_r, "map50": new_map50, "map50_95": new_map50_95, "f1_score": new_f1}[k]
        delta = n_val - b_val
        delta_str = f"{delta*100:+.2f}%" if k != "f1_score" else f"{delta:+.4f}"
        print(f"{k.upper():<18} | {b_val*100:<19.2f}% | {n_val*100:<19.2f}% | {delta_str:<12}")
    print("-" * 75)

    # =========================================================================
    # STEP 4: Inference on Authentic User Hornet Specimen
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 4: Inference on Authentic User Hornet Specimen")
    print("=" * 80)
    print(f"Specimen Image: {HORNET_PATH}")

    hornet_res_25 = eval_model(HORNET_PATH, conf=0.25, verbose=False)
    boxes_25 = hornet_res_25[0].boxes
    print(f"\nStandard Threshold (conf=0.25):")
    print(f"  Number of detections: {len(boxes_25)}")

    hornet_detection_25 = []
    vespa_detected = False
    for b in boxes_25:
        c_idx = int(b.cls[0])
        conf = float(b.conf[0])
        c_name = eval_model.names[c_idx]
        xywhn = [round(x, 4) for x in b.xywhn[0].tolist()]
        xyxyn = [round(x, 4) for x in b.xyxyn[0].tolist()]
        if c_name == "Vespa velutina":
            vespa_detected = True
        hornet_detection_25.append({
            "class_name": c_name,
            "class_idx": c_idx,
            "confidence": round(conf, 4),
            "bbox_xywh_norm": xywhn,
            "bbox_xyxy_norm": xyxyn
        })
        print(f"  -> Detected: {c_name} | Confidence: {conf*100:.2f}% | Box: {xywhn}")

    # Also record raw proposals at conf=0.01
    hornet_res_01 = eval_model(HORNET_PATH, conf=0.01, verbose=False)
    boxes_01 = hornet_res_01[0].boxes
    print(f"\nRaw Proposals (conf=0.01): Total = {len(boxes_01)}")
    hornet_detection_01 = []
    for b in boxes_01[:5]:
        c_idx = int(b.cls[0])
        conf = float(b.conf[0])
        c_name = eval_model.names[c_idx]
        xywhn = [round(x, 4) for x in b.xywhn[0].tolist()]
        hornet_detection_01.append({
            "class_name": c_name,
            "confidence": round(conf, 4),
            "bbox_xywh_norm": xywhn
        })
        print(f"  -> Candidate: {c_name} | Conf: {conf*100:.2f}% | Box: {xywhn}")

    # Draw and save visualization
    img_bgr = cv2.imread(HORNET_PATH)
    if len(boxes_25) > 0:
        for d in hornet_detection_25:
            x1 = int(d["bbox_xyxy_norm"][0] * img_bgr.shape[1])
            y1 = int(d["bbox_xyxy_norm"][1] * img_bgr.shape[0])
            x2 = int(d["bbox_xyxy_norm"][2] * img_bgr.shape[1])
            y2 = int(d["bbox_xyxy_norm"][3] * img_bgr.shape[0])
            cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img_bgr, f"{d['class_name']} {d['confidence']*100:.1f}%", (x1, max(15, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    elif len(boxes_01) > 0:
        top_d = hornet_detection_01[0]
        # Draw top raw proposal
        b0 = boxes_01[0]
        x1, y1, x2, y2 = [int(v) for v in b0.xyxy[0].tolist()]
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 165, 255), 2)
        cv2.putText(img_bgr, f"{top_d['class_name']} {top_d['confidence']*100:.1f}% (raw)", (x1, max(15, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

    hornet_vis_dst = os.path.join(OUTPUT_DIR, "v2_hornet_specimen_detection.png")
    cv2.imwrite(hornet_vis_dst, img_bgr)
    print(f"Saved hornet detection plot to: {hornet_vis_dst}")

    # Export complete results JSON
    report_data = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_architecture": "YOLOv8n (Ultralytics)",
        "training_resolution": "640x640",
        "training_hyperparameters": {
            "epochs": epochs,
            "patience": patience,
            "imgsz": imgsz,
            "batch": batch,
            "device": device,
            "duration_seconds": train_duration
        },
        "dataset": {
            "name": "InsectSentinel Real-Photograph Dataset V2 (Balanced)",
            "total_images": 298,
            "train_images": 218,
            "val_images": 40,
            "test_images": 40
        },
        "held_out_test_metrics": {
            "overall": {
                "precision": round(new_p, 4),
                "recall": round(new_r, 4),
                "map50": round(new_map50, 4),
                "map50_95": round(new_map50_95, 4),
                "f1_score": round(new_f1, 4)
            },
            "per_class": per_class_results
        },
        "baseline_comparison": {
            "baseline": BASELINE_METRICS,
            "new_model": {
                "precision": round(new_p, 4),
                "recall": round(new_r, 4),
                "map50": round(new_map50, 4),
                "map50_95": round(new_map50_95, 4),
                "f1_score": round(new_f1, 4)
            }
        },
        "confusion_matrix": cm_matrix,
        "authentic_hornet_specimen": {
            "conf_0_25": {
                "detected_count": len(boxes_25),
                "vespa_velutina_detected": vespa_detected,
                "detections": hornet_detection_25
            },
            "conf_0_01": {
                "detected_count": len(boxes_01),
                "top_proposals": hornet_detection_01
            }
        }
    }

    report_json_path = os.path.join(OUTPUT_DIR, "detailed_evaluation_report_v2.json")
    with open(report_json_path, "w") as f:
        json.dump(report_data, f, indent=2)

    print(f"\nEvaluation report successfully saved to: {report_json_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
