#!/usr/bin/env python3
"""
scripts/verify_and_evaluate_real_detector.py

Comprehensive evaluation of real insect detector:
1. Evaluate held-out real test set (overall and per-class P, R, mAP50, mAP50-95).
2. Save confusion matrix and PR curves.
3. Run inference on authentic user hornet specimen across thresholds (conf=0.25 and raw).
4. Visually verify 20 randomly selected annotations (train & test) with bounding-box rendering.
"""

import os
import sys
import json
import random
import shutil
import cv2
import numpy as np
from ultralytics import YOLO

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(BASE_DIR, "backend", "models", "yolov8n_insects.pt")
DATA_YAML = os.path.join(BASE_DIR, "data", "real_detector", "dataset.yaml")
HORNET_PATH = os.path.join(BASE_DIR, "scratch", "hornet_user_specimen.png")
OUTPUT_DIR = os.path.join(BASE_DIR, "reports", "evaluation_artifacts")
VERIFY_DIR = os.path.join(BASE_DIR, "reports", "annotation_visual_verification")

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
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(VERIFY_DIR, exist_ok=True)

    print("=" * 80)
    print("STEP 1: Evaluating Held-Out Real Test Set with YOLOv8n Real Detector")
    print("=" * 80)

    model = YOLO(MODEL_PATH)
    val_results = model.val(
        data=DATA_YAML,
        split="test",
        device="cpu",
        project=os.path.join(BASE_DIR, "runs", "detect"),
        name="test_eval",
        exist_ok=True,
        verbose=True
    )

    # Save plots from val run
    run_save_dir = val_results.save_dir
    print(f"Val output files in: {run_save_dir}")
    for item in ["confusion_matrix.png", "confusion_matrix_normalized.png", "BoxPR_curve.png", "BoxF1_curve.png"]:
        src = os.path.join(run_save_dir, item)
        if os.path.exists(src):
            dst = os.path.join(OUTPUT_DIR, item)
            shutil.copy(src, dst)
            print(f"  Copied {item} -> {dst}")

    # Metrics extraction
    metrics = val_results.results_dict
    overall_p = float(metrics.get("metrics/precision(B)", 0.0))
    overall_r = float(metrics.get("metrics/recall(B)", 0.0))
    overall_map50 = float(metrics.get("metrics/mAP50(B)", 0.0))
    overall_map50_95 = float(metrics.get("metrics/mAP50-95(B)", 0.0))
    overall_f1 = float(2 * (overall_p * overall_r) / (overall_p + overall_r)) if (overall_p + overall_r) > 0 else 0.0

    print("\nOVERALL METRICS (Held-Out Real Test Set):")
    print(f"  Precision:   {overall_p:.4f} ({overall_p*100:.2f}%)")
    print(f"  Recall:      {overall_r:.4f} ({overall_r*100:.2f}%)")
    print(f"  mAP@50:      {overall_map50:.4f} ({overall_map50*100:.2f}%)")
    print(f"  mAP@50-95:   {overall_map50_95:.4f} ({overall_map50_95*100:.2f}%)")
    print(f"  F1-Score:    {overall_f1:.4f}")

    # Per-class metrics
    box_metrics = val_results.box
    ap_class_index = list(box_metrics.ap_class_index) if hasattr(box_metrics, 'ap_class_index') else []

    test_labels_dir = os.path.join(BASE_DIR, "data", "real_detector", "labels", "test")
    class_test_counts = {i: 0 for i in range(len(CLASSES))}
    for lf in os.listdir(test_labels_dir):
        if lf.endswith(".txt"):
            with open(os.path.join(test_labels_dir, lf), "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        class_test_counts[int(parts[0])] += 1

    per_class_results = {}
    print("\n" + "-" * 80)
    print(f"{'Class':<26} | {'Instances':<9} | {'Precision':<9} | {'Recall':<8} | {'mAP50':<8} | {'mAP50-95':<8}")
    print("-" * 80)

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
            map50 = float(box_metrics.ap50[idx]) if hasattr(box_metrics, 'ap50') and len(box_metrics.ap50) > idx else 0.0
            map50_95 = float(box_metrics.ap[idx]) if hasattr(box_metrics, 'ap') and len(box_metrics.ap) > idx else 0.0
        else:
            p, r, map50, map50_95 = 0.0, 0.0, 0.0, 0.0

        per_class_results[cls_name] = {
            "class_idx": i,
            "test_instances": count,
            "status": "EVALUATED",
            "precision": round(p, 4),
            "recall": round(r, 4),
            "map50": round(map50, 4),
            "map50_95": round(map50_95, 4)
        }
        print(f"{cls_name:<26} | {count:<9} | {p:<9.4f} | {r:<8.4f} | {map50:<8.4f} | {map50_95:<8.4f}")
    print("-" * 80)

    # Confusion matrix extraction
    cm_matrix = None
    if hasattr(val_results, 'confusion_matrix') and val_results.confusion_matrix is not None:
        cm = val_results.confusion_matrix
        if hasattr(cm, 'matrix'):
            cm_matrix = cm.matrix.tolist()

    # Step 2: Authentic user hornet specimen inference
    print("\n" + "=" * 80)
    print("STEP 2: Inference on Authentic User Hornet Specimen")
    print("=" * 80)
    print(f"Specimen Image: {HORNET_PATH}")

    # Standard confidence threshold (0.25)
    hornet_res_25 = model(HORNET_PATH, conf=0.25, verbose=False)
    boxes_25 = hornet_res_25[0].boxes
    print(f"\nStandard Threshold (conf=0.25):")
    print(f"  Number of detections: {len(boxes_25)}")
    detections_25_list = []
    for b in boxes_25:
        c_idx = int(b.cls[0])
        conf = float(b.conf[0])
        c_name = model.names[c_idx]
        xywhn = [round(x, 4) for x in b.xywhn[0].tolist()]
        xyxyn = [round(x, 4) for x in b.xyxyn[0].tolist()]
        detections_25_list.append({
            "class_name": c_name,
            "class_idx": c_idx,
            "confidence": conf,
            "bbox_xywh_norm": xywhn,
            "bbox_xyxy_norm": xyxyn
        })
        print(f"  -> Class: {c_name} | Conf: {conf:.4f} | Box (xywhn): {xywhn}")

    # Raw model proposals threshold (conf=0.01)
    hornet_res_01 = model(HORNET_PATH, conf=0.01, verbose=False)
    boxes_01 = hornet_res_01[0].boxes
    print(f"\nRaw Proposals (conf=0.01):")
    print(f"  Number of candidate detections: {len(boxes_01)}")
    detections_01_list = []
    for b in boxes_01:
        c_idx = int(b.cls[0])
        conf = float(b.conf[0])
        c_name = model.names[c_idx]
        xywhn = [round(x, 4) for x in b.xywhn[0].tolist()]
        xyxyn = [round(x, 4) for x in b.xyxyn[0].tolist()]
        detections_01_list.append({
            "class_name": c_name,
            "class_idx": c_idx,
            "confidence": conf,
            "bbox_xywh_norm": xywhn,
            "bbox_xyxy_norm": xyxyn
        })
        print(f"  -> Class: {c_name:<22} | Conf: {conf:.4f} ({conf*100:.2f}%) | Box (xywhn): {xywhn}")

    # Save visual prediction of hornet specimen
    img_bgr = cv2.imread(HORNET_PATH)
    h_img, w_img = img_bgr.shape[:2]
    if len(boxes_01) > 0:
        top_box = boxes_01[0]
        c_idx = int(top_box.cls[0])
        conf = float(top_box.conf[0])
        c_name = model.names[c_idx]
        coords = top_box.xyxy[0].tolist()
        x1, y1, x2, y2 = [int(v) for v in coords]
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 165, 255), 2)
        label_text = f"{c_name} {conf*100:.1f}%"
        cv2.putText(img_bgr, label_text, (x1, max(y1 - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
    hornet_vis_path = os.path.join(OUTPUT_DIR, "hornet_specimen_detection.png")
    cv2.imwrite(hornet_vis_path, img_bgr)
    print(f"Saved hornet detection visualization to: {hornet_vis_path}")

    # Step 3: Visually verify at least 20 randomly selected training/test annotations
    print("\n" + "=" * 80)
    print("STEP 3: Visually Verifying 20 Randomly Selected Annotations (Train & Test)")
    print("=" * 80)

    random.seed(42)  # Deterministic sampling

    all_annotated_samples = []
    for split in ["train", "test"]:
        img_dir = os.path.join(BASE_DIR, "data", "real_detector", "images", split)
        lbl_dir = os.path.join(BASE_DIR, "data", "real_detector", "labels", split)
        for img_name in sorted(os.listdir(img_dir)):
            if img_name.lower().endswith((".jpg", ".jpeg", ".png")):
                lbl_name = os.path.splitext(img_name)[0] + ".txt"
                lbl_path = os.path.join(lbl_dir, lbl_name)
                if os.path.exists(lbl_path):
                    with open(lbl_path, "r") as f:
                        lines = [l.strip() for l in f if l.strip()]
                    if lines:  # Has annotations
                        all_annotated_samples.append({
                            "split": split,
                            "image_name": img_name,
                            "image_path": os.path.join(img_dir, img_name),
                            "label_path": lbl_path,
                            "annotations": lines
                        })

    print(f"Total available annotated samples: {len(all_annotated_samples)}")
    selected_20 = random.sample(all_annotated_samples, 20)

    verification_records = []
    print("\n" + "-" * 105)
    print(f"{'#':<3} | {'Split':<5} | {'Image Filename':<32} | {'Class':<22} | {'Box xywhn':<26} | {'Coverage %'}")
    print("-" * 105)

    for idx, sample in enumerate(selected_20, 1):
        img = cv2.imread(sample["image_path"])
        ih, iw = img.shape[:2]

        box_summaries = []
        for line in sample["annotations"]:
            parts = line.split()
            c_idx = int(parts[0])
            xc, yc, w, h = [float(v) for v in parts[1:5]]
            cls_name = CLASSES[c_idx] if c_idx < len(CLASSES) else f"class_{c_idx}"

            # Pixel coords
            xmin = int((xc - w / 2) * iw)
            ymin = int((yc - h / 2) * ih)
            xmax = int((xc + w / 2) * iw)
            ymax = int((yc + h / 2) * ih)
            xmin, ymin = max(0, xmin), max(0, ymin)
            xmax, ymax = min(iw - 1, xmax), min(ih - 1, ymax)

            area_pct = (w * h) * 100

            # Draw box on image
            cv2.rectangle(img, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
            lbl_str = f"{cls_name} ({w:.2f}x{h:.2f})"
            cv2.putText(img, lbl_str, (xmin, max(ymin - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            box_summaries.append({
                "class_name": cls_name,
                "class_idx": c_idx,
                "xywhn": [round(xc, 3), round(yc, 3), round(w, 3), round(h, 3)],
                "pixel_box": [xmin, ymin, xmax, ymax],
                "area_percentage": round(area_pct, 1)
            })

        # Save annotated image
        out_name = f"verify_{idx:02d}_{sample['split']}_{sample['image_name']}"
        out_path = os.path.join(VERIFY_DIR, out_name)
        cv2.imwrite(out_path, img)

        primary_box = box_summaries[0]
        box_str = f"[{primary_box['xywhn'][0]}, {primary_box['xywhn'][1]}, {primary_box['xywhn'][2]}, {primary_box['xywhn'][3]}]"
        print(f"{idx:<3} | {sample['split']:<5} | {sample['image_name']:<32} | {primary_box['class_name']:<22} | {box_str:<26} | {primary_box['area_percentage']}%")

        verification_records.append({
            "sample_id": idx,
            "split": sample["split"],
            "image_name": sample["image_name"],
            "saved_visualization": out_name,
            "image_dims": {"width": iw, "height": ih},
            "boxes": box_summaries
        })

    print("-" * 105)

    # Save comprehensive evaluation output JSON
    eval_data = {
        "evaluation_summary": {
            "model_path": MODEL_PATH,
            "split_evaluated": "test",
            "overall_metrics": {
                "precision": round(overall_p, 4),
                "recall": round(overall_r, 4),
                "map50": round(overall_map50, 4),
                "map50_95": round(overall_map50_95, 4),
                "f1_score": round(overall_f1, 4)
            },
            "per_class_metrics": per_class_results
        },
        "confusion_matrix": cm_matrix,
        "authentic_hornet_specimen": {
            "image": HORNET_PATH,
            "conf_threshold_0_25": {
                "detection_count": len(boxes_25),
                "detections": detections_25_list
            },
            "conf_threshold_0_01": {
                "detection_count": len(boxes_01),
                "detections": detections_01_list
            }
        },
        "visual_verification_20_samples": verification_records
    }

    eval_json_path = os.path.join(OUTPUT_DIR, "detailed_evaluation_report.json")
    with open(eval_json_path, "w") as f:
        json.dump(eval_data, f, indent=2)

    print(f"\nDetailed evaluation results saved to: {eval_json_path}")
    print(f"Visualization images saved to: {VERIFY_DIR}")

if __name__ == "__main__":
    main()
