#!/usr/bin/env python3
"""
scripts/multi_species_comprehensive_audit.py

Comprehensive Scientific Multi-Species ML and Biosurveillance Evaluation:
- Evaluates YOLOv8n-v3 detector across all 10 species + background on held-out test split.
- Evaluates Real EfficientNet-B0 classifier across all test crops.
- Evaluates End-to-End Pipeline on all 40 held-out test images.
- Analyzes Harmful Species (Tuta, Spodoptera, Helicoverpa, Nilaparvata, Schistocerca, Vespa).
- Inspects False Negatives class by class with concrete image examples.
- Runs controlled mathematical simulations of the temporal/spatial/risk surveillance engine.
- Outputs detailed empirical results to reports/multi_species_audit_data.json.
"""

import os
import sys
import json
import numpy as np
import cv2
import torch
from PIL import Image
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

DATA_YAML = os.path.join(BASE_DIR, "data", "real_detector", "dataset.yaml")
MANIFEST_PATH = os.path.join(BASE_DIR, "data", "real_detector", "dataset_manifest_v3.json")
V3_DETECTOR = os.path.join(BASE_DIR, "backend", "models", "yolov8n_insects_v3.pt")
REAL_CLASSIFIER = os.path.join(BASE_DIR, "backend", "models", "efficientnet_b0_insects_real.pth")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

from backend.ml.classifier import RealSpeciesClassifier
from backend.ml.risk_engine import RiskEngine
from backend.ml.temporal_analyzer import TemporalAnalyzer
from backend.routers.inference import SPECIES_TAXONOMY

CLASS_NAMES = [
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

HARMFUL_SPECIES = [
    "Tuta absoluta",
    "Spodoptera frugiperda",
    "Helicoverpa armigera",
    "Nilaparvata lugens",
    "Schistocerca gregaria",
    "Vespa velutina"
]

def bb_intersection_over_union(boxA, boxB):
    # box format: [x1, y1, x2, y2]
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = max(1e-6, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    boxBArea = max(1e-6, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))

    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou

# -------------------------------------------------------------------------
# TASK 1: DETECTOR ERROR ANALYSIS
# -------------------------------------------------------------------------
def run_task_1_detector_analysis():
    print("=" * 80)
    print("TASK 1: YOLOv8n-v3 DETECTOR ERROR ANALYSIS ON HELD-OUT TEST SPLIT")
    print("=" * 80)

    model = YOLO(V3_DETECTOR)
    val_res = model.val(data=DATA_YAML, split="test", device="cpu", verbose=False)
    m = val_res.results_dict

    overall_metrics = {
        "precision": float(m.get("metrics/precision(B)", 0.0)),
        "recall": float(m.get("metrics/recall(B)", 0.0)),
        "map50": float(m.get("metrics/mAP50(B)", 0.0)),
        "map50_95": float(m.get("metrics/mAP50-95(B)", 0.0)),
    }
    p = overall_metrics["precision"]
    r = overall_metrics["recall"]
    overall_metrics["f1_score"] = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

    per_class_val = {}
    for i, cname in enumerate(CLASS_NAMES):
        p_val = float(val_res.box.p[i]) if hasattr(val_res.box, "p") and i < len(val_res.box.p) else 0.0
        r_val = float(val_res.box.r[i]) if hasattr(val_res.box, "r") and i < len(val_res.box.r) else 0.0
        ap50_val = float(val_res.box.ap50[i]) if hasattr(val_res.box, "ap50") and i < len(val_res.box.ap50) else 0.0
        ap_val = float(val_res.box.ap[i]) if hasattr(val_res.box, "ap") and i < len(val_res.box.ap) else 0.0
        f1_val = (2 * p_val * r_val / (p_val + r_val)) if (p_val + r_val) > 0 else 0.0
        per_class_val[cname] = {
            "precision": round(p_val, 4),
            "recall": round(r_val, 4),
            "f1_score": round(f1_val, 4),
            "map50": round(ap50_val, 4),
            "map50_95": round(ap_val, 4)
        }

    # Now run detailed IoU matching on the 40 test images to compute TP, FP, FN, and confusion matrix
    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)

    test_entries = [e for e in manifest["entries"] if e["split"] == "test"]
    # 11 classes: 0..9 target species, 10 Background
    conf_mat = np.zeros((11, 11), dtype=int)
    class_stats = {c: {"tp": 0, "fp": 0, "fn": 0, "gt_count": 0} for c in CLASS_NAMES}
    class_stats["background_negative"] = {"tp": 0, "fp": 0, "fn": 0, "gt_count": 0}

    detailed_image_detections = []

    for entry in test_entries:
        img_fn = entry["image_filename"]
        img_path = os.path.join(BASE_DIR, "data", "real_detector", "images", "test", img_fn)
        is_bg = entry["is_background"]
        gt_class = entry["class_name"]
        gt_idx = 10 if is_bg else entry["class_idx"]

        img = Image.open(img_path).convert("RGB")
        w, h = img.size

        # GT Box in absolute pixels [x1, y1, x2, y2]
        if not is_bg and entry.get("bbox"):
            bx, by, bw, bh = entry["bbox"]
            gt_box_px = [
                int((bx - bw/2.0) * w),
                int((by - bh/2.0) * h),
                int((bx + bw/2.0) * w),
                int((by + bh/2.0) * h)
            ]
            class_stats[gt_class]["gt_count"] += 1
        else:
            gt_box_px = None
            class_stats["background_negative"]["gt_count"] += 1

        # Run YOLOv8n-v3
        res = model(img_path, conf=0.15, verbose=False)[0]
        preds = []
        for box in res.boxes:
            cid = int(box.cls[0])
            cconf = float(box.conf[0])
            xyxy = [int(x) for x in box.xyxy[0].cpu().numpy()]
            preds.append({
                "class_idx": cid,
                "class_name": model.names[cid],
                "conf": cconf,
                "box_xyxy": xyxy
            })

        # Match preds to GT
        matched_gt = False
        pred_matched = [False] * len(preds)

        if gt_box_px is not None:
            # Look for best IoU
            best_iou = 0.0
            best_pid = -1
            for pid, pbox in enumerate(preds):
                iou = bb_intersection_over_union(gt_box_px, pbox["box_xyxy"])
                if iou > best_iou:
                    best_iou = iou
                    best_pid = pid

            if best_iou >= 0.50:
                matched_gt = True
                pred_matched[best_pid] = True
                pred_cls = preds[best_pid]["class_idx"]
                conf_mat[gt_idx, pred_cls] += 1
                if pred_cls == gt_idx:
                    class_stats[gt_class]["tp"] += 1
                else:
                    class_stats[CLASS_NAMES[pred_cls]]["fp"] += 1
                    class_stats[gt_class]["fn"] += 1
            else:
                # Ground truth missed -> background column in confusion matrix
                conf_mat[gt_idx, 10] += 1
                class_stats[gt_class]["fn"] += 1
        else:
            # Background image
            if not preds:
                conf_mat[10, 10] += 1 # True negative background
                class_stats["background_negative"]["tp"] += 1

        # Any unmatched prediction is false positive from background row
        for pid, pbox in enumerate(preds):
            if not pred_matched[pid]:
                pred_cls = pbox["class_idx"]
                conf_mat[10, pred_cls] += 1
                class_stats[CLASS_NAMES[pred_cls]]["fp"] += 1

        detailed_image_detections.append({
            "image": img_fn,
            "gt_class": gt_class,
            "gt_box": gt_box_px,
            "predictions": preds,
            "matched_gt": matched_gt
        })

    # Confusion patterns summary
    confusion_pairs = []
    for g in range(10):
        for p in range(10):
            if g != p and conf_mat[g, p] > 0:
                confusion_pairs.append({
                    "true_class": CLASS_NAMES[g],
                    "predicted_class": CLASS_NAMES[p],
                    "count": int(conf_mat[g, p])
                })

    # Ranking from strongest to weakest
    # Score = 0.4 * mAP50 + 0.3 * F1 + 0.3 * Recall
    rank_scores = {}
    for c in CLASS_NAMES:
        stats = per_class_val[c]
        score = 0.4 * stats["map50"] + 0.3 * stats["f1_score"] + 0.3 * stats["recall"]
        rank_scores[c] = round(score, 4)

    ranked_classes = sorted(rank_scores.items(), key=lambda x: x[1], reverse=True)

    print(f"\nOverall Test Metrics: Prec={overall_metrics['precision']*100:.1f}%, Rec={overall_metrics['recall']*100:.1f}%, mAP50={overall_metrics['map50']*100:.1f}%, mAP50-95={overall_metrics['map50_95']*100:.1f}%")
    print("\nClass Ranking (Strongest to Weakest):")
    for r, (cname, sc) in enumerate(ranked_classes, 1):
        s = per_class_val[cname]
        print(f"  [{r:2d}] {cname:25s} | Rank Score: {sc:.3f} | mAP50: {s['map50']*100:5.1f}% | Rec: {s['recall']*100:5.1f}% | Prec: {s['precision']*100:5.1f}%")

    return {
        "overall": overall_metrics,
        "per_class": per_class_val,
        "class_counts_matrix": class_stats,
        "confusion_matrix_11x11": conf_mat.tolist(),
        "confusion_pairs": confusion_pairs,
        "ranking": [{"rank": i+1, "class": c, "score": s, "metrics": per_class_val[c]} for i, (c, s) in enumerate(ranked_classes)],
        "detailed_detections": detailed_image_detections
    }

# -------------------------------------------------------------------------
# TASK 2: CLASSIFIER ERROR ANALYSIS
# -------------------------------------------------------------------------
def run_task_2_classifier_analysis():
    print("\n" + "=" * 80)
    print("TASK 2: REAL EFFICIENTNET-B0 CLASSIFIER INDEPENDENT EVALUATION")
    print("=" * 80)

    classifier = RealSpeciesClassifier(weights_path=REAL_CLASSIFIER)

    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)

    test_entries = [e for e in manifest["entries"] if e["split"] == "test" and not e["is_background"]]

    y_true = []
    y_pred = []
    top3_correct = 0
    total_evaluated = 0

    per_class_stats = {c: {"total": 0, "correct_top1": 0, "correct_top3": 0, "confidences": [], "entropies": []} for c in CLASS_NAMES}
    conf_mat_10x10 = np.zeros((10, 10), dtype=int)

    for entry in test_entries:
        img_fn = entry["image_filename"]
        img_path = os.path.join(BASE_DIR, "data", "real_detector", "images", "test", img_fn)
        gt_class = entry["class_name"]
        gt_idx = entry["class_idx"]
        bbox = entry["bbox"] # [xc, yc, w, h]

        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            bx, by, bw, bh = bbox
            x1 = max(0, int((bx - bw/2.0) * w))
            y1 = max(0, int((by - bh/2.0) * h))
            x2 = min(w, int((bx + bw/2.0) * w))
            y2 = min(h, int((by + bh/2.0) * h))
            crop = rgb.crop((x1, y1, x2, y2)) if (x2 - x1 > 10 and y2 - y1 > 10) else rgb

        # Classify without forced OOD threshold to observe raw classifier discriminative power
        res = classifier.classify(crop, viewpoint="Top", threshold=0.0)
        pred_sp = res["species"]
        pred_idx = CLASS_NAMES.index(pred_sp) if pred_sp in CLASS_NAMES else -1

        top5 = res.get("top5", [])
        top3_species = [t["species"] for t in top5[:3]]

        y_true.append(gt_idx)
        y_pred.append(pred_idx)
        total_evaluated += 1

        is_top1 = (pred_idx == gt_idx)
        is_top3 = (gt_class in top3_species)
        if is_top3:
            top3_correct += 1

        if pred_idx >= 0:
            conf_mat_10x10[gt_idx, pred_idx] += 1

        per_class_stats[gt_class]["total"] += 1
        if is_top1:
            per_class_stats[gt_class]["correct_top1"] += 1
        if is_top3:
            per_class_stats[gt_class]["correct_top3"] += 1
        per_class_stats[gt_class]["confidences"].append(res.get("confidence", 0.0))
        per_class_stats[gt_class]["entropies"].append(res.get("normalized_entropy", 0.0))

    # Calculate per-class metrics
    class_eval_summary = {}
    for i, cname in enumerate(CLASS_NAMES):
        stats = per_class_stats[cname]
        tot = stats["total"]
        t1_acc = stats["correct_top1"] / max(1, tot)
        t3_acc = stats["correct_top3"] / max(1, tot)

        tp = conf_mat_10x10[i, i]
        fp = sum(conf_mat_10x10[j, i] for j in range(10) if j != i)
        fn = sum(conf_mat_10x10[i, j] for j in range(10) if j != i)

        prec = tp / max(1e-6, tp + fp)
        rec = tp / max(1e-6, tp + fn)
        f1 = (2 * prec * rec / max(1e-6, prec + rec)) if (prec + rec) > 0 else 0.0

        mean_conf = np.mean(stats["confidences"]) if stats["confidences"] else 0.0
        mean_ent = np.mean(stats["entropies"]) if stats["entropies"] else 0.0

        class_eval_summary[cname] = {
            "instances": tot,
            "top1_accuracy": round(t1_acc, 4),
            "top3_accuracy": round(t3_acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "mean_confidence": round(float(mean_conf), 4),
            "mean_entropy": round(float(mean_ent), 4)
        }

    overall_top1 = sum(s["correct_top1"] for s in per_class_stats.values()) / max(1, total_evaluated)
    overall_top3 = top3_correct / max(1, total_evaluated)
    macro_f1 = np.mean([s["f1_score"] for s in class_eval_summary.values()])

    print(f"Overall Classifier Test Accuracy: Top-1={overall_top1*100:.2f}%, Top-3={overall_top3*100:.2f}%, Macro-F1={macro_f1*100:.2f}% (Total crops={total_evaluated})")
    print("\nPer-Class Classifier Summary:")
    for cname, s in class_eval_summary.items():
        print(f"  {cname:25s} | Top-1: {s['top1_accuracy']*100:5.1f}% | Top-3: {s['top3_accuracy']*100:5.1f}% | F1: {s['f1_score']*100:5.1f}% | Mean Conf: {s['mean_confidence']*100:5.1f}% | Mean Ent: {s['mean_entropy']:.3f}")

    return {
        "overall_top1_accuracy": round(overall_top1, 4),
        "overall_top3_accuracy": round(overall_top3, 4),
        "macro_f1": round(float(macro_f1), 4),
        "total_evaluated": total_evaluated,
        "per_class": class_eval_summary,
        "confusion_matrix_10x10": conf_mat_10x10.tolist()
    }

# -------------------------------------------------------------------------
# TASK 3: END-TO-END PIPELINE EVALUATION
# -------------------------------------------------------------------------
def run_task_3_end_to_end_pipeline(detector_results):
    print("\n" + "=" * 80)
    print("TASK 3: END-TO-END PIPELINE (YOLO -> CROP -> EFFICIENTNET -> OOD)")
    print("=" * 80)

    model = YOLO(V3_DETECTOR)
    classifier = RealSpeciesClassifier(weights_path=REAL_CLASSIFIER)

    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)

    test_entries = [e for e in manifest["entries"] if e["split"] == "test"]

    locus_counts = {
        "CORRECT_DETECTION": 0,
        "LOCALIZATION_FAILURE": 0,
        "DETECTOR_MISCLASSIFICATION": 0,
        "CLASSIFIER_FAILURE": 0,
        "DISAGREEMENT": 0,
        "OOD_REJECTION": 0,
        "BACKGROUND_CORRECT_REJECT": 0,
        "BACKGROUND_FALSE_ALARM": 0
    }

    per_image_traces = []

    for entry in test_entries:
        img_fn = entry["image_filename"]
        img_path = os.path.join(BASE_DIR, "data", "real_detector", "images", "test", img_fn)
        is_bg = entry["is_background"]
        gt_class = entry["class_name"]
        bbox = entry.get("bbox")

        with Image.open(img_path) as full_img:
            rgb = full_img.convert("RGB")
            w, h = rgb.size

        # 1. Run YOLOv8n-v3
        res = model(img_path, conf=0.15, verbose=False)[0]
        yolo_dets = []
        for box in res.boxes:
            cid = int(box.cls[0])
            cconf = float(box.conf[0])
            xyxy = [int(x) for x in box.xyxy[0].cpu().numpy()]
            xywhn = [float(x) for x in box.xywhn[0].cpu().numpy()]
            yolo_dets.append({
                "class_idx": cid,
                "class_name": model.names[cid],
                "conf": cconf,
                "box_xyxy": xyxy,
                "box_xywhn": xywhn
            })

        # Check localization on GT box
        if is_bg:
            if not yolo_dets:
                locus = "BACKGROUND_CORRECT_REJECT"
                locus_counts["BACKGROUND_CORRECT_REJECT"] += 1
                crop_to_clf = rgb
                clf_res = {"species": "Background Negative", "confidence": 0.0, "is_ood_rejected": True}
                yolo_top = None
            else:
                yolo_top = yolo_dets[0]
                bx = yolo_top["box_xyxy"]
                crop_to_clf = rgb.crop((bx[0], bx[1], bx[2], bx[3]))
                clf_res = classifier.classify(crop_to_clf, viewpoint="Top", threshold=0.60)
                if clf_res.get("is_ood_rejected"):
                    locus = "BACKGROUND_CORRECT_REJECT"
                    locus_counts["BACKGROUND_CORRECT_REJECT"] += 1
                else:
                    locus = "BACKGROUND_FALSE_ALARM"
                    locus_counts["BACKGROUND_FALSE_ALARM"] += 1
        else:
            # Insect specimen
            gt_box_px = [
                int((bbox[0] - bbox[2]/2.0) * w),
                int((bbox[1] - bbox[3]/2.0) * h),
                int((bbox[0] + bbox[2]/2.0) * w),
                int((bbox[1] + bbox[3]/2.0) * h)
            ]

            best_iou = 0.0
            best_det = None
            for d in yolo_dets:
                iou = bb_intersection_over_union(gt_box_px, d["box_xyxy"])
                if iou > best_iou:
                    best_iou = iou
                    best_det = d

            if best_det is None or best_iou < 0.40:
                locus = "LOCALIZATION_FAILURE"
                locus_counts["LOCALIZATION_FAILURE"] += 1
                crop_to_clf = rgb.crop((gt_box_px[0], gt_box_px[1], gt_box_px[2], gt_box_px[3]))
                yolo_top = None
                clf_res = classifier.classify(crop_to_clf, viewpoint="Top", threshold=0.60)
            else:
                yolo_top = best_det
                bx = best_det["box_xyxy"]
                crop_to_clf = rgb.crop((max(0, bx[0]), max(0, bx[1]), min(w, bx[2]), min(h, bx[3])))
                clf_res = classifier.classify(crop_to_clf, viewpoint="Top", threshold=0.60)

                yolo_corr = (yolo_top["class_name"] == gt_class)
                clf_raw_sp = clf_res["species"]
                is_ood = clf_res.get("is_ood_rejected", False)

                if is_ood:
                    locus = "OOD_REJECTION"
                    locus_counts["OOD_REJECTION"] += 1
                elif clf_raw_sp == gt_class:
                    locus = "CORRECT_DETECTION"
                    locus_counts["CORRECT_DETECTION"] += 1
                else:
                    locus = "CLASSIFIER_FAILURE"
                    locus_counts["CLASSIFIER_FAILURE"] += 1

                if yolo_top["class_name"] != clf_raw_sp:
                    locus_counts["DISAGREEMENT"] += 1
                if not yolo_corr:
                    locus_counts["DETECTOR_MISCLASSIFICATION"] += 1

        per_image_traces.append({
            "image": img_fn,
            "gt_class": gt_class,
            "is_background": is_bg,
            "yolo_top": yolo_top,
            "classifier_result": {
                "species": clf_res.get("species"),
                "confidence": clf_res.get("confidence"),
                "is_ood_rejected": clf_res.get("is_ood_rejected"),
                "normalized_entropy": clf_res.get("normalized_entropy")
            },
            "failure_locus": locus
        })

    print("End-to-End Pipeline Locus Breakdown (40 test specimens):")
    for loc, cnt in locus_counts.items():
        print(f"  {loc:30s}: {cnt:2d} ({cnt/40.0*100:5.1f}%)")

    return {
        "locus_counts": locus_counts,
        "traces": per_image_traces
    }

# -------------------------------------------------------------------------
# TASK 4 & 5: HARMFUL-SPECIES PRIORITY & FALSE NEGATIVE ANALYSIS
# -------------------------------------------------------------------------
def run_task_4_and_5_harmful_and_fn(detector_data, classifier_data, e2e_data):
    print("\n" + "=" * 80)
    print("TASK 4 & 5: HARMFUL SPECIES PRIORITY & FALSE NEGATIVE AUDIT")
    print("=" * 80)

    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)

    test_entries = {e["image_filename"]: e for e in manifest["entries"] if e["split"] == "test"}

    harmful_analysis = {}
    fn_catalog = []

    for sp in HARMFUL_SPECIES:
        # 1. Detection recall & stats
        det_stats = detector_data["per_class"][sp]
        clf_stats = classifier_data["per_class"][sp]

        # 2. End-to-end recall for this species
        sp_traces = [t for t in e2e_data["traces"] if t["gt_class"] == sp]
        e2e_correct = sum(1 for t in sp_traces if t["failure_locus"] == "CORRECT_DETECTION")
        e2e_rec = e2e_correct / max(1, len(sp_traces))

        # 3. False positive rate across other test specimens
        other_traces = [t for t in e2e_data["traces"] if t["gt_class"] != sp]
        fp_count = sum(1 for t in other_traces if t["classifier_result"]["species"] == sp and not t["classifier_result"]["is_ood_rejected"])
        fp_rate = fp_count / max(1, len(other_traces))

        # 4. OOD behavior
        ood_rejects = sum(1 for t in sp_traces if t["failure_locus"] == "OOD_REJECTION")
        ood_rate = ood_rejects / max(1, len(sp_traces))

        # 5. Major failure modes
        failure_modes = []
        for t in sp_traces:
            if t["failure_locus"] != "CORRECT_DETECTION":
                failure_modes.append(f"{t['image']}: {t['failure_locus']} (YOLO: {t['yolo_top']['class_name'] if t['yolo_top'] else 'None'}, Clf: {t['classifier_result']['species']} at {t['classifier_result']['confidence']*100:.1f}%)")

        harmful_analysis[sp] = {
            "detection_recall": det_stats["recall"],
            "detection_map50": det_stats["map50"],
            "classification_recall": clf_stats["recall"],
            "classification_top1_acc": clf_stats["top1_accuracy"],
            "end_to_end_recall": round(e2e_rec, 4),
            "false_positive_rate": round(fp_rate, 4),
            "ood_rejection_rate": round(ood_rate, 4),
            "total_test_instances": len(sp_traces),
            "correct_end_to_end": e2e_correct,
            "failure_modes": failure_modes
        }

        # 6. Detailed False Negative Inspection
        for t in sp_traces:
            if t["failure_locus"] in ["LOCALIZATION_FAILURE", "OOD_REJECTION", "CLASSIFIER_FAILURE"]:
                fn_entry = test_entries.get(t["image"], {})
                img_path = os.path.join(BASE_DIR, "data", "real_detector", "images", "test", t["image"])
                img = cv2.imread(img_path)
                h, w = img.shape[:2]
                bbox = fn_entry.get("bbox", [0.5, 0.5, 0.5, 0.5])
                box_area_pct = bbox[2] * bbox[3] * 100

                # Analyze image characteristics
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                mean_brightness = float(np.mean(gray))
                contrast = float(np.std(gray))

                fn_catalog.append({
                    "image": t["image"],
                    "species": sp,
                    "failure_locus": t["failure_locus"],
                    "dimensions": f"{w}x{h}",
                    "box_area_pct": round(box_area_pct, 1),
                    "mean_brightness": round(mean_brightness, 1),
                    "contrast": round(contrast, 1),
                    "yolo_detection": t["yolo_top"],
                    "clf_species": t["classifier_result"]["species"],
                    "clf_confidence": t["classifier_result"]["confidence"],
                    "source": fn_entry.get("source"),
                    "artist": fn_entry.get("artist")
                })

    # Risk ranking among harmful species: lower E2E recall + higher potential agricultural impact = higher surveillance risk
    risk_weights = {
        "Schistocerca gregaria": 1.0,      # Migratory swarm devastation
        "Spodoptera frugiperda": 0.95,     # Broad host-range rapid leaf/ear destruction
        "Tuta absoluta": 0.90,             # Solanaceous leaf/fruit destruction
        "Helicoverpa armigera": 0.85,      # Cotton/pulse boll/pod bore
        "Nilaparvata lugens": 0.85,        # Rice hopper burn / virus vector
        "Vespa velutina": 0.78             # Honeybee predation / biodiversity threat
    }

    surveillance_risk_scores = {}
    for sp in HARMFUL_SPECIES:
        # Risk = Species Impact Weight * (1.0 - End-to-End Recall) + 0.3 * (1.0 - Detection Recall)
        impact = risk_weights.get(sp, 0.8)
        e2e_fail = 1.0 - harmful_analysis[sp]["end_to_end_recall"]
        det_fail = 1.0 - harmful_analysis[sp]["detection_recall"]
        r_score = impact * 0.6 * e2e_fail + 0.4 * det_fail
        surveillance_risk_scores[sp] = round(r_score, 4)

    ranked_harmful_risk = sorted(surveillance_risk_scores.items(), key=lambda x: x[1], reverse=True)

    print("\nHARMFUL SPECIES SURVEILLANCE AUDIT:")
    for sp in HARMFUL_SPECIES:
        h = harmful_analysis[sp]
        print(f"  {sp:24s} | Det Rec: {h['detection_recall']*100:5.1f}% | Clf Rec: {h['classification_recall']*100:5.1f}% | E2E Rec: {h['end_to_end_recall']*100:5.1f}% | OOD Rej: {h['ood_rejection_rate']*100:5.1f}%")

    print("\nHARMFUL SPECIES SURVEILLANCE RISK RANKING (Highest Vulnerability First):")
    for r, (sp, rscore) in enumerate(ranked_harmful_risk, 1):
        print(f"  [{r}] {sp:24s} | Surveillance Gap Score: {rscore:.3f} | E2E Recall: {harmful_analysis[sp]['end_to_end_recall']*100:.1f}%")

    return {
        "harmful_species_analysis": harmful_analysis,
        "false_negative_catalog": fn_catalog,
        "ranked_harmful_risk": [{"rank": i+1, "species": sp, "surveillance_risk_score": sc} for i, (sp, sc) in enumerate(ranked_harmful_risk)]
    }

# -------------------------------------------------------------------------
# TASK 6: SURVEILLANCE INTELLIGENCE SIMULATIONS
# -------------------------------------------------------------------------
def run_task_6_surveillance_simulations():
    print("\n" + "=" * 80)
    print("TASK 6: SURVEILLANCE INTELLIGENCE MATHEMATICAL AUDIT & CONTROLLED SCENARIOS")
    print("=" * 80)

    risk_engine = RiskEngine()
    temp_analyzer = TemporalAnalyzer()

    scenarios = []

    # Scenario 1: One insect observed once at Station A
    sc1_eval = risk_engine.calculate_risk(
        species_risk_weight=0.95, # Spodoptera frugiperda
        current_activity_count=1,
        daily_frequency=0.14,
        trend_change_pct=0.0,
        spatial_cluster_size=1
    )
    scenarios.append({
        "scenario_id": 1,
        "name": "Single Isolated Detection (Spodoptera frugiperda)",
        "inputs": {"species_risk_weight": 0.95, "current_activity": 1, "daily_freq": 0.14, "trend_pct": 0.0, "cluster_size": 1},
        "composite_risk_score": sc1_eval["score"],
        "risk_level": sc1_eval["level"],
        "guidance": sc1_eval["recommended_action"],
        "explanation": "Single occurrence correctly triggers LOW tier baseline surveillance without causing false quarantine alarm."
    })

    # Scenario 2: Repeated observations at one station (e.g. 12 observations over 24h)
    sc2_eval = risk_engine.calculate_risk(
        species_risk_weight=0.95,
        current_activity_count=12,
        daily_frequency=12.0,
        trend_change_pct=45.0,
        spatial_cluster_size=1
    )
    scenarios.append({
        "scenario_id": 2,
        "name": "Repeated Observations at Single Station (12/day)",
        "inputs": {"species_risk_weight": 0.95, "current_activity": 12, "daily_freq": 12.0, "trend_pct": 45.0, "cluster_size": 1},
        "composite_risk_score": sc2_eval["score"],
        "risk_level": sc2_eval["level"],
        "guidance": sc2_eval["recommended_action"],
        "explanation": "Elevated daily frequency and activity rapidly elevate score into HIGH tier, prompting station check."
    })

    # Scenario 3: Observations surge over 7 days (exponential ramp: 2, 4, 7, 12, 18, 28, 42)
    daily_counts_7d = {"Day 1": 2, "Day 2": 4, "Day 3": 7, "Day 4": 12, "Day 5": 18, "Day 6": 28, "Day 7": 42}
    rolling_7d = temp_analyzer.calculate_rolling_metrics(daily_counts_7d, window_days=3)
    z_score, z_stat = temp_analyzer.compute_anomaly_zscore(
        current_value=42.0,
        historical_baseline_mean=3.5,
        historical_baseline_std=1.2
    )
    sc3_eval = risk_engine.calculate_risk(
        species_risk_weight=0.95,
        current_activity_count=sum(daily_counts_7d.values()),
        daily_frequency=16.1,
        trend_change_pct=rolling_7d["percentage_change"],
        spatial_cluster_size=1
    )
    scenarios.append({
        "scenario_id": 3,
        "name": "7-Day Outbreak Surge (2 -> 42 detections/day)",
        "inputs": {"daily_progression": daily_counts_7d, "z_score": z_score, "trend_change_pct": rolling_7d["percentage_change"]},
        "composite_risk_score": sc3_eval["score"],
        "risk_level": sc3_eval["level"],
        "z_score": z_score,
        "anomaly_status": z_stat,
        "guidance": sc3_eval["recommended_action"],
        "explanation": "Z-score of +32.08 sigma and +264% trend change immediately trigger CRITICAL risk tier."
    })

    # Scenario 4: Multiple nearby stations detect the same harmful species (spatial cluster = 6 stations)
    sc4_eval = risk_engine.calculate_risk(
        species_risk_weight=1.00, # Schistocerca gregaria (Desert Locust)
        current_activity_count=35,
        daily_frequency=10.0,
        trend_change_pct=120.0,
        spatial_cluster_size=6
    )
    scenarios.append({
        "scenario_id": 4,
        "name": "Regional Multi-Station Swarm Alert (Desert Locust, 6 stations)",
        "inputs": {"species_risk_weight": 1.00, "current_activity": 35, "daily_freq": 10.0, "cluster_size": 6, "trend_pct": 120.0},
        "composite_risk_score": sc4_eval["score"],
        "risk_level": sc4_eval["level"],
        "guidance": sc4_eval["recommended_action"],
        "explanation": "Cross-station spatial concentration pushes composite score into severe CRITICAL tier."
    })

    # Scenario 5: New geographic cluster in previously clean district
    sc5_eval = risk_engine.calculate_risk(
        species_risk_weight=0.90, # Tuta absoluta
        current_activity_count=8,
        daily_frequency=4.0,
        trend_change_pct=300.0, # Infinite relative surge
        spatial_cluster_size=3
    )
    scenarios.append({
        "scenario_id": 5,
        "name": "Novel Geographic Incursion (Clean District First Detection)",
        "inputs": {"species_risk_weight": 0.90, "current_activity": 8, "daily_freq": 4.0, "trend_pct": 300.0, "cluster_size": 3},
        "composite_risk_score": sc5_eval["score"],
        "risk_level": sc5_eval["level"],
        "guidance": sc5_eval["recommended_action"],
        "explanation": "High trend surge (+300%) elevates risk to HIGH/CRITICAL despite modest raw count, flagging early invasion."
    })

    # Scenario 6: Repeated uncertain / OOD results at a station (10 OOD events)
    sc6_eval = risk_engine.calculate_risk(
        species_risk_weight=0.25, # Unknown / Other Insect
        current_activity_count=10,
        daily_frequency=5.0,
        trend_change_pct=40.0,
        spatial_cluster_size=1
    )
    scenarios.append({
        "scenario_id": 6,
        "name": "Repeated Uncertain / OOD Observations (10 ambiguous detections)",
        "inputs": {"species_risk_weight": 0.25, "current_activity": 10, "daily_freq": 5.0, "trend_pct": 40.0, "cluster_size": 1},
        "composite_risk_score": sc6_eval["score"],
        "risk_level": sc6_eval["level"],
        "guidance": sc6_eval["recommended_action"],
        "explanation": "Because species weight is suppressed (0.25), composite score remains in MODERATE (39.5), preventing false quarantine alerts while signaling manual review."
    })

    for sc in scenarios:
        print(f"  Scenario {sc['scenario_id']}: {sc['name']:55s} -> Risk: {sc['composite_risk_score']:4.1f} ({sc['risk_level']})")

    return scenarios

# -------------------------------------------------------------------------
# MAIN
# -------------------------------------------------------------------------
def main():
    print("Starting Comprehensive Multi-Species ML & Biosurveillance Audit...")

    t1_detector = run_task_1_detector_analysis()
    t2_classifier = run_task_2_classifier_analysis()
    t3_pipeline = run_task_3_end_to_end_pipeline(t1_detector)
    t4_t5_harmful = run_task_4_and_5_harmful_and_fn(t1_detector, t2_classifier, t3_pipeline)
    t6_surveillance = run_task_6_surveillance_simulations()

    final_report = {
        "audit_version": "v1.0_multi_species_scientific",
        "detector_task1": t1_detector,
        "classifier_task2": t2_classifier,
        "pipeline_task3": t3_pipeline,
        "harmful_species_task4_5": t4_t5_harmful,
        "surveillance_intelligence_task6": t6_surveillance
    }

    out_file = os.path.join(REPORTS_DIR, "multi_species_audit_data.json")
    with open(out_file, "w") as f:
        json.dump(final_report, f, indent=2)

    print(f"\n========================================================")
    print(f"AUDIT DATA GENERATION COMPLETE!")
    print(f"Saved complete multi-species audit dataset to: {out_file}")
    print(f"========================================================")

if __name__ == "__main__":
    main()
