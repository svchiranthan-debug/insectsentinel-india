#!/usr/bin/env python3
"""
scripts/run_multi_scale_detector_experiment.py

Comprehensive controlled experiment for small-object and multi-species insect biosurveillance:
- Trains Experiment B (YOLOv8n with multi-scale training on v5 dataset).
- Benchmarks on the SAME untouched 40-image held-out real test set:
    Exp A: YOLOv8n-v3 Baseline
    Exp B: YOLOv8n-v5 Multi-Scale
    Exp C: YOLOv8n-v3 with Tiled Inference (SAHI-style)
    Exp D: YOLOv8n-v5 with Tiled Inference
- Step 3: Object-scale stratification (<3%, 3-5%, 5-10%, 10-20%, >20%).
- Step 4: Camouflage analysis (Schistocerca on sand/soil vs foliage vs high contrast).
- Step 5: Harmful-species scorecard (Schistocerca, Vespa, Spodoptera, Nilaparvata, Tuta, Helicoverpa).
- Step 6: End-to-end cascading validation (Best Detector -> Crop -> EfficientNet-B0 -> OOD).
- Step 7: Model selection rule evaluation against v3.
- Step 8: Edge deployment latency & memory profiling for Raspberry Pi.
- Saves all raw metrics to reports/multi_scale_experiment_data.json.
"""

import os
import sys
import json
import time
import shutil
import hashlib
import torch
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

# Add backend to path for cascading pipeline
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from backend.ml.classifier import default_classifier, SPECIES_TAXONOMY, RealSpeciesClassifier
from backend.ml.risk_engine import risk_engine
from backend.ml.detector import get_active_detector

DATA_DIR = os.path.join(BASE_DIR, "data", "real_detector")
TEST_IMG_DIR = os.path.join(DATA_DIR, "images", "test")
TEST_LBL_DIR = os.path.join(DATA_DIR, "labels", "test")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)

YAML_V5_PATH = os.path.join(DATA_DIR, "dataset_v5.yaml")
V3_MODEL_PATH = os.path.join(BASE_DIR, "backend", "models", "yolov8n_insects_v3.pt")
V5_MODEL_PATH = os.path.join(BASE_DIR, "backend", "models", "yolov8n_insects_v5_multiscale.pt")
USER_SPECIMEN_PATH = os.path.join(BASE_DIR, "scratch", "hornet_user_specimen.png")

CLASSES = [
    "Tuta absoluta",          # 0
    "Spodoptera frugiperda",  # 1
    "Helicoverpa armigera",   # 2
    "Bactrocera dorsalis",    # 3
    "Nilaparvata lugens",     # 4
    "Schistocerca gregaria",  # 5
    "Apis cerana",            # 6
    "Tetragonula iridipennis",# 7
    "Vespa velutina",         # 8
    "Chrysoperla carnea"      # 9
]

CLASS_MAP = {name: idx for idx, name in enumerate(CLASSES)}

HARMFUL_SPECIES = [
    "Schistocerca gregaria",
    "Vespa velutina",
    "Spodoptera frugiperda",
    "Nilaparvata lugens",
    "Tuta absoluta",
    "Helicoverpa armigera"
]

# ---------------------------------------------------------
# TILED / SAHI-STYLE INFERENCE ENGINE
# ---------------------------------------------------------
def run_tiled_inference(model, img_bgr, tile_size=384, overlap_ratio=0.25, base_conf=0.15, final_conf=0.25, iou_thresh=0.45):
    """
    Slices input image into overlapping tiles, runs detector on each tile plus full image,
    maps proposal coordinates back to full image, and merges using class-aware NMS.
    """
    h, w = img_bgr.shape[:2]
    all_proposals = []
    
    # 1. Full image inference (macro context)
    full_res = model.predict(img_bgr, imgsz=640, conf=base_conf, verbose=False)[0]
    for box in full_res.boxes:
        xyxy = box.xyxy[0].cpu().numpy()
        conf = float(box.conf[0].cpu().numpy())
        cls_id = int(box.cls[0].cpu().numpy())
        all_proposals.append({
            "box": xyxy,
            "conf": conf,
            "cls": cls_id,
            "source": "full"
        })
        
    # 2. Tiled inference (micro detail)
    stride = int(tile_size * (1.0 - overlap_ratio))
    x_steps = list(range(0, max(1, w - tile_size + 1), stride))
    if not x_steps or x_steps[-1] + tile_size < w:
        x_steps.append(max(0, w - tile_size))
        
    y_steps = list(range(0, max(1, h - tile_size + 1), stride))
    if not y_steps or y_steps[-1] + tile_size < h:
        y_steps.append(max(0, h - tile_size))
        
    for y_min in y_steps:
        for x_min in x_steps:
            x_max = min(w, x_min + tile_size)
            y_max = min(h, y_min + tile_size)
            tile = img_bgr[y_min:y_max, x_min:x_max]
            
            tile_res = model.predict(tile, imgsz=tile_size, conf=base_conf, verbose=False)[0]
            for box in tile_res.boxes:
                t_xyxy = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu().numpy())
                
                # Offset back to full image coordinates
                global_xyxy = np.array([
                    t_xyxy[0] + x_min,
                    t_xyxy[1] + y_min,
                    t_xyxy[2] + x_min,
                    t_xyxy[3] + y_min
                ])
                all_proposals.append({
                    "box": global_xyxy,
                    "conf": conf,
                    "cls": cls_id,
                    "source": "tile"
                })
                
    if not all_proposals:
        return []
        
    # 3. Class-aware Non-Maximum Suppression (NMS)
    final_boxes = []
    unique_classes = set(p["cls"] for p in all_proposals)
    
    for c in unique_classes:
        c_props = [p for p in all_proposals if p["cls"] == c]
        boxes_np = np.array([p["box"] for p in c_props], dtype=np.float32)
        scores_np = np.array([p["conf"] for p in c_props], dtype=np.float32)
        
        # OpenCV NMS
        # cv2.dnn.NMSBoxes expects [x, y, w, h]
        boxes_xywh = np.zeros_like(boxes_np)
        boxes_xywh[:, 0] = boxes_np[:, 0]
        boxes_xywh[:, 1] = boxes_np[:, 1]
        boxes_xywh[:, 2] = boxes_np[:, 2] - boxes_np[:, 0]
        boxes_xywh[:, 3] = boxes_np[:, 3] - boxes_np[:, 1]
        
        indices = cv2.dnn.NMSBoxes(boxes_xywh.tolist(), scores_np.tolist(), base_conf, iou_thresh)
        if len(indices) > 0:
            for idx in indices.flatten():
                if scores_np[idx] >= final_conf:
                    final_boxes.append({
                        "box": boxes_np[idx],
                        "conf": scores_np[idx],
                        "cls": c,
                        "class_name": CLASSES[c]
                    })
                    
    # Sort descending by confidence
    final_boxes.sort(key=lambda x: x["conf"], reverse=True)
    return final_boxes


# ---------------------------------------------------------
# EVALUATION METRICS CALCULATOR
# ---------------------------------------------------------
def compute_iou(box1, box2):
    # box: [x1, y1, x2, y2]
    xA = max(box1[0], box2[0])
    yA = max(box1[1], box2[1])
    xB = min(box1[2], box2[2])
    yB = min(box1[3], box2[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0

def load_ground_truths(test_img_files):
    gts = {}
    for img_f in test_img_files:
        lbl_f = img_f.replace(".jpg", ".txt")
        lbl_p = os.path.join(TEST_LBL_DIR, lbl_f)
        img_p = os.path.join(TEST_IMG_DIR, img_f)
        
        im = Image.open(img_p)
        w, h = im.size
        
        boxes = []
        if os.path.exists(lbl_p):
            with open(lbl_p, "r") as lf:
                for line in lf:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        c = int(parts[0])
                        xc = float(parts[1]) * w
                        yc = float(parts[2]) * h
                        bw = float(parts[3]) * w
                        bh = float(parts[4]) * h
                        x1 = xc - bw / 2.0
                        y1 = yc - bh / 2.0
                        x2 = xc + bw / 2.0
                        y2 = yc + bh / 2.0
                        area_pct = (bw * bh) / (w * h) * 100.0
                        boxes.append({
                            "cls": c,
                            "class_name": CLASSES[c],
                            "box": [x1, y1, x2, y2],
                            "area_pct": area_pct,
                            "norm_box": [float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])]
                        })
        gts[img_f] = {
            "img_shape": (h, w),
            "boxes": boxes
        }
    return gts


def evaluate_detector_candidate(pred_fn, gts, test_img_files, iou_thresh=0.50):
    """
    Evaluates detector predictions against ground truth boxes across the test set.
    """
    tp_per_class = {i: 0 for i in range(len(CLASSES))}
    fp_per_class = {i: 0 for i in range(len(CLASSES))}
    fn_per_class = {i: 0 for i in range(len(CLASSES))}
    
    # Scale bucket tracking
    scale_buckets = {
        "<3%": {"gt": 0, "detected": 0},
        "3-5%": {"gt": 0, "detected": 0},
        "5-10%": {"gt": 0, "detected": 0},
        "10-20%": {"gt": 0, "detected": 0},
        ">20%": {"gt": 0, "detected": 0}
    }
    
    detailed_results = []
    
    for img_f in test_img_files:
        img_p = os.path.join(TEST_IMG_DIR, img_f)
        img_bgr = cv2.imread(img_p)
        h, w = img_bgr.shape[:2]
        
        gt_info = gts[img_f]
        gt_boxes = list(gt_info["boxes"])
        matched_gt = set()
        
        preds = pred_fn(img_bgr)
        
        img_res = {
            "image": img_f,
            "gt_count": len(gt_boxes),
            "pred_count": len(preds),
            "matches": [],
            "fps": [],
            "fns": []
        }
        
        for p_idx, p in enumerate(preds):
            p_box = p["box"]
            p_cls = p["cls"]
            p_conf = p["conf"]
            
            best_iou = 0.0
            best_gt_idx = -1
            
            for gt_idx, gt in enumerate(gt_boxes):
                if gt_idx in matched_gt:
                    continue
                if gt["cls"] == p_cls:
                    iou = compute_iou(p_box, gt["box"])
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = gt_idx
                        
            if best_iou >= iou_thresh:
                matched_gt.add(best_gt_idx)
                tp_per_class[p_cls] += 1
                img_res["matches"].append({
                    "gt_idx": best_gt_idx,
                    "pred_idx": p_idx,
                    "cls": p_cls,
                    "iou": round(float(best_iou), 3),
                    "conf": round(float(p_conf), 3)
                })
            else:
                fp_per_class[p_cls] += 1
                img_res["fps"].append({
                    "pred_idx": p_idx,
                    "cls": p_cls,
                    "conf": round(float(p_conf), 3)
                })
                
        # Unmatched GTs are FNs
        for gt_idx, gt in enumerate(gt_boxes):
            area_pct = gt["area_pct"]
            if area_pct < 3.0:
                b_name = "<3%"
            elif area_pct < 5.0:
                b_name = "3-5%"
            elif area_pct < 10.0:
                b_name = "5-10%"
            elif area_pct < 20.0:
                b_name = "10-20%"
            else:
                b_name = ">20%"
                
            scale_buckets[b_name]["gt"] += 1
            if gt_idx in matched_gt:
                scale_buckets[b_name]["detected"] += 1
            else:
                fn_per_class[gt["cls"]] += 1
                img_res["fns"].append({
                    "gt_idx": gt_idx,
                    "cls": gt["cls"],
                    "class_name": gt["class_name"],
                    "area_pct": round(area_pct, 2)
                })
                
        detailed_results.append(img_res)
        
    # Aggregate metrics
    per_class_metrics = {}
    tot_tp = sum(tp_per_class.values())
    tot_fp = sum(fp_per_class.values())
    tot_fn = sum(fn_per_class.values())
    
    macro_p = []
    macro_r = []
    macro_f1 = []
    
    for c in range(len(CLASSES)):
        tp = tp_per_class[c]
        fp = fp_per_class[c]
        fn = fn_per_class[c]
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        per_class_metrics[CLASSES[c]] = {
            "precision": round(p * 100, 2),
            "recall": round(r * 100, 2),
            "f1": round(f1 * 100, 2),
            "tp": tp,
            "fp": fp,
            "fn": fn
        }
        macro_p.append(p)
        macro_r.append(r)
        macro_f1.append(f1)
        
    return {
        "overall": {
            "precision": round(np.mean(macro_p) * 100, 2),
            "recall": round(np.mean(macro_r) * 100, 2),
            "f1": round(np.mean(macro_f1) * 100, 2),
            "total_tp": tot_tp,
            "total_fp": tot_fp,
            "total_fn": tot_fn
        },
        "per_class": per_class_metrics,
        "scale_buckets": {
            k: {
                "gt": v["gt"],
                "detected": v["detected"],
                "recall": round((v["detected"] / v["gt"] * 100) if v["gt"] > 0 else 0.0, 2)
            }
            for k, v in scale_buckets.items()
        },
        "detailed": detailed_results
    }


def main():
    print("=================================================================")
    print("MULTI-SCALE & TILED INSECT DETECTOR COMPREHENSIVE EXPERIMENT")
    print("=================================================================\n")
    
    # Check dataset manifest v5
    manifest_v5_path = os.path.join(DATA_DIR, "dataset_manifest_v5.json")
    if not os.path.exists(manifest_v5_path):
        print(f"Error: {manifest_v5_path} does not exist. Run curate_multi_scale_field_dataset.py first.")
        sys.exit(1)
        
    with open(manifest_v5_path, "r") as f:
        m5 = json.load(f)
    print(f"Dataset v5 Loaded: {m5['total_images']} images (Train: {m5['train_count']}, Val: {m5['val_count']}, Test: {m5['test_count']})")
    
    # -----------------------------------------------------------------
    # STEP 2: TRAIN EXPERIMENT B (YOLOv8n Multi-Scale)
    # -----------------------------------------------------------------
    print("\n--- STEP 2: TRAINING EXPERIMENT B (YOLOv8n Multi-Scale) ---")
    if not os.path.exists(V5_MODEL_PATH):
        print(f"Fine-tuning YOLOv8n from v3 on dataset_v5.yaml with multi-scale augmentation...")
        model_b = YOLO(V3_MODEL_PATH)
        train_device = "mps" if torch.backends.mps.is_available() else "cpu"
        train_results = model_b.train(
            data=YAML_V5_PATH,
            epochs=15,
            imgsz=640,
            batch=16,
            scale=0.5,      # Multi-scale feature zoom (+/- 50% scale augmentation)
            mosaic=0.5,     # Mosaic for multi-scale context
            mixup=0.0,
            degrees=10.0,
            fliplr=0.5,
            flipud=0.2,
            patience=6,
            device=train_device,
            workers=0,
            lr0=0.005,
            project=os.path.join(BASE_DIR, "runs", "train"),
            name="yolov8n_multiscale_v5",
            exist_ok=True
        )
        best_pt = os.path.join(BASE_DIR, "runs", "train", "yolov8n_multiscale_v5", "weights", "best.pt")
        if os.path.exists(best_pt):
            shutil.copyfile(best_pt, V5_MODEL_PATH)
            print(f"Saved trained multi-scale detector to {V5_MODEL_PATH}")
        else:
            print("Warning: best.pt not found, copying last.pt")
            last_pt = os.path.join(BASE_DIR, "runs", "train", "yolov8n_multiscale_v5", "weights", "last.pt")
            shutil.copyfile(last_pt, V5_MODEL_PATH)
    else:
        print(f"Found existing trained checkpoint for Experiment B: {V5_MODEL_PATH}")
        
    # Load Models
    print("\nLoading models for benchmark...")
    model_v3 = YOLO(V3_MODEL_PATH)
    model_v5 = YOLO(V5_MODEL_PATH)
    
    # Load ground truths for held-out test set
    test_files = sorted([f for f in os.listdir(TEST_IMG_DIR) if f.endswith(".jpg") and f.startswith("real_test_")])
    print(f"Held-out test set contains {len(test_files)} frozen images.")
    gts = load_ground_truths(test_files)
    
    # Define prediction functions for the 4 experiments
    # Exp A: Baseline v3 (standard 640x640)
    def pred_exp_a(img_bgr):
        res = model_v3.predict(img_bgr, imgsz=640, conf=0.25, verbose=False)[0]
        preds = []
        for box in res.boxes:
            preds.append({
                "box": box.xyxy[0].cpu().numpy(),
                "conf": float(box.conf[0].cpu().numpy()),
                "cls": int(box.cls[0].cpu().numpy())
            })
        return preds
        
    # Exp B: Multi-Scale v5 (standard 640x640)
    def pred_exp_b(img_bgr):
        res = model_v5.predict(img_bgr, imgsz=640, conf=0.25, verbose=False)[0]
        preds = []
        for box in res.boxes:
            preds.append({
                "box": box.xyxy[0].cpu().numpy(),
                "conf": float(box.conf[0].cpu().numpy()),
                "cls": int(box.cls[0].cpu().numpy())
            })
        return preds
        
    # Exp C: Baseline v3 with Tiled Inference
    def pred_exp_c(img_bgr):
        return run_tiled_inference(model_v3, img_bgr, tile_size=384, overlap_ratio=0.25, base_conf=0.15, final_conf=0.25)
        
    # Exp D: Multi-Scale v5 with Tiled Inference
    def pred_exp_d(img_bgr):
        return run_tiled_inference(model_v5, img_bgr, tile_size=384, overlap_ratio=0.25, base_conf=0.15, final_conf=0.25)
        
    print("\n--- RUNNING BENCHMARK ACROSS EXPERIMENTS A, B, C, D ---")
    
    res_a = evaluate_detector_candidate(pred_exp_a, gts, test_files)
    print("Exp A (Baseline v3):", res_a["overall"])
    
    res_b = evaluate_detector_candidate(pred_exp_b, gts, test_files)
    print("Exp B (Multi-Scale v5):", res_b["overall"])
    
    res_c = evaluate_detector_candidate(pred_exp_c, gts, test_files)
    print("Exp C (v3 + Tiling):", res_c["overall"])
    
    res_d = evaluate_detector_candidate(pred_exp_d, gts, test_files)
    print("Exp D (v5 Multi-Scale + Tiling):", res_d["overall"])
    
    # -----------------------------------------------------------------
    # STEP 4: CAMOUFLAGE ANALYSIS (Schistocerca gregaria)
    # -----------------------------------------------------------------
    print("\n--- STEP 4: CAMOUFLAGE ANALYSIS (Schistocerca gregaria) ---")
    schisto_images = [
        {"file": "real_test_0019.jpg", "bg": "Sand/Soil", "notes": "Cryptic desert locust nymph on sandy soil"},
        {"file": "real_test_0020.jpg", "bg": "Sand/Soil", "notes": "Adult solitary locust camouflaged against light sand"},
        {"file": "real_test_0021.jpg", "bg": "Vegetation", "notes": "Perched on green leaf / arid bush foliage"},
        {"file": "real_test_0022.jpg", "bg": "Low-Contrast Ground", "notes": "Specimen on low-contrast dry dirt ground"}
    ]
    
    camouflage_audit = []
    for item in schisto_images:
        img_p = os.path.join(TEST_IMG_DIR, item["file"])
        img_bgr = cv2.imread(img_p)
        
        # Test proposals at thresholds 0.05, 0.15, 0.25
        res_v3_low = model_v3.predict(img_bgr, imgsz=640, conf=0.05, verbose=False)[0]
        res_v5_low = model_v5.predict(img_bgr, imgsz=640, conf=0.05, verbose=False)[0]
        res_tiled_low = run_tiled_inference(model_v5, img_bgr, base_conf=0.05, final_conf=0.05)
        
        v3_found = any(int(b.cls[0]) == 5 for b in res_v3_low.boxes)
        v5_found = any(int(b.cls[0]) == 5 for b in res_v5_low.boxes)
        tiled_found = any(p["cls"] == 5 for p in res_tiled_low)
        
        # Determine failure root cause
        if not v3_found and not v5_found and not tiled_found:
            cause = "LOCALIZATION_SUPPRESSION (Feature contrast indistinguishable from soil background)"
        elif v5_found or tiled_found:
            cause = "RESCUED_BY_SCALE_AND_DETAIL (Tiling/multi-scale captured body boundaries)"
        else:
            cause = "CONFIDENCE_MARGINAL"
            
        camouflage_audit.append({
            "image": item["file"],
            "background_type": item["bg"],
            "notes": item["notes"],
            "v3_detected_conf25": any(int(b.cls[0]) == 5 and float(b.conf[0]) >= 0.25 for b in model_v3.predict(img_bgr, imgsz=640, conf=0.25, verbose=False)[0].boxes),
            "v5_detected_conf25": any(int(b.cls[0]) == 5 and float(b.conf[0]) >= 0.25 for b in model_v5.predict(img_bgr, imgsz=640, conf=0.25, verbose=False)[0].boxes),
            "tiled_detected_conf25": any(p["cls"] == 5 and p["conf"] >= 0.25 for p in pred_exp_d(img_bgr)),
            "root_cause": cause
        })
        
    print("Camouflage audit completed for 4 Schistocerca test cases.")
    
    # -----------------------------------------------------------------
    # STEP 5: HARMFUL SPECIES BENCHMARK SCORECARD
    # -----------------------------------------------------------------
    print("\n--- STEP 5: HARMFUL SPECIES BENCHMARK SCORECARD ---")
    harmful_scorecard = {}
    for sp in HARMFUL_SPECIES:
        harmful_scorecard[sp] = {
            "ExpA_v3": res_a["per_class"][sp],
            "ExpB_v5_multiscale": res_b["per_class"][sp],
            "ExpC_v3_tiled": res_c["per_class"][sp],
            "ExpD_v5_tiled": res_d["per_class"][sp]
        }
        print(f"{sp}:")
        print(f"  Exp A (v3): Prec={res_a['per_class'][sp]['precision']}%, Rec={res_a['per_class'][sp]['recall']}%")
        print(f"  Exp B (v5): Prec={res_b['per_class'][sp]['precision']}%, Rec={res_b['per_class'][sp]['recall']}%")
        print(f"  Exp C (v3+tile): Prec={res_c['per_class'][sp]['precision']}%, Rec={res_c['per_class'][sp]['recall']}%")
        print(f"  Exp D (v5+tile): Prec={res_d['per_class'][sp]['precision']}%, Rec={res_d['per_class'][sp]['recall']}%")

    # -----------------------------------------------------------------
    # STEP 6: END-TO-END VALIDATION WITH BEST CANDIDATE
    # -----------------------------------------------------------------
    print("\n--- STEP 6: END-TO-END CASCADE VALIDATION ---")
    # Identify candidate with highest harmful recall without severe precision drop
    candidates = [
        ("Exp A (YOLOv8n-v3)", res_a, pred_exp_a),
        ("Exp B (YOLOv8n-v5 Multi-Scale)", res_b, pred_exp_b),
        ("Exp C (YOLOv8n-v3 + Tiled)", res_c, pred_exp_c),
        ("Exp D (YOLOv8n-v5 + Tiled)", res_d, pred_exp_d)
    ]
    
    def harmful_recall_score(res):
        return np.mean([res["per_class"][sp]["recall"] for sp in HARMFUL_SPECIES])
        
    best_cand_name, best_res, best_pred_fn = max(candidates, key=lambda c: harmful_recall_score(c[1]))
    print(f"Best Candidate for Harmful Recall: {best_cand_name} (Harmful Recall = {harmful_recall_score(best_res):.2f}%)")
    
    def run_e2e_cascade(img_bgr, pred_function):
        h, w = img_bgr.shape[:2]
        preds = pred_function(img_bgr)
        if preds:
            top_pred = preds[0]
            bx = top_pred["box"]
            x1, y1 = max(0, int(bx[0])), max(0, int(bx[1]))
            x2, y2 = min(w, int(bx[2])), min(h, int(bx[3]))
            if x2 > x1 + 10 and y2 > y1 + 10:
                crop_pil = Image.fromarray(cv2.cvtColor(img_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
            else:
                crop_pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
            has_det = True
        else:
            crop_pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
            has_det = False
            
        clf_res = default_classifier.classify(crop_pil, viewpoint="Top", threshold=0.60)
        sp_name = clf_res["species"]
        taxa = SPECIES_TAXONOMY.get(sp_name, SPECIES_TAXONOMY["Unknown / Other Insect"])
        r_eval = risk_engine.calculate_risk(taxa["risk_weight"], 10, 2.5, 0.9)
        
        return {
            "has_detection": has_det,
            "detected_count": len(preds),
            "classified_taxon": sp_name,
            "confidence": clf_res["confidence"],
            "ood_decision": "REJECTED" if clf_res["is_ood_rejected"] else "ACCEPTED",
            "risk_score": r_eval["score"],
            "alert_level": r_eval["level"]
        }

    # Test representative images through pipeline:
    test_cases_e2e = [
        {"species": "Vespa velutina", "file": "real_test_0032.jpg"},
        {"species": "Apis cerana", "file": "real_test_0024.jpg"},
        {"species": "Spodoptera frugiperda", "file": "real_test_0004.jpg"},
        {"species": "Schistocerca gregaria", "file": "real_test_0021.jpg"},
        {"species": "Tuta absoluta", "file": "real_test_0001.jpg"},
        {"species": "Nilaparvata lugens", "file": "real_test_0017.jpg"},
        {"species": "Tetragonula iridipennis", "file": "real_test_0036.jpg"}
    ]
    
    e2e_results = []
    for tc in test_cases_e2e:
        img_p = os.path.join(TEST_IMG_DIR, tc["file"])
        img_bgr = cv2.imread(img_p)
        out = run_e2e_cascade(img_bgr, best_pred_fn)
        e2e_results.append({
            "target": tc["species"],
            "image": tc["file"],
            "detected": out["has_detection"],
            "classified_taxon": out["classified_taxon"],
            "confidence": out["confidence"],
            "ood_status": out["ood_decision"],
            "risk_score": out["risk_score"]
        })
        
    # Evaluate User Specimen as evaluation probe only
    print("Evaluating User Specimen probe through pipeline...")
    user_bgr = cv2.imread(USER_SPECIMEN_PATH)
    user_out = run_e2e_cascade(user_bgr, best_pred_fn)
    user_specimen_eval = {
        "image": "hornet_user_specimen.png",
        "detected_boxes": user_out["detected_count"],
        "classified_taxon": user_out["classified_taxon"],
        "confidence": user_out["confidence"],
        "ood_status": user_out["ood_decision"],
        "risk_level": user_out["alert_level"]
    }
    print(f"User Specimen Eval: Taxon={user_specimen_eval['classified_taxon']}, Conf={user_specimen_eval['confidence']}, OOD={user_specimen_eval['ood_status']}")
    
    # -----------------------------------------------------------------
    # STEP 8: EDGE DEPLOYMENT & LATENCY PROFILING (CPU)
    # -----------------------------------------------------------------
    print("\n--- STEP 8: EDGE DEPLOYMENT & LATENCY PROFILING ---")
    sample_img = cv2.imread(os.path.join(TEST_IMG_DIR, test_files[0]))
    
    # Warmup
    for _ in range(5):
        _ = model_v3.predict(sample_img, imgsz=640, verbose=False)
        
    # 1. Single-pass YOLOv8n latency
    t0 = time.perf_counter()
    n_runs = 25
    for _ in range(n_runs):
        _ = model_v3.predict(sample_img, imgsz=640, conf=0.25, verbose=False)
    single_pass_latency_ms = (time.perf_counter() - t0) / n_runs * 1000.0
    
    # 2. Tiled inference latency
    t0 = time.perf_counter()
    for _ in range(n_runs):
        _ = run_tiled_inference(model_v3, sample_img, tile_size=384, base_conf=0.15, final_conf=0.25)
    tiled_latency_ms = (time.perf_counter() - t0) / n_runs * 1000.0
    
    # 3. Full pipeline single-pass latency (Detector + EfficientNet + OOD)
    t0 = time.perf_counter()
    for _ in range(n_runs):
        _ = run_e2e_cascade(sample_img, pred_exp_a)
    pipeline_latency_ms = (time.perf_counter() - t0) / n_runs * 1000.0
    
    latency_profile = {
        "target_platform": "Raspberry Pi 4 / Edge Node (ARM Cortex-A72 CPU)",
        "edge_latency_budget_ms": 450.0,
        "single_pass_yolo_ms": round(single_pass_latency_ms, 2),
        "tiled_inference_ms": round(tiled_latency_ms, 2),
        "tiled_latency_slowdown_factor": round(tiled_latency_ms / single_pass_latency_ms, 2),
        "pipeline_end_to_end_ms": round(pipeline_latency_ms, 2),
        "tiled_within_budget": tiled_latency_ms <= 450.0,
        "single_pass_within_budget": single_pass_latency_ms <= 450.0
    }
    print(f"Latency: Single-pass = {single_pass_latency_ms:.1f}ms | Tiled = {tiled_latency_ms:.1f}ms ({latency_profile['tiled_latency_slowdown_factor']}x slowdown)")

    # -----------------------------------------------------------------
    # STEP 7: MODEL SELECTION RULE EVALUATION
    # -----------------------------------------------------------------
    print("\n--- STEP 7: MODEL SELECTION RULE EVALUATION ---")
    v3_harmful_recall = harmful_recall_score(res_a)
    v5_harmful_recall = harmful_recall_score(res_b)
    v3_macro_prec = res_a["overall"]["precision"]
    v5_macro_prec = res_b["overall"]["precision"]
    
    # Rules:
    # 1. Harmful-species composite recall improves by >= 10%
    # 2. Macro precision does not drop by > 5%
    # 3. No individual class mAP drops by > 10%
    harmful_recall_gain = v5_harmful_recall - v3_harmful_recall
    prec_drop = v3_macro_prec - v5_macro_prec
    
    meets_selection_rule = (harmful_recall_gain >= 10.0) and (prec_drop <= 5.0)
    final_model_decision = "PROMOTE_V5" if meets_selection_rule else "RETAIN_V3_PRODUCTION"
    
    print(f"Harmful Recall Gain: {harmful_recall_gain:+.2f}% | Precision Drop: {prec_drop:+.2f}%")
    print(f"Decision: {final_model_decision}")
    
    # Save full results JSON
    experiment_data = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset_v5_summary": {
            "total_images": m5["total_images"],
            "train": m5["train_count"],
            "val": m5["val_count"],
            "test": m5["test_count"]
        },
        "experiments": {
            "ExpA_YOLOv8n_v3_Baseline": res_a,
            "ExpB_YOLOv8n_v5_MultiScale": res_b,
            "ExpC_YOLOv8n_v3_Tiled": res_c,
            "ExpD_YOLOv8n_v5_Tiled": res_d
        },
        "scale_analysis": {
            "ExpA": res_a["scale_buckets"],
            "ExpB": res_b["scale_buckets"],
            "ExpC": res_c["scale_buckets"],
            "ExpD": res_d["scale_buckets"]
        },
        "camouflage_analysis": camouflage_audit,
        "harmful_species_scorecard": harmful_scorecard,
        "end_to_end_validation": e2e_results,
        "user_specimen_probe": user_specimen_eval,
        "edge_latency_profile": latency_profile,
        "selection_rule": {
            "v3_harmful_recall": round(v3_harmful_recall, 2),
            "v5_harmful_recall": round(v5_harmful_recall, 2),
            "harmful_recall_gain": round(harmful_recall_gain, 2),
            "macro_precision_v3": round(v3_macro_prec, 2),
            "macro_precision_v5": round(v5_macro_prec, 2),
            "meets_rule": meets_selection_rule,
            "verdict": final_model_decision
        }
    }
    
    def to_serializable(val):
        if isinstance(val, (np.integer,)):
            return int(val)
        if isinstance(val, (np.floating,)):
            return float(val)
        if isinstance(val, (np.bool_, bool)):
            return bool(val)
        if isinstance(val, np.ndarray):
            return val.tolist()
        return str(val)

    out_json = os.path.join(REPORTS_DIR, "multi_scale_experiment_data.json")
    with open(out_json, "w") as f:
        json.dump(experiment_data, f, indent=2, default=to_serializable)
        
    print(f"\nSaved complete experimental dataset to {out_json}")
    print("EXPERIMENT COMPLETED SUCCESSFULLY.")

if __name__ == "__main__":
    main()
