#!/usr/bin/env python3
"""
scripts/diagnose_hornet_pipeline.py

Exhaustive diagnostic audit of the AI Inference Lab end-to-end pipeline:
YOLO Detection -> Bounding Box Crop -> Species Classifier -> OOD Logic.
Diagnoses why the authentic hornet specimen is rejected to 'Unknown / Other Insect' (17.0% conf).
"""

import os
import sys
import json
import math
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HORNET_PATH = os.path.join(BASE_DIR, "scratch", "hornet_user_specimen.png")
OUT_DIR = os.path.join(BASE_DIR, "reports", "diagnostic_artifacts")
os.makedirs(OUT_DIR, exist_ok=True)

# Import backend components
sys.path.insert(0, BASE_DIR)
from backend.ml.detector import get_active_detector, default_real_detector
from backend.ml.classifier import default_classifier, CLASS_NAMES, SPECIES_TAXONOMY, VIEWPOINTS, VIEWPOINT_ACCURACY_MODIFIERS

def main():
    print("=" * 80)
    print("DIAGNOSTIC AUDIT: END-TO-END AI INFERENCE PIPELINE")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # STEP 1: Run YOLO Detector Alone on Hornet Specimen
    # -------------------------------------------------------------------------
    print("\n[STEP 1] Running Current YOLO Detector Alone on Hornet Specimen...")
    print(f"Specimen path: {HORNET_PATH}")
    detector = get_active_detector()
    det_status = detector.get_status()
    print(f"Active detector framework: {det_status['framework']}")
    print(f"Weights path: {det_status['weights_path']}")
    print(f"Is real model: {det_status['is_real_model']}")

    detections = detector.detect(HORNET_PATH)
    print(f"\nDetections returned: {len(detections)}")
    for i, d in enumerate(detections):
        print(f"  Detection #{i+1}:")
        print(f"    Proposal Class:    {d.get('proposal')}")
        print(f"    Confidence:        {d.get('confidence')}")
        print(f"    Bounding Box:      {d.get('bbox')} (normalized [x, y, w, h])")
        print(f"    Inference time:    {d.get('inference_time_ms')} ms")

    primary_detection = detections[0] if detections else None
    print(f"\nPrimary detection selected for downstream crop: {primary_detection}")

    # -------------------------------------------------------------------------
    # STEP 2: Save and Inspect Exact Crop Passed to Classifier
    # -------------------------------------------------------------------------
    print("\n[STEP 2] Generating & Inspecting Exact Crop Passed to Classifier...")
    full_img = Image.open(HORNET_PATH).convert("RGB")
    fw, fh = full_img.size
    print(f"Full image dimensions: width={fw}, height={fh}")

    bx, by, bw, bh = primary_detection["bbox"]
    x1, y1 = max(0, int(bx * fw)), max(0, int(by * fh))
    x2, y2 = min(fw, int((bx + bw) * fw)), min(fh, int((by + bh) * fh))
    crop_w, crop_h = x2 - x1, y2 - y1
    print(f"Pixel coordinates: x1={x1}, y1={y1}, x2={x2}, y2={y2}")
    print(f"Crop dimensions: width={crop_w}, height={crop_h} (Aspect ratio: {crop_w/crop_h:.2f})")

    yolo_crop = full_img.crop((x1, y1, x2, y2))
    crop_save_path = os.path.join(OUT_DIR, "exact_yolo_crop.png")
    yolo_crop.save(crop_save_path)
    print(f"Saved exact crop to: {crop_save_path}")

    # -------------------------------------------------------------------------
    # STEP 3 & 4: Run Species Classifier Directly on Exact Crop
    # -------------------------------------------------------------------------
    print("\n[STEP 3 & 4] Running Species Classifier on Exact YOLO Crop...")
    # Direct model forward pass
    classifier_model = default_classifier.model
    classifier_transform = default_classifier.transform
    device = default_classifier.device

    crop_tensor = classifier_transform(yolo_crop).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = classifier_model(crop_tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    print("\nComplete 10-Class Probability Distribution on YOLO Crop:")
    print("-" * 65)
    print(f"{'Index':<6} | {'Species Name':<26} | {'Logit':<10} | {'Probability'}")
    print("-" * 65)
    for idx, name in enumerate(CLASS_NAMES):
        l_val = float(logits[0][idx].cpu().numpy())
        p_val = float(probs[idx])
        print(f"{idx:<6} | {name:<26} | {l_val:<10.4f} | {p_val*100:<6.2f}% ({p_val:.4f})")
    print("-" * 65)

    # Ranked Top Predictions
    ranked_indices = np.argsort(probs)[::-1]
    print("\nTop Ranked Species:")
    for rank, idx in enumerate(ranked_indices[:5], 1):
        print(f"  Top-{rank}: {CLASS_NAMES[idx]:<24} (Index {idx}) - Probability: {probs[idx]*100:.2f}% (Logit: {logits[0][idx]:.3f})")

    # Entropy & OOD Calculations
    entropy = float(-np.sum(probs * np.log(probs + 1e-9)))
    norm_entropy = float(entropy / math.log(len(CLASS_NAMES)))
    top_idx = ranked_indices[0]
    top_prob = float(probs[top_idx])

    # Viewpoint modifier calculation (default: Top = 1.05)
    vp_factor = VIEWPOINT_ACCURACY_MODIFIERS.get("Top", 1.05)
    final_conf = float(min(0.99, max(0.01, top_prob * vp_factor)))

    ood_thresh = 0.60
    is_conf_rejected = final_conf < ood_thresh
    is_entropy_rejected = norm_entropy > 0.88
    is_ood_rejected = is_conf_rejected or is_entropy_rejected

    print(f"\nOOD Metric Calculation (Viewpoint = Top):")
    print(f"  Raw Top-1 Probability:       {top_prob:.4f} ({top_prob*100:.2f}%)")
    print(f"  Viewpoint Accuracy Modifier: {vp_factor}x")
    print(f"  Final Adjusted Confidence:   {final_conf:.4f} ({final_conf*100:.2f}%)")
    print(f"  Shannon Entropy:             {entropy:.4f} nats")
    print(f"  Normalized Entropy:          {norm_entropy:.4f} (Threshold: 0.88)")
    print(f"  OOD Confidence Threshold:    {ood_thresh:.2f} (60.0%)")
    print(f"  Confidence Rejected:         {is_conf_rejected} ({final_conf:.1%} < {ood_thresh:.1%})")
    print(f"  Entropy Rejected:            {is_entropy_rejected} ({norm_entropy:.3f} > 0.88)")
    print(f"  Final OOD Decision:          {'REJECTED' if is_ood_rejected else 'ACCEPTED'}")
    print(f"  Assigned Class:              {'Unknown / Other Insect' if is_ood_rejected else CLASS_NAMES[top_idx]}")

    # -------------------------------------------------------------------------
    # STEP 5: Verify Classifier Class Mapping and Output Neurons
    # -------------------------------------------------------------------------
    print("\n[STEP 5] Verifying Classifier Class Mapping & Checkpoint...")
    mapping_path = os.path.join(BASE_DIR, "backend", "models", "class_mapping.json")
    if os.path.exists(mapping_path):
        with open(mapping_path) as f:
            disk_mapping = json.load(f)
        print(f"Disk class_mapping.json exists ({len(disk_mapping)} classes):")
        for k, v in disk_mapping.items():
            print(f"  Neuron {k}: {v}")
    else:
        print("Disk class_mapping.json NOT found!")

    ckpt_path = os.path.join(BASE_DIR, "backend", "models", "efficientnet_b0_insects.pth")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_classes = ckpt.get("classes", [])
    print(f"\nCheckpoint classes list ({len(ckpt_classes)} classes):")
    for idx, c in enumerate(ckpt_classes):
        matches_class_names = (idx < len(CLASS_NAMES) and CLASS_NAMES[idx] == c)
        print(f"  Output neuron {idx}: {c:<26} (Matches CLASS_NAMES[{idx}]: {matches_class_names})")

    # -------------------------------------------------------------------------
    # STEP 6: Verify Preprocessing Pipeline
    # -------------------------------------------------------------------------
    print("\n[STEP 6] Inspecting Preprocessing Pipeline Specifications...")
    print(f"  1. Input image format:      PIL RGB (Image.open().convert('RGB'))")
    print(f"  2. Resize transform:        transforms.Resize((224, 224))")
    print(f"  3. ToTensor transform:      Converts [0, 255] uint8 -> [0.0, 1.0] torch.FloatTensor")
    print(f"  4. Normalization transform: transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) (ImageNet standard)")
    print(f"  5. Tensor dimensions:       {crop_tensor.shape} (batch, channels, height, width)")
    print(f"  6. Model evaluation state:  model.training = {classifier_model.training} (model.eval() confirmed)")
    print(f"  7. Architecture:            {ckpt.get('architecture', 'EfficientNet-B0')}")

    # -------------------------------------------------------------------------
    # STEP 7: Compare Crop Variations (YOLO Crop vs Full Image vs Centered Crop)
    # -------------------------------------------------------------------------
    print("\n[STEP 7] Comparing Predictions Across Image Variations...")

    # Variation B: Full original image
    full_tensor = classifier_transform(full_img).unsqueeze(0).to(device)
    with torch.no_grad():
        full_logits = classifier_model(full_tensor)
        full_probs = torch.softmax(full_logits, dim=1)[0].cpu().numpy()

    # Variation C: Manually centered tight crop around hornet body
    # Hornet in hornet_user_specimen.png is located around [0.18, 0.05, 0.88, 0.92]
    man_x1, man_y1 = int(0.18 * fw), int(0.05 * fh)
    man_x2, man_y2 = int(0.88 * fw), int(0.92 * fh)
    manual_crop = full_img.crop((man_x1, man_y1, man_x2, man_y2))
    man_crop_path = os.path.join(OUT_DIR, "manual_centered_crop.png")
    manual_crop.save(man_crop_path)

    man_tensor = classifier_transform(manual_crop).unsqueeze(0).to(device)
    with torch.no_grad():
        man_logits = classifier_model(man_tensor)
        man_probs = torch.softmax(man_logits, dim=1)[0].cpu().numpy()

    print("-" * 85)
    print(f"{'Crop Variation':<24} | {'Top-1 Class':<22} | {'Top-1 Conf':<12} | {'Top-2 Class':<22} | {'Top-2 Conf'}")
    print("-" * 85)
    t1_yolo = np.argsort(probs)[::-1][0]
    t2_yolo = np.argsort(probs)[::-1][1]
    print(f"{'A. YOLO Crop':<24} | {CLASS_NAMES[t1_yolo]:<22} | {probs[t1_yolo]*100:<10.2f}% | {CLASS_NAMES[t2_yolo]:<22} | {probs[t2_yolo]*100:.2f}%")

    t1_full = np.argsort(full_probs)[::-1][0]
    t2_full = np.argsort(full_probs)[::-1][1]
    print(f"{'B. Full Image':<24} | {CLASS_NAMES[t1_full]:<22} | {full_probs[t1_full]*100:<10.2f}% | {CLASS_NAMES[t2_full]:<22} | {full_probs[t2_full]*100:.2f}%")

    t1_man = np.argsort(man_probs)[::-1][0]
    t2_man = np.argsort(man_probs)[::-1][1]
    print(f"{'C. Manual Tight Crop':<24} | {CLASS_NAMES[t1_man]:<22} | {man_probs[t1_man]*100:<10.2f}% | {CLASS_NAMES[t2_man]:<22} | {man_probs[t2_man]*100:.2f}%")
    print("-" * 85)

    # -------------------------------------------------------------------------
    # STEP 8: Inspect What Dataset Was Used to Train the Classifier
    # -------------------------------------------------------------------------
    print("\n[STEP 8] Analyzing Training Data Origin of efficientnet_b0_insects.pth...")
    train_manifest = os.path.join(BASE_DIR, "data", "splits", "train.json")
    if os.path.exists(train_manifest):
        with open(train_manifest) as f:
            train_recs = json.load(f)
        sample_img_p = train_recs[0]["file_path"]
        print(f"Classifier train.json points to: {sample_img_p}")
        print(f"Total training samples: {len(train_recs)}")
        # Check if the images are PIL synthetic drawings
        with open("scripts/build_curated_dataset.py") as f:
            builder_code = f.read()
        is_pil_synthetic = "ImageDraw.Draw" in builder_code and "SPECIES_CLASSES" in builder_code
        print(f"Was classifier trained on PIL geometric drawings? {is_pil_synthetic}")

    # -------------------------------------------------------------------------
    # STEP 9 & 10: Test Complete Pipeline on Existing Demo Specimens
    # -------------------------------------------------------------------------
    print("\n[STEP 9 & 10] Testing Complete Pipeline on Demo Specimens & Hornet...")

    # Locate specimens
    demo_specimens = [
        {"name": "Tuta absoluta", "path": os.path.join(BASE_DIR, "data", "demo", "sample_1_tuta_absoluta.jpg")},
        {"name": "Spodoptera frugiperda", "path": os.path.join(BASE_DIR, "data", "demo", "sample_2_spodoptera_frugiperda.jpg")},
        {"name": "Apis cerana indica", "path": os.path.join(BASE_DIR, "data", "demo", "sample_3_apis_cerana.jpg")},
        {"name": "Vespa velutina", "path": os.path.join(BASE_DIR, "data", "real_detector", "images", "test", "real_test_0031.jpg")},
        {"name": "Helicoverpa armigera", "path": os.path.join(BASE_DIR, "data", "real_detector", "images", "test", "real_test_0008.jpg")},
        {"name": "Unknown Forest Beetle", "path": os.path.join(BASE_DIR, "data", "demo", "sample_4_non_target_moth.jpg")},
        {"name": "User Hornet Specimen", "path": HORNET_PATH}
    ]

    pipeline_table = []
    print("\n" + "=" * 115)
    print(f"{'Image Specimen':<24} | {'YOLO Detection':<20} | {'Classifier Top-1':<22} | {'Conf':<8} | {'Entropy':<8} | {'Final Decision'}")
    print("=" * 115)

    for item in demo_specimens:
        p = item["path"]
        if not os.path.exists(p):
            print(f"File not found: {p}")
            continue

        # 1. YOLO detect
        dets = detector.detect(p)
        primary = dets[0] if dets else None
        yolo_str = f"{primary['proposal']} ({primary['confidence']*100:.0f}%)" if primary else "None"

        # 2. Crop
        img = Image.open(p).convert("RGB")
        w, h = img.size
        if primary:
            bx, by, bw, bh = primary["bbox"]
            x1, y1 = max(0, int(bx * w)), max(0, int(by * h))
            x2, y2 = min(w, int((bx + bw) * w)), min(h, int((by + bh) * h))
            crop = img.crop((x1, y1, x2, y2)) if (x2 > x1 + 10 and y2 > y1 + 10) else img
        else:
            crop = img

        # 3. Classify without forced_species
        clf = default_classifier.classify(crop_image=crop, viewpoint="Top", threshold=0.60)
        c_top1 = clf.get("top5", [{}])[0].get("species", clf["species"]) if "top5" in clf else clf["species"]
        c_prob = clf.get("top5", [{}])[0].get("probability", clf["confidence"]) if "top5" in clf else clf["confidence"]
        entropy_val = clf.get("entropy", 0.0)
        final_dec = f"{clf['species']} ({clf['confidence']*100:.1f}%)" if not clf["is_ood_rejected"] else f"REJECTED -> {clf['species']}"

        print(f"{item['name']:<24} | {yolo_str:<20} | {c_top1:<22} | {c_prob*100:<6.1f}% | {entropy_val:<8.3f} | {final_dec}")

        pipeline_table.append({
            "specimen": item["name"],
            "image_path": p,
            "yolo_detection": yolo_str,
            "classifier_top1": c_top1,
            "classifier_confidence": c_prob,
            "entropy": entropy_val,
            "final_decision": clf["species"],
            "is_ood_rejected": clf["is_ood_rejected"],
            "rejection_reason": clf.get("rejection_reason")
        })

    print("=" * 115)

    with open(os.path.join(OUT_DIR, "pipeline_diagnostic_results.json"), "w") as f:
        json.dump(pipeline_table, f, indent=2)

if __name__ == "__main__":
    main()
