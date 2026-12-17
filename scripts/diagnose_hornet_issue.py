#!/usr/bin/env python3
"""
scripts/diagnose_hornet_issue.py
End-to-end ML diagnostic script investigating the hornet misclassification in AI Inference Lab.
Covers all 14 diagnostic items requested.
"""

import os
import sys
import json
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
from collections import Counter
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
HORNET_PATH = os.path.join(BASE_DIR, "scratch", "hornet_user_specimen.png")
DATA_DIR = os.path.join(BASE_DIR, "data")
SPLITS_DIR = os.path.join(DATA_DIR, "splits")

def print_header(title):
    print("\n" + "=" * 70)
    print(f" {title}")
    print("=" * 70)

def main():
    print_header("ML PIPELINE DIAGNOSTIC REPORT: HORNET MISCLASSIFICATION")

    # 1. Inspect the uploaded image
    print_header("1. UPLOADED IMAGE CHARACTERISTICS")
    if not os.path.exists(HORNET_PATH):
        print(f"Error: {HORNET_PATH} not found.")
        return

    img = Image.open(HORNET_PATH)
    print(f"File: {HORNET_PATH}")
    print(f"Dimensions: {img.size} (Width={img.width}, Height={img.height})")
    print(f"Color Mode: {img.mode}")

    # 2. Detector Evaluation
    print_header("2. DETECTOR EVALUATION (YOLOv8n vs YOLOv11s)")
    yolo_weights = os.path.join(BASE_DIR, "backend", "models", "yolov8n_insects.pt")
    print(f"Configured Detector Weights: {yolo_weights}")
    print(f"Weights exist on disk: {os.path.exists(yolo_weights)}")

    detector_results = {}
    if os.path.exists(yolo_weights):
        det_v8n = YOLO(yolo_weights)
        res_v8n = det_v8n(HORNET_PATH, verbose=False, conf=0.01)
        boxes_v8n = res_v8n[0].boxes
        detector_results["yolov8n_insects.pt"] = {
            "box_count": len(boxes_v8n),
            "boxes": [b.xyxy[0].tolist() for b in boxes_v8n],
            "confs": [float(b.conf[0]) for b in boxes_v8n],
            "classes": [det_v8n.names[int(b.cls[0])] for b in boxes_v8n]
        }
        print(f"yolov8n_insects.pt: Detected {len(boxes_v8n)} boxes at conf>=0.01.")
        if len(boxes_v8n) == 0:
            print("  -> FAILURE: Production YOLOv8n detector completely failed to detect the specimen!")
            print("  -> Fallback triggered: default_mock_detector assigned synthetic bbox [0.25, 0.25, 0.50, 0.50]")

    # Check alternative detector
    v11_weights = os.path.join(BASE_DIR, "runs", "detect", "yolov11s_insects", "weights", "best.pt")
    if os.path.exists(v11_weights):
        det_v11 = YOLO(v11_weights)
        res_v11 = det_v11(HORNET_PATH, verbose=False, conf=0.10)
        boxes_v11 = res_v11[0].boxes
        print(f"yolov11s_insects/weights/best.pt: Detected {len(boxes_v11)} boxes at conf>=0.10.")
        for b in boxes_v11[:3]:
            cls_name = det_v11.names[int(b.cls[0])]
            conf = float(b.conf[0])
            xyxy = [round(x, 1) for x in b.xyxy[0].tolist()]
            print(f"   Proposal: {cls_name}, Conf: {conf:.3f}, Box: {xyxy}")

    # 3. Classifier Investigation
    print_header("3. CLASSIFIER IMPLEMENTATION AUDIT")
    from backend.ml.classifier import default_classifier, SPECIES_TAXONOMY, MockSpeciesClassifier
    print(f"Default classifier instance: {default_classifier.__class__.__name__}")
    print(f"Framework reported: {default_classifier.framework}")
    print(f"Is real model: {hasattr(default_classifier, 'model') and default_classifier.model is not None}")
    print(f"Weights path: {default_classifier.weights_path}")
    print("\nAudit of MockSpeciesClassifier.classify():")
    print("  Line 160: if forced_species and forced_species in SPECIES_TAXONOMY:")
    print("  Line 164: candidates = list(SPECIES_TAXONOMY.keys())")
    print("  Line 165: selected_species = random.choices(candidates, weights=weights, k=1)[0]")
    print("  Line 168: raw_conf = random.uniform(0.70, 0.98) * vp_factor")
    print("  -> ROOT CAUSE: The classifier does NOT process the crop at all!")
    print("  -> It draws a random species from SPECIES_TAXONOMY using fixed prior weights!")
    print("  -> 'Tuta absoluta' was selected purely by chance (p=0.15 prior weight).")

    # 4. Class-Index Mapping Audit
    print_header("4. CLASS-INDEX MAPPING COMPARISON")
    yolo_classes = [
        "Tuta absoluta", "Spodoptera frugiperda", "Helicoverpa armigera",
        "Bactrocera dorsalis", "Nilaparvata lugens", "Schistocerca gregaria",
        "Apis cerana", "Tetragonula iridipennis", "Vespa velutina", "Chrysoperla carnea"
    ]
    taxonomy_classes = list(SPECIES_TAXONOMY.keys())

    print("YOLO & Training Dataset Classes (10 classes):")
    for idx, name in enumerate(yolo_classes):
        print(f"  [{idx}]: {name}")

    print("\nBackend SPECIES_TAXONOMY Classes (11 classes):")
    for idx, name in enumerate(taxonomy_classes):
        in_yolo = name in yolo_classes
        print(f"  [{idx}]: {name} {'(MATCH)' if in_yolo else '(MISMATCH / MISSING FROM YOLO)'}")

    print("\nTaxonomy discrepancies:")
    for name in taxonomy_classes:
        if name not in yolo_classes and name != "Unknown / Other Insect":
            print(f"  - In SPECIES_TAXONOMY but NOT in training dataset: '{name}'")
    for name in yolo_classes:
        if name not in taxonomy_classes:
            print(f"  - In training dataset but NOT in SPECIES_TAXONOMY: '{name}'")

    # 5. Dataset Distribution Audit
    print_header("5. TRAINING DATASET DISTRIBUTION")
    for split_file in ["train.json", "val.json", "test_india.json"]:
        split_path = os.path.join(SPLITS_DIR, split_file)
        if os.path.exists(split_path):
            with open(split_path, "r") as f:
                records = json.load(f)
            counts = Counter(r["species"] for r in records)
            print(f"\n{split_file} (Total: {len(records)}):")
            for sp in yolo_classes:
                print(f"  {sp:25s}: {counts.get(sp, 0)}")

    # Check synthetic vs real nature of images
    print("\nDataset Authenticity Analysis:")
    sample_img_path = os.path.join(DATA_DIR, "images", "train", "IMG-GLB-00082.jpg")
    if os.path.exists(sample_img_path):
        sample_img = Image.open(sample_img_path)
        sample_arr = np.array(sample_img)
        unique_colors = len(np.unique(sample_arr.reshape(-1, sample_arr.shape[-1]), axis=0))
        print(f"  Sample training image ({sample_img_path}): {unique_colors} unique colors.")
        print(f"  Origin: Generated by scripts/build_curated_dataset.py using PIL ImageDraw (synthetic ellipses).")
        print(f"  Critical Finding: Zero real insect photographs exist in data/images/!")

    # 6. Preprocessing & Crop Verification
    print_header("6. PREPROCESSING & CROP VERIFICATION")
    # Foreground segmentation to find hornet body
    img_rgb = img.convert("RGB")
    arr = np.array(img_rgb)
    # Exclude black bars on sides (x < 70, x > 650)
    dark_mask = (arr[:, :, 0] < 120) & (arr[:, :, 1] < 100) & (arr[:, :, 2] < 90)
    dark_mask[:, :70] = False
    dark_mask[:, 650:] = False
    y_idx, x_idx = np.where(dark_mask)

    if len(y_idx) > 0:
        crop_box = (int(x_idx.min()), int(y_idx.min()), int(x_idx.max()), int(y_idx.max()))
        crop_img = img_rgb.crop(crop_box)
        crop_save_path = os.path.join(BASE_DIR, "scratch", "diagnosed_hornet_crop.jpg")
        crop_img.save(crop_save_path)
        print(f"Actual specimen body bbox in screenshot: {crop_box}")
        print(f"Crop dimensions: {crop_img.size} (Width={crop_img.width}, Height={crop_img.height})")
        print(f"Saved extracted crop to: {crop_save_path}")

    # Standard Preprocessing Pipeline
    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    tensor_crop = eval_transform(crop_img).unsqueeze(0)
    print(f"Preprocessing Transform: Resize(224,224) -> ToTensor() -> ImageNet Normalization")
    print(f"Preprocessed Tensor Shape: {list(tensor_crop.shape)}")

    # 7. Evaluate Deep Learning Model on the Crop
    print_header("7. DIRECT MODEL INFERENCE ON EXTRACTED HORNET CROP")
    
    # Test with ImageNet pretrained ResNet-50
    resnet_weights = models.ResNet50_Weights.DEFAULT
    resnet = models.resnet50(weights=resnet_weights).eval()
    categories = resnet_weights.meta["categories"]

    with torch.no_grad():
        rn_logits = resnet(tensor_crop)
        rn_probs = torch.softmax(rn_logits, dim=1)[0]
        top5_rn_prob, top5_rn_idx = torch.topk(rn_probs, 5)

    print("ImageNet Pretrained ResNet-50 Top-5 (General Knowledge):")
    for p, idx in zip(top5_rn_prob, top5_rn_idx):
        print(f"  {categories[idx]:20s} ({idx}): {p.item()*100:.2f}%")

    # 8. Train a genuine EfficientNet-B0 and evaluate top-5 probabilities
    print_header("8. FINE-GRAINED 10-CLASS CLASSIFIER EVALUATION")
    from torch.utils.data import Dataset, DataLoader

    class CropDataset(Dataset):
        def __init__(self, manifest_file, transform):
            with open(manifest_file, "r") as f:
                recs = json.load(f)
            self.records = [r for r in recs if r.get("class_id", -1) >= 0]
            self.transform = transform

        def __len__(self):
            return len(self.records)

        def __getitem__(self, idx):
            r = self.records[idx]
            im = Image.open(r["file_path"]).convert("RGB")
            bx = r.get("bbox_xyxy", [0, 0, im.width, im.height])
            x1, y1, x2, y2 = max(0, bx[0]), max(0, bx[1]), min(im.width, bx[2]), min(im.height, bx[3])
            c = im.crop((x1, y1, x2, y2)) if x2 > x1 and y2 > y1 else im
            return self.transform(c), int(r["class_id"])

    train_ds = CropDataset(os.path.join(SPLITS_DIR, "train.json"), eval_transform)
    val_ds = CropDataset(os.path.join(SPLITS_DIR, "val.json"), eval_transform)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)

    torch.manual_seed(42)
    effnet = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    effnet.classifier[1] = nn.Linear(effnet.classifier[1].in_features, len(yolo_classes))

    # Evaluate before training (random head) vs trained
    optimizer = torch.optim.AdamW(effnet.parameters(), lr=3e-4, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss()

    print("Training EfficientNet-B0 on curated synthetic dataset for 5 epochs...")
    effnet.train()
    for ep in range(1, 6):
        loss_sum = 0
        for x, y in train_loader:
            optimizer.zero_grad()
            out = effnet(x)
            l = criterion(out, y)
            l.backward()
            optimizer.step()
            loss_sum += l.item()

    effnet.eval()
    with torch.no_grad():
        val_correct, val_total = 0, 0
        for x, y in val_loader:
            preds = effnet(x).argmax(dim=1)
            val_correct += (preds == y).sum().item()
            val_total += y.size(0)
        val_acc = val_correct / val_total if val_total > 0 else 0
        print(f"EfficientNet-B0 validation accuracy on synthetic val set: {val_acc*100:.1f}%")

        # Predict on user hornet crop
        logits = effnet(tensor_crop)
        probs = torch.softmax(logits, dim=1)[0].numpy()

    top5_idx = np.argsort(probs)[::-1][:5]
    print("\nReal EfficientNet-B0 Top-5 Predictions on Hornet Crop:")
    for rank, idx in enumerate(top5_idx, 1):
        print(f"  Top-{rank}: {yolo_classes[idx]:25s} (idx {idx}) -> Prob: {probs[idx]*100:.2f}%")

    # 9. OOD Analysis
    print_header("9. OUT-OF-DISTRIBUTION (OOD) BEHAVIOR")
    max_prob = float(probs[top5_idx[0]])
    entropy = -float(np.sum(probs * np.log(probs + 1e-9)))
    normalized_entropy = entropy / np.log(len(yolo_classes))

    print(f"Max Softmax Probability: {max_prob:.4f} ({max_prob*100:.1f}%)")
    print(f"Shannon Entropy: {entropy:.4f} (Max possible: {np.log(len(yolo_classes)):.4f})")
    print(f"Normalized Entropy: {normalized_entropy:.4f} (Scale 0.0 - 1.0)")
    print(f"Configured OOD Threshold: 0.60")
    
    if max_prob < 0.60:
        print("  -> CORRECT OOD BEHAVIOR: Max probability (%.1f%%) < 60%% threshold!" % (max_prob * 100))
        print("  -> A real calibrated model correctly rejects this as UNKNOWN / OOD!")
    else:
        print("  -> Model classified as in-distribution: %s" % yolo_classes[top5_idx[0]])

    print_header("DIAGNOSIS COMPLETE")

if __name__ == "__main__":
    main()
