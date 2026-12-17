#!/usr/bin/env python3
"""
Independent Evaluation Script for the Real-Photograph Species Classifier
Evaluates on held-out test split, computes overall and per-class metrics,
confusion matrix, probability calibration, OOD specimens, and specific specimens
including scratch/hornet_user_specimen.png.
"""

import os
import sys
import json
import math
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torchvision import models, transforms

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

MANIFEST_PATH = os.path.join(BASE_DIR, "data", "real_detector", "dataset_manifest_v2.json")
REAL_MODEL_PATH = os.path.join(BASE_DIR, "backend", "models", "efficientnet_b0_insects_real.pth")
OLD_MODEL_PATH = os.path.join(BASE_DIR, "backend", "models", "efficientnet_b0_insects.pth")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)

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

def load_classifier(weights_path, device):
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    num_classes = len(ckpt.get("classes", CLASS_NAMES))
    model.classifier[1] = nn.Linear(in_features, num_classes)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    model.to(device)
    return model

def extract_crop(image_path, bbox, margin=0.10):
    with Image.open(image_path) as full_img:
        img_rgb = full_img.convert("RGB")
        w, h = img_rgb.size
        xc, yc, bw, bh = bbox
        half_w = (bw * (1.0 + margin)) / 2.0
        half_h = (bh * (1.0 + margin)) / 2.0
        x1 = max(0, int((xc - half_w) * w))
        y1 = max(0, int((yc - half_h) * h))
        x2 = min(w, int((xc + half_w) * w))
        y2 = min(h, int((yc + half_h) * h))
        if (x2 - x1) > 10 and (y2 - y1) > 10:
            return img_rgb.crop((x1, y1, x2, y2))
        return img_rgb

def evaluate_test_set(model, device, entries, images_base_dir):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_samples = [e for e in entries if e["split"] == "test" and not e.get("is_background", False)]
    
    y_true = []
    y_pred = []
    top3_correct = 0
    all_probs = []
    confidences = []
    entropies = []
    correct_confidences = []
    incorrect_confidences = []

    for entry in test_samples:
        filename = entry["image_filename"]
        img_path = os.path.join(images_base_dir, "test", filename)
        bbox = entry.get("bbox", [0.5, 0.5, 1.0, 1.0])
        label = int(entry["class_idx"])

        crop = extract_crop(img_path, bbox, margin=0.10)
        tensor = transform(crop).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        pred = int(np.argmax(probs))
        top3 = np.argsort(probs)[::-1][:3]
        conf = float(probs[pred])
        ent = float(-np.sum(probs * np.log(probs + 1e-9)))

        y_true.append(label)
        y_pred.append(pred)
        all_probs.append(probs)
        confidences.append(conf)
        entropies.append(ent)

        if label in top3:
            top3_correct += 1

        if pred == label:
            correct_confidences.append(conf)
        else:
            incorrect_confidences.append(conf)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    total = len(y_true)

    accuracy = float(np.mean(y_true == y_pred))
    top3_accuracy = top3_correct / total if total > 0 else 0.0

    # Confusion matrix
    num_classes = len(CLASS_NAMES)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    # Per-class metrics
    per_class = {}
    precisions = []
    recalls = []
    f1s = []

    for idx, cls_name in enumerate(CLASS_NAMES):
        tp = cm[idx, idx]
        fp = np.sum(cm[:, idx]) - tp
        fn = np.sum(cm[idx, :]) - tp
        support = int(np.sum(cm[idx, :]))

        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

        per_class[cls_name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support
        }

    macro_prec = float(np.mean(precisions))
    macro_rec = float(np.mean(recalls))
    macro_f1 = float(np.mean(f1s))

    return {
        "total_test_samples": total,
        "accuracy": round(accuracy, 4),
        "top1_accuracy": round(accuracy, 4),
        "top3_accuracy": round(top3_accuracy, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "avg_top1_confidence": round(float(np.mean(confidences)), 4),
        "avg_entropy": round(float(np.mean(entropies)), 4),
        "avg_correct_confidence": round(float(np.mean(correct_confidences)), 4) if correct_confidences else 0.0,
        "avg_incorrect_confidence": round(float(np.mean(incorrect_confidences)), 4) if incorrect_confidences else 0.0,
        "confidences": [round(c, 4) for c in confidences],
        "entropies": [round(e, 4) for e in entropies]
    }

def plot_confusion_matrix(cm, classes, output_path):
    cm_arr = np.array(cm)
    plt.figure(figsize=(10, 8))
    plt.imshow(cm_arr, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Real Species Classifier: Confusion Matrix (Held-out Test Set)")
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45, ha="right", fontsize=9)
    plt.yticks(tick_marks, classes, fontsize=9)

    thresh = cm_arr.max() / 2.0 if cm_arr.max() > 0 else 1.0
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            val = cm_arr[i, j]
            plt.text(j, i, format(val, "d"),
                     ha="center", va="center",
                     color="white" if val > thresh else "black",
                     fontweight="bold" if i == j and val > 0 else "normal")

    plt.ylabel("True Class")
    plt.xlabel("Predicted Class")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()

def evaluate_single_image(model, device, image_path, bbox=None, viewpoint="Top"):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    if bbox is not None:
        crop = extract_crop(image_path, bbox, margin=0.10)
    else:
        # Full image
        crop = Image.open(image_path).convert("RGB")

    tensor = transform(crop).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    top_idx = int(np.argmax(probs))
    top_prob = float(probs[top_idx])
    ent = float(-np.sum(probs * np.log(probs + 1e-9)))
    norm_ent = ent / math.log(len(CLASS_NAMES))

    vp_factor = 1.05 if viewpoint == "Top" else (1.00 if viewpoint == "Dorsal" else 0.90)
    adjusted_conf = min(0.99, max(0.01, top_prob * vp_factor))

    # OOD rule: threshold 0.60, norm_ent > 0.88
    is_ood = (adjusted_conf < 0.60) or (norm_ent > 0.88)
    final_class = "Unknown / Other Insect" if is_ood else CLASS_NAMES[top_idx]

    dist = [
        {"species": CLASS_NAMES[i], "logit": round(float(logits[0, i]), 4), "prob": round(float(probs[i]), 4)}
        for i in range(len(CLASS_NAMES))
    ]

    return {
        "predicted_class": CLASS_NAMES[top_idx],
        "top1_prob": round(top_prob, 4),
        "adjusted_confidence": round(adjusted_conf, 4),
        "entropy": round(ent, 4),
        "norm_entropy": round(norm_ent, 4),
        "is_ood": is_ood,
        "final_class": final_class,
        "distribution": dist
    }

def main():
    print("=" * 80)
    print("INDEPENDENT EVALUATION OF REAL SPECIES CLASSIFIER")
    print("=" * 80)

    device = torch.device("cpu")
    if torch.backends.mps.is_available():
        device = torch.device("mps")

    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)

    entries = manifest["entries"]
    images_dir = os.path.join(BASE_DIR, "data", "real_detector", "images")

    # Load new real classifier
    print(f"Loading new classifier: {REAL_MODEL_PATH}")
    new_model = load_classifier(REAL_MODEL_PATH, device)

    # 1. Test set evaluation
    print("\n[1] Evaluating on Held-Out Real Test Split (40 images)...")
    results = evaluate_test_set(new_model, device, entries, images_dir)

    print(f"  Overall Accuracy:    {results['accuracy']:.2%} ({results['accuracy']*results['total_test_samples']:.0f}/{results['total_test_samples']})")
    print(f"  Top-3 Accuracy:      {results['top3_accuracy']:.2%}")
    print(f"  Macro Precision:     {results['macro_precision']:.2%}")
    print(f"  Macro Recall:        {results['macro_recall']:.2%}")
    print(f"  Macro F1:            {results['macro_f1']:.2%}")
    print(f"  Avg Top-1 Conf:      {results['avg_top1_confidence']:.2%}")
    print(f"  Avg Entropy:         {results['avg_entropy']:.3f} nats")
    print(f"  Avg Correct Conf:    {results['avg_correct_confidence']:.2%}")
    print(f"  Avg Incorrect Conf:  {results['avg_incorrect_confidence']:.2%}")

    print("\nPer-Class Breakdown on Held-out Test Split:")
    print("-" * 65)
    print(f"{'Class Name':<25} | {'Prec':<7} | {'Recall':<7} | {'F1':<7} | {'Support':<7}")
    print("-" * 65)
    for cls, metrics in results["per_class"].items():
        print(f"{cls:<25} | {metrics['precision']:<7.2%} | {metrics['recall']:<7.2%} | {metrics['f1']:<7.2%} | {metrics['support']:<7}")
    print("-" * 65)

    # Save confusion matrix plot
    cm_path = os.path.join(REPORTS_DIR, "classifier_confusion_matrix.png")
    plot_confusion_matrix(results["confusion_matrix"], CLASS_NAMES, cm_path)
    print(f"\nSaved confusion matrix to: {cm_path}")

    # Copy to artifacts directory
    artifact_cm = os.path.join(
        "/Users/chiranthansv/.gemini/antigravity-ide/brain/44f9b5bd-09c0-49fc-a2d5-6c48b98effb3",
        "classifier_confusion_matrix.png"
    )
    import shutil
    shutil.copyfile(cm_path, artifact_cm)

    # 2. Compare against old classifier if exists
    if os.path.exists(OLD_MODEL_PATH):
        print("\n[2] Evaluating Old Synthetic Classifier on same Held-Out Real Test Split...")
        old_model = load_classifier(OLD_MODEL_PATH, device)
        old_results = evaluate_test_set(old_model, device, entries, images_dir)
        print(f"  Old Synthetic Classifier Real Test Accuracy: {old_results['accuracy']:.2%}")
        print(f"  Old Synthetic Classifier Avg Conf:          {old_results['avg_top1_confidence']:.2%}")
        print(f"  Old Synthetic Classifier Avg Entropy:       {old_results['avg_entropy']:.3f} nats")
    else:
        old_results = None

    # 3. Specific Target Specimens Testing
    print("\n[3] Testing Specific Real Target Specimens from Test Split...")
    specimen_tests = [
        ("Vespa velutina", os.path.join(images_dir, "test", "real_test_0031.jpg"), [0.4938, 0.4497, 0.8175, 0.8407]),
        ("Apis cerana", os.path.join(images_dir, "test", "real_test_0023.jpg"), [0.4578, 0.4907, 0.7359, 0.5847]),
        ("Tuta absoluta", os.path.join(images_dir, "test", "real_test_0000.jpg"), [0.2762, 0.6933, 0.5225, 0.46]),
        ("Spodoptera frugiperda", os.path.join(images_dir, "test", "real_test_0004.jpg"), [0.4828, 0.5703, 0.7437, 0.7438]),
        ("Helicoverpa armigera", os.path.join(images_dir, "test", "real_test_0008.jpg"), [0.5797, 0.4852, 0.5844, 0.7375]),
    ]

    specimen_eval_results = []
    for sp_name, img_path, bbox in specimen_tests:
        res = evaluate_single_image(new_model, device, img_path, bbox=bbox, viewpoint="Top")
        specimen_eval_results.append({
            "target": sp_name,
            "predicted": res["predicted_class"],
            "confidence": res["adjusted_confidence"],
            "entropy": res["entropy"],
            "is_ood": res["is_ood"],
            "final": res["final_class"]
        })
        print(f"  Target: {sp_name:<22} -> Pred: {res['predicted_class']:<22} | Conf: {res['adjusted_confidence']:.1%} | Ent: {res['entropy']:.2f} | Final: {res['final_class']}")

    # 4. Out-of-Distribution Specimens Testing
    print("\n[4] Testing Out-of-Distribution Specimens...")
    ood_beetle_path = os.path.join(BASE_DIR, "data", "demo", "sample_4_non_target_moth.jpg")
    ood_bg_path = os.path.join(images_dir, "test", "real_test_0039.jpg")

    ood_tests = []
    if os.path.exists(ood_beetle_path):
        res_beetle = evaluate_single_image(new_model, device, ood_beetle_path, viewpoint="Top")
        ood_tests.append({"name": "Unknown Forest Beetle", "res": res_beetle})
        print(f"  Unknown Forest Beetle: Pred={res_beetle['predicted_class']} Conf={res_beetle['adjusted_confidence']:.1%} Ent={res_beetle['entropy']:.2f} OOD_Rejected={res_beetle['is_ood']} -> Final={res_beetle['final_class']}")

    if os.path.exists(ood_bg_path):
        res_bg = evaluate_single_image(new_model, device, ood_bg_path, viewpoint="Top")
        ood_tests.append({"name": "Background Foliage Negative", "res": res_bg})
        print(f"  Background Negative:   Pred={res_bg['predicted_class']} Conf={res_bg['adjusted_confidence']:.1%} Ent={res_bg['entropy']:.2f} OOD_Rejected={res_bg['is_ood']} -> Final={res_bg['final_class']}")

    # 5. User Hornet Specimen Deep Dive
    print("\n[5] Authentic User Hornet Specimen Deep Dive...")
    hornet_path = os.path.join(BASE_DIR, "scratch", "hornet_user_specimen.png")
    # Using the exact YOLO bounding box: [0.182, 0.007, 0.738, 0.947]
    # normalized xc = 0.182 + 0.738/2 = 0.551, yc = 0.007 + 0.947/2 = 0.4805, bw = 0.738, bh = 0.947
    hornet_bbox = [0.551, 0.4805, 0.738, 0.947]
    hornet_res = evaluate_single_image(new_model, device, hornet_path, bbox=hornet_bbox, viewpoint="Top")

    print(f"\nUser Hornet Specimen Results on New Model:")
    print(f"  Predicted Class:       {hornet_res['predicted_class']}")
    print(f"  Raw Top-1 Prob:        {hornet_res['top1_prob']:.2%}")
    print(f"  Adjusted Confidence:   {hornet_res['adjusted_confidence']:.2%}")
    print(f"  Shannon Entropy:       {hornet_res['entropy']:.4f} nats")
    print(f"  Normalized Entropy:    {hornet_res['norm_entropy']:.4f}")
    print(f"  OOD Rejected:          {hornet_res['is_ood']}")
    print(f"  Final Decision:        {hornet_res['final_class']}")

    print("\nComplete Top-10 Probability Distribution on User Hornet:")
    print("-" * 65)
    print(f"{'Index':<5} | {'Species Name':<25} | {'Logit':<8} | {'Probability'}")
    print("-" * 65)
    sorted_dist = sorted(hornet_res["distribution"], key=lambda x: x["prob"], reverse=True)
    for idx, item in enumerate(sorted_dist):
        print(f"{idx:<5} | {item['species']:<25} | {item['logit']:<8.4f} | {item['prob']:<6.2%}")
    print("-" * 65)

    # Save probability calibration analysis JSON
    analysis_data = {
        "new_model_test_metrics": results,
        "old_model_test_metrics": old_results,
        "specific_specimens": specimen_eval_results,
        "ood_tests": [
            {
                "specimen": t["name"],
                "predicted": t["res"]["predicted_class"],
                "confidence": t["res"]["adjusted_confidence"],
                "entropy": t["res"]["entropy"],
                "is_ood": t["res"]["is_ood"],
                "final": t["res"]["final_class"]
            }
            for t in ood_tests
        ],
        "user_hornet_specimen": hornet_res
    }

    json_path = os.path.join(REPORTS_DIR, "classifier_probability_analysis.json")
    with open(json_path, "w") as f:
        json.dump(analysis_data, f, indent=2)
    print(f"\nSaved probability calibration analysis to: {json_path}")

if __name__ == "__main__":
    main()
