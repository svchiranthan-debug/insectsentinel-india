#!/usr/bin/env python3
"""
Fine-tuning script for EfficientNet-B0 on authentic insect crops from data/real_detector.
Uses ImageNet pretrained weights, realistic bounding-box crops, natural augmentations,
and class-weighted loss to address minor class representation imbalance.
Saves checkpoint to backend/models/efficientnet_b0_insects_real.pth.
"""

import os
import sys
import json
import random
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import torchvision.transforms as transforms

# Set seeds for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST_PATH = os.path.join(BASE_DIR, "data", "real_detector", "dataset_manifest_v2.json")
OUTPUT_MODEL_PATH = os.path.join(BASE_DIR, "backend", "models", "efficientnet_b0_insects_real.pth")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(os.path.dirname(OUTPUT_MODEL_PATH), exist_ok=True)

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

class InsectCropDataset(Dataset):
    """
    Loads authentic insect photograph and extracts realistic bounding-box crop.
    """
    def __init__(self, entries, images_base_dir, is_train=False):
        self.entries = [e for e in entries if not e.get("is_background", False)]
        self.images_base_dir = images_base_dir
        self.is_train = is_train

        if is_train:
            self.transform = transforms.Compose([
                transforms.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.85, 1.15)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.2),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]
        split = entry["split"]
        filename = entry["image_filename"]
        img_path = os.path.join(self.images_base_dir, split, filename)

        try:
            with Image.open(img_path) as full_img:
                img_rgb = full_img.convert("RGB")
                w, h = img_rgb.size
                bbox = entry.get("bbox", [0.5, 0.5, 1.0, 1.0])
                xc, yc, bw, bh = bbox

                # Add context margin to simulate YOLO detector proposals
                margin = random.uniform(0.05, 0.15) if self.is_train else 0.10
                half_w = (bw * (1.0 + margin)) / 2.0
                half_h = (bh * (1.0 + margin)) / 2.0

                x1 = max(0, int((xc - half_w) * w))
                y1 = max(0, int((yc - half_h) * h))
                x2 = min(w, int((xc + half_w) * w))
                y2 = min(h, int((yc + half_h) * h))

                if (x2 - x1) > 10 and (y2 - y1) > 10:
                    crop = img_rgb.crop((x1, y1, x2, y2))
                else:
                    crop = img_rgb
        except Exception as err:
            crop = Image.new("RGB", (224, 224), color=(128, 128, 128))

        tensor = self.transform(crop)
        label = int(entry["class_idx"])
        return tensor, label, filename

def main():
    print("=" * 80)
    print("EFFICIENTNET-B0 FINE-TUNING ON AUTHENTIC INSECT CROPS")
    print("=" * 80)

    # Device selection: use CPU or MPS
    # Note: On Apple Silicon with PyTorch 2.14, CPU or MPS both work; MPS gives GPU acceleration
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using device: Apple Silicon GPU (MPS)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using device: CUDA GPU")
    else:
        device = torch.device("cpu")
        print("Using device: CPU")

    # Load manifest
    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)

    entries = manifest["entries"]
    train_entries = [e for e in entries if e["split"] == "train"]
    val_entries = [e for e in entries if e["split"] == "val"]
    test_entries = [e for e in entries if e["split"] == "test"]

    images_dir = os.path.join(BASE_DIR, "data", "real_detector", "images")

    train_dataset = InsectCropDataset(train_entries, images_dir, is_train=True)
    val_dataset = InsectCropDataset(val_entries, images_dir, is_train=False)
    test_dataset = InsectCropDataset(test_entries, images_dir, is_train=False)

    print(f"Dataset splits (excluding background negatives):")
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Val samples:   {len(val_dataset)}")
    print(f"  Test samples:  {len(test_dataset)}")

    # Class distribution in training set for class-weighted loss
    class_counts = [0] * len(CLASS_NAMES)
    for e in train_dataset.entries:
        class_counts[e["class_idx"]] += 1

    total_samples = len(train_dataset)
    num_classes = len(CLASS_NAMES)
    weights = [total_samples / (num_classes * max(1, count)) for count in class_counts]
    class_weights_tensor = torch.tensor(weights, dtype=torch.float).to(device)
    print("Computed class weights for loss balancing:")
    for idx, (cls, cnt, w) in enumerate(zip(CLASS_NAMES, class_counts, weights)):
        print(f"  [{idx}] {cls:<24}: count={cnt:>2}, weight={w:.3f}")

    # DataLoaders
    batch_size = 16
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Initialize EfficientNet-B0 with ImageNet pretrained weights
    print("\nLoading pretrained EfficientNet-B0 (ImageNet-1K)...")
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    model = model.to(device)

    # Loss with label smoothing and class weights
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor, label_smoothing=0.05)

    # Phase 1: Warmup classifier head (3 epochs)
    print("\nPhase 1: Warmup classifier head (backbone frozen, 3 epochs)...")
    for param in model.features.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True

    head_optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-4)

    for epoch in range(1, 4):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for tensors, labels, _ in train_loader:
            tensors, labels = tensors.to(device), labels.to(device)
            head_optimizer.zero_grad()
            outputs = model(tensors)
            loss = criterion(outputs, labels)
            loss.backward()
            head_optimizer.step()

            running_loss += loss.item() * tensors.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        epoch_loss = running_loss / total
        epoch_acc = correct / total
        print(f"  Warmup Epoch {epoch}/3 - Loss: {epoch_loss:.4f} - Train Acc: {epoch_acc:.2%}")

    # Phase 2: Full Fine-tuning with differential learning rates (22 epochs)
    print("\nPhase 2: Fine-tuning full network with differential learning rates (22 epochs)...")
    for param in model.features.parameters():
        param.requires_grad = True

    optimizer = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": 6e-5, "weight_decay": 1e-4},
        {"params": model.classifier.parameters(), "lr": 5e-4, "weight_decay": 1e-4}
    ])

    total_epochs = 22
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=1e-6)

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": []
    }

    best_val_acc = 0.0
    best_val_loss = float("inf")
    best_state_dict = None
    patience = 8
    patience_counter = 0

    for epoch in range(1, total_epochs + 1):
        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for tensors, labels, _ in train_loader:
            tensors, labels = tensors.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(tensors)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * tensors.size(0)
            preds = outputs.argmax(dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

        scheduler.step()

        epoch_train_loss = train_loss / train_total
        epoch_train_acc = train_correct / train_total

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for tensors, labels, _ in val_loader:
                tensors, labels = tensors.to(device), labels.to(device)
                outputs = model(tensors)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * tensors.size(0)
                preds = outputs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        epoch_val_loss = val_loss / val_total
        epoch_val_acc = val_correct / val_total

        history["train_loss"].append(epoch_train_loss)
        history["train_acc"].append(epoch_train_acc)
        history["val_loss"].append(epoch_val_loss)
        history["val_acc"].append(epoch_val_acc)

        improved = False
        if epoch_val_acc > best_val_acc or (epoch_val_acc == best_val_acc and epoch_val_loss < best_val_loss):
            best_val_acc = epoch_val_acc
            best_val_loss = epoch_val_loss
            best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            improved = True
        else:
            patience_counter += 1

        mark = "★ BEST" if improved else ""
        print(f"Epoch {epoch:>2}/{total_epochs} - Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc:.2%} | Val Loss: {epoch_val_loss:.4f} Acc: {epoch_val_acc:.2%} {mark}")

        if patience_counter >= patience and epoch >= 14:
            print(f"Early stopping triggered at epoch {epoch} (no improvement in {patience} epochs).")
            break

    print(f"\nBest Validation Accuracy: {best_val_acc:.2%} (Loss: {best_val_loss:.4f})")

    # Save best checkpoint
    checkpoint = {
        "state_dict": best_state_dict,
        "classes": CLASS_NAMES,
        "architecture": "EfficientNet-B0",
        "input_size": [3, 224, 224],
        "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "best_val_accuracy": float(best_val_acc),
        "best_val_loss": float(best_val_loss),
        "training_dataset": "data/real_detector (authentic insect photographs)",
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "test_samples": len(test_dataset)
    }

    torch.save(checkpoint, OUTPUT_MODEL_PATH)
    print(f"Saved real-photograph classifier checkpoint to: {OUTPUT_MODEL_PATH}")

    # Plot training curves
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history["train_loss"], label="Train Loss", color="#3b82f6", lw=2)
    plt.plot(history["val_loss"], label="Val Loss", color="#ef4444", lw=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("EfficientNet-B0 Training & Validation Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot([acc * 100 for acc in history["train_acc"]], label="Train Acc", color="#3b82f6", lw=2)
    plt.plot([acc * 100 for acc in history["val_acc"]], label="Val Acc", color="#10b981", lw=2)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title(f"EfficientNet-B0 Accuracy (Best Val: {best_val_acc:.1%})")
    plt.grid(True, alpha=0.3)
    plt.legend()

    curves_path = os.path.join(REPORTS_DIR, "classifier_training_curves.png")
    plt.tight_layout()
    plt.savefig(curves_path, dpi=200)
    plt.close()
    print(f"Saved training curves to: {curves_path}")

    artifact_curves = os.path.join(
        "/Users/chiranthansv/.gemini/antigravity-ide/brain/44f9b5bd-09c0-49fc-a2d5-6c48b98effb3",
        "classifier_training_curves.png"
    )
    import shutil
    shutil.copyfile(curves_path, artifact_curves)

    with open(os.path.join(REPORTS_DIR, "classifier_training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

if __name__ == "__main__":
    main()
