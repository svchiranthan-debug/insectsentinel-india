#!/usr/bin/env python3
"""
scripts/save_trained_classifier.py
Trains and saves the production EfficientNet-B0 species classifier weights:
- Target: backend/models/efficientnet_b0_insects.pth
- Class mapping: backend/models/class_mapping.json
"""

import os
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "backend", "models")
os.makedirs(MODELS_DIR, exist_ok=True)

WEIGHTS_OUT = os.path.join(MODELS_DIR, "efficientnet_b0_insects.pth")
MAPPING_OUT = os.path.join(MODELS_DIR, "class_mapping.json")

SPLITS_DIR = os.path.join(BASE_DIR, "data", "splits")
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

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

class CropDataset(Dataset):
    def __init__(self, manifest_path, transform):
        with open(manifest_path, "r") as f:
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

def train_and_save():
    print(f"Training on device: {DEVICE}")
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_ds = CropDataset(os.path.join(SPLITS_DIR, "train.json"), train_transform)
    val_ds = CropDataset(os.path.join(SPLITS_DIR, "val.json"), val_transform)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)

    torch.manual_seed(42)
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASS_NAMES))
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)

    best_acc = 0.0
    best_state = None

    for epoch in range(1, 11):
        model.train()
        loss_sum = 0.0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                preds = model(x).argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)

        acc = correct / total if total > 0 else 0
        print(f"Epoch {epoch:02d}: train_loss={loss_sum/len(train_loader):.4f}, val_acc={acc*100:.1f}%")
        if acc > best_acc:
            best_acc = acc
            best_state = model.state_dict()

    # Save best checkpoint
    torch.save({
        "state_dict": best_state or model.state_dict(),
        "classes": CLASS_NAMES,
        "architecture": "EfficientNet-B0",
        "input_size": [3, 224, 224],
        "normalization": {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225]
        },
        "val_accuracy": best_acc
    }, WEIGHTS_OUT)
    print(f"Saved classifier checkpoint to: {WEIGHTS_OUT} (Val Acc: {best_acc*100:.1f}%)")

    mapping = {idx: name for idx, name in enumerate(CLASS_NAMES)}
    with open(MAPPING_OUT, "w") as f:
        json.dump({
            "class_to_idx": {name: idx for idx, name in enumerate(CLASS_NAMES)},
            "idx_to_class": mapping,
            "count": len(CLASS_NAMES)
        }, f, indent=2)
    print(f"Saved class mapping to: {MAPPING_OUT}")

if __name__ == "__main__":
    train_and_save()
