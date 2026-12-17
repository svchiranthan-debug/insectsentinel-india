#!/usr/bin/env python3
"""
scripts/train_class_agnostic_detector.py

Trains a class-agnostic YOLOv8n insect localizer on the frozen dataset:
- All insect annotations mapped to single class: "insect" (0).
- Identical frozen train/val/test splits.
- Zero leakage: test split completely untouched.
- Output checkpoint saved to backend/models/yolov8n_insects_agnostic.pt.
"""

import os
import shutil
import torch
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YAML_PATH = os.path.join(BASE_DIR, "data", "class_agnostic_detector", "dataset_agnostic.yaml")
MODELS_DIR = os.path.join(BASE_DIR, "backend", "models")
OUTPUT_PT = os.path.join(MODELS_DIR, "yolov8n_insects_agnostic.pt")
RUNS_DIR = os.path.join(BASE_DIR, "runs", "train", "yolov8n_insects_agnostic")

def main():
    print("=" * 70)
    print("TRAINING CLASS-AGNOSTIC YOLOv8n INSECT LOCALIZER (1 CLASS: INSECT)")
    print("=" * 70)
    
    # Initialize from standard pretrained YOLOv8n or v3 feature extractor
    base_model_path = os.path.join(MODELS_DIR, "yolov8n_insects_v3.pt")
    if not os.path.exists(base_model_path):
        base_model_path = "yolov8n.pt"
        
    print(f"Base weights: {base_model_path}")
    print(f"Data YAML:    {YAML_PATH}")
    
    model = YOLO(base_model_path)
    
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Training device: {device}")
    
    results = model.train(
        data=YAML_PATH,
        epochs=20,
        imgsz=640,
        batch=16,
        device=device,
        workers=0,
        project=os.path.join(BASE_DIR, "runs", "train"),
        name="yolov8n_insects_agnostic",
        exist_ok=True,
        patience=8,
        lr0=0.005,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=2.0,
        mosaic=0.5,
        mixup=0.0,
        degrees=10.0,
        fliplr=0.5,
        flipud=0.2,
        scale=0.5,
        plots=True,
        verbose=True
    )
    
    best_pt = os.path.join(RUNS_DIR, "weights", "best.pt")
    if not os.path.exists(best_pt):
        best_pt = os.path.join(RUNS_DIR, "weights", "last.pt")
        
    print(f"\nTraining completed! Copying {best_pt} -> {OUTPUT_PT}")
    shutil.copy(best_pt, OUTPUT_PT)
    print("Class-agnostic detector successfully trained and saved.")

if __name__ == "__main__":
    main()
