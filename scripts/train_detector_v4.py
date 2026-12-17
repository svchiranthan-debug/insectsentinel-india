#!/usr/bin/env python3
"""
scripts/train_detector_v4.py

Trains YOLOv8n-v4 detector at 640x640:
- Uses updated dataset containing 7 authentic pinned Vespa velutina specimens
- Initializes from backend/models/yolov8n_insects_v3.pt
- Evaluates on validation split during training with early stopping
- Saves best weights to backend/models/yolov8n_insects_v4.pt
"""

import os
import shutil
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_YAML = os.path.join(BASE_DIR, "data", "real_detector", "dataset.yaml")
V3_WEIGHTS = os.path.join(BASE_DIR, "backend", "models", "yolov8n_insects_v3.pt")
OUTPUT_DIR = os.path.join(BASE_DIR, "runs", "detect", "yolov8n_real_v4_640")
MODELS_DIR = os.path.join(BASE_DIR, "backend", "models")
V4_DEST = os.path.join(MODELS_DIR, "yolov8n_insects_v4.pt")

def main():
    print(f"Starting YOLOv8n-v4 training...")
    print(f"Base weights: {V3_WEIGHTS}")
    print(f"Data config: {DATA_YAML}")
    
    # Load model from v3
    model = YOLO(V3_WEIGHTS)
    
    # Train
    results = model.train(
        data=DATA_YAML,
        epochs=30,
        imgsz=640,
        batch=16,
        device="mps",
        workers=0,
        project=os.path.join(BASE_DIR, "runs", "detect"),
        name="yolov8n_real_v4_640",
        exist_ok=True,
        patience=8,
        lr0=0.005,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=2.0,
        mosaic=0.5,
        mixup=0.0,
        close_mosaic=8,
        plots=True,
        verbose=True
    )
    
    # Locate best.pt
    best_pt = os.path.join(OUTPUT_DIR, "weights", "best.pt")
    if not os.path.exists(best_pt):
        best_pt = os.path.join(OUTPUT_DIR, "weights", "last.pt")
        
    print(f"\nTraining completed! Copying {best_pt} to {V4_DEST}")
    shutil.copy(best_pt, V4_DEST)
    
    # Copy relevant plots to reports directory
    reports_dir = os.path.join(BASE_DIR, "reports")
    plot_files = [
        ("confusion_matrix.png", "detector_v4_confusion_matrix.png"),
        ("confusion_matrix_normalized.png", "detector_v4_confusion_matrix_normalized.png"),
        ("BoxPR_curve.png", "detector_v4_BoxPR_curve.png"),
        ("BoxF1_curve.png", "detector_v4_BoxF1_curve.png"),
        ("results.png", "detector_v4_results.png")
    ]
    for src_name, dst_name in plot_files:
        src_path = os.path.join(OUTPUT_DIR, src_name)
        if os.path.exists(src_path):
            shutil.copy(src_path, os.path.join(reports_dir, dst_name))
            print(f"Copied {src_name} -> reports/{dst_name}")

if __name__ == "__main__":
    main()
