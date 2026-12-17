#!/usr/bin/env python3
"""
scripts/prepare_class_agnostic_dataset.py

Prepares a class-agnostic insect detector dataset from the existing frozen splits:
- Maps all insect class indices (0..9) to 0 ("insect").
- Background negatives retain empty label files.
- Hardlinks existing images into data/class_agnostic_detector/images/ so Ultralytics YOLO binds to the class-agnostic labels without symlink resolution issues.
- Preserves the frozen held-out test split (40 images) completely.
- Creates dataset_agnostic.yaml with nc=1.
"""

import os
import shutil

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DATA_DIR = os.path.join(BASE_DIR, "data", "real_detector")
DEST_DATA_DIR = os.path.join(BASE_DIR, "data", "class_agnostic_detector")

os.makedirs(DEST_DATA_DIR, exist_ok=True)

splits = ["train", "val", "test"]

# 1. Create directory structure for images and labels
dest_images_dir = os.path.join(DEST_DATA_DIR, "images")
if os.path.islink(dest_images_dir):
    os.unlink(dest_images_dir)
elif os.path.exists(dest_images_dir):
    shutil.rmtree(dest_images_dir)

os.makedirs(dest_images_dir, exist_ok=True)

for split in splits:
    os.makedirs(os.path.join(DEST_DATA_DIR, "labels", split), exist_ok=True)
    os.makedirs(os.path.join(DEST_DATA_DIR, "images", split), exist_ok=True)

# 2. Hardlink images (0 disk space overhead, real filesystem entries)
linked_imgs = 0
for split in splits:
    src_img_dir = os.path.join(SRC_DATA_DIR, "images", split)
    dst_img_dir = os.path.join(DEST_DATA_DIR, "images", split)
    
    for f in os.listdir(src_img_dir):
        if f.endswith((".jpg", ".jpeg", ".png")):
            src_f = os.path.join(src_img_dir, f)
            dst_f = os.path.join(dst_img_dir, f)
            if os.path.exists(dst_f):
                os.remove(dst_f)
            os.link(src_f, dst_f)
            linked_imgs += 1

print(f"Hardlinked {linked_imgs} images into {dest_images_dir} (Train: {len(os.listdir(os.path.join(dest_images_dir, 'train')))}, Val: {len(os.listdir(os.path.join(dest_images_dir, 'val')))}, Test: {len(os.listdir(os.path.join(dest_images_dir, 'test')))})")

# 3. Process label files for each split
stats = {"train": 0, "val": 0, "test": 0, "total_boxes": 0}

for split in splits:
    src_lbl_dir = os.path.join(SRC_DATA_DIR, "labels", split)
    dst_lbl_dir = os.path.join(DEST_DATA_DIR, "labels", split)
    
    # Remove any stale cache files
    for cache_f in [f for f in os.listdir(dst_lbl_dir) if f.endswith(".cache")]:
        os.remove(os.path.join(dst_lbl_dir, cache_f))
        
    label_files = [f for f in os.listdir(src_lbl_dir) if f.endswith(".txt")]
    stats[split] = len(label_files)
    
    for fname in label_files:
        src_f = os.path.join(src_lbl_dir, fname)
        dst_f = os.path.join(dst_lbl_dir, fname)
        
        with open(src_f, "r") as sf, open(dst_f, "w") as df:
            for line in sf:
                parts = line.strip().split()
                if len(parts) >= 5:
                    new_line = f"0 {' '.join(parts[1:])}\n"
                    df.write(new_line)
                    stats["total_boxes"] += 1
                elif line.strip():
                    df.write(line)

print(f"Converted label files to class-agnostic (class 0 = 'insect'):")
print(f"  Train labels: {stats['train']}")
print(f"  Val labels:   {stats['val']}")
print(f"  Test labels:  {stats['test']}")
print(f"  Total bounding boxes mapped to 'insect': {stats['total_boxes']}")

# 4. Generate dataset_agnostic.yaml
yaml_path = os.path.join(DEST_DATA_DIR, "dataset_agnostic.yaml")
with open(yaml_path, "w") as f:
    f.write(f"path: {DEST_DATA_DIR}\n")
    f.write("train: images/train\n")
    f.write("val: images/val\n")
    f.write("test: images/test\n\n")
    f.write("nc: 1\n")
    f.write("names:\n")
    f.write("  0: 'insect'\n")

print(f"Generated YAML configuration: {yaml_path}")
print("Step 1 Class-Agnostic Dataset preparation complete.")
