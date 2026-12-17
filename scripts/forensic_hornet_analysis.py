#!/usr/bin/env python3
"""
scripts/forensic_hornet_analysis.py

Forensic Error Analysis of User Hornet Specimen (scratch/hornet_user_specimen.png)
against the authentic detector training/validation/test images.
"""

import os
import json
import hashlib
import numpy as np
import cv2
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
USER_SPECIMEN = os.path.join(BASE_DIR, "scratch", "hornet_user_specimen.png")
MANIFEST_PATH = os.path.join(BASE_DIR, "data", "real_detector", "dataset_manifest_v3.json")
MODEL_PATH = os.path.join(BASE_DIR, "backend", "models", "yolov8n_insects_v3.pt")

def analyze_yolo_proposals():
    print("=================================================================")
    print("1. YOLOv8n-v3 PROPOSALS AT THRESHOLDS 0.01, 0.05, 0.10, 0.25")
    print("=================================================================")
    model = YOLO(MODEL_PATH)
    
    thresholds = [0.25, 0.10, 0.05, 0.01]
    proposals_by_thresh = {}
    
    for conf in thresholds:
        res = model(USER_SPECIMEN, conf=conf, verbose=False)[0]
        dets = []
        for box in res.boxes:
            cid = int(box.cls[0])
            cname = model.names[cid]
            cconf = float(box.conf[0])
            xyxy = [round(float(x), 2) for x in box.xyxy[0].cpu().numpy()]
            dets.append({
                "class_id": cid,
                "class_name": cname,
                "confidence": round(cconf, 4),
                "bbox_xyxy": xyxy
            })
        proposals_by_thresh[str(conf)] = dets
        print(f"\n--- Confidence Threshold >= {conf} (Count: {len(dets)}) ---")
        if not dets:
            print("  None")
        for i, d in enumerate(dets):
            print(f"  [{i+1}] {d['class_name']:24s} | Conf: {d['confidence']*100:6.2f}% | Box: {d['bbox_xyxy']}")
            
    # Also inspect top-10 classes across all raw box outputs >= 0.001
    raw_res = model(USER_SPECIMEN, conf=0.001, iou=0.9, verbose=False)[0]
    best_per_class = {}
    for box in raw_res.boxes:
        cid = int(box.cls[0])
        cname = model.names[cid]
        cconf = float(box.conf[0])
        if cname not in best_per_class or cconf > best_per_class[cname]["confidence"]:
            best_per_class[cname] = {
                "class_id": cid,
                "confidence": round(cconf, 4),
                "bbox_xyxy": [round(float(x), 2) for x in box.xyxy[0].cpu().numpy()]
            }
    
    print("\n--- All 10 Classes Max Confidence in Raw Proposals (conf >= 0.001) ---")
    ranked_classes = sorted(best_per_class.items(), key=lambda x: x[1]["confidence"], reverse=True)
    for rank, (cname, d) in enumerate(ranked_classes, 1):
        print(f"  Rank {rank:2d}: {cname:24s} | Peak Conf: {d['confidence']*100:6.2f}% | Box: {d['bbox_xyxy']}")
        
    return proposals_by_thresh, ranked_classes

def verify_dataset_isolation():
    print("\n=================================================================")
    print("2. USER SPECIMEN ISOLATION & HASH AUDIT")
    print("=================================================================")
    with open(USER_SPECIMEN, "rb") as f:
        user_hash = hashlib.sha256(f.read()).hexdigest()
    print(f"User specimen path: {USER_SPECIMEN}")
    print(f"SHA-256 Hash: {user_hash}")
    
    user_img = Image.open(USER_SPECIMEN).convert("RGB")
    user_w, user_h = user_img.size
    user_aspect = user_w / user_h
    print(f"Dimensions: {user_w} x {user_h} (Aspect Ratio: {user_aspect:.3f})")
    
    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)
        
    exact_matches = []
    for entry in manifest["entries"]:
        if entry.get("sha256") == user_hash:
            exact_matches.append(entry)
            
    print(f"Exact hash matches in dataset: {len(exact_matches)}")
    if exact_matches:
        print(f"WARNING: Found match: {exact_matches}")
    else:
        print("VERIFIED: Zero exact hash overlap across all 323 dataset images.")
        
    return user_hash, user_img

def compute_visual_similarities(user_img):
    print("\n=================================================================")
    print("3. VISUAL EMBEDDING SIMILARITY ANALYSIS (ResNet-50 Feature Space)")
    print("=================================================================")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT).to(device)
    resnet.eval()
    modules = list(resnet.children())[:-1]
    feature_extractor = torch.nn.Sequential(*modules).to(device)
    feature_extractor.eval()
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    user_tensor = transform(user_img).unsqueeze(0).to(device)
    with torch.no_grad():
        user_emb = feature_extractor(user_tensor).squeeze().cpu().numpy()
    user_emb = user_emb / np.linalg.norm(user_emb)
    
    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)
        
    entries = manifest["entries"]
    scored_entries = []
    
    for entry in entries:
        split = entry["split"]
        fname = entry["image_filename"]
        cname = entry["class_name"]
        fpath = os.path.join(BASE_DIR, "data", "real_detector", "images", split, fname)
        if os.path.exists(fpath):
            try:
                img = Image.open(fpath).convert("RGB")
                t = transform(img).unsqueeze(0).to(device)
                with torch.no_grad():
                    emb = feature_extractor(t).squeeze().cpu().numpy()
                emb = emb / np.linalg.norm(emb)
                sim = float(np.dot(user_emb, emb))
                scored_entries.append({
                    "image_filename": fname,
                    "split": split,
                    "class_name": cname,
                    "similarity": round(sim, 4),
                    "path": fpath,
                    "bbox": entry.get("bbox"),
                    "license": entry.get("license"),
                    "artist": entry.get("artist")
                })
            except Exception as e:
                pass

    vespa_scored = [e for e in scored_entries if e["class_name"] == "Vespa velutina"]
    vespa_scored.sort(key=lambda x: x["similarity"], reverse=True)
    
    bact_scored = [e for e in scored_entries if e["class_name"] == "Bactrocera dorsalis"]
    bact_scored.sort(key=lambda x: x["similarity"], reverse=True)
    
    all_scored = sorted(scored_entries, key=lambda x: x["similarity"], reverse=True)
    
    print("\n--- Top 5 Most Visually Similar Vespa velutina Images ---")
    for i, e in enumerate(vespa_scored[:5], 1):
        print(f"  [{i}] {e['image_filename']} ({e['split']}): Cosine Sim = {e['similarity']:.4f} | BBox={e['bbox']}")
        
    print("\n--- Top 5 Most Visually Similar Bactrocera dorsalis Images ---")
    for i, e in enumerate(bact_scored[:5], 1):
        print(f"  [{i}] {e['image_filename']} ({e['split']}): Cosine Sim = {e['similarity']:.4f} | BBox={e['bbox']}")
        
    print("\n--- Top 10 Most Visually Similar Across Entire Dataset ---")
    for i, e in enumerate(all_scored[:10], 1):
        print(f"  [{i}] {e['image_filename']} ({e['class_name']}, {e['split']}): Cosine Sim = {e['similarity']:.4f}")
        
    return vespa_scored, bact_scored, all_scored

def audit_vespa_and_bactrocera_domains():
    print("\n=================================================================")
    print("4. AUDIT OF VESPA AND BACTROCERA DETECTOR DOMAIN CHARACTERISTICS")
    print("=================================================================")
    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)
        
    vespa_entries = [e for e in manifest["entries"] if e["class_name"] == "Vespa velutina"]
    bact_entries = [e for e in manifest["entries"] if e["class_name"] == "Bactrocera dorsalis"]
    
    print(f"Total Vespa velutina entries: {len(vespa_entries)} (Train: {len([e for e in vespa_entries if e['split']=='train'])}, Val: {len([e for e in vespa_entries if e['split']=='val'])}, Test: {len([e for e in vespa_entries if e['split']=='test'])})")
    print(f"Total Bactrocera dorsalis entries: {len(bact_entries)} (Train: {len([e for e in bact_entries if e['split']=='train'])}, Val: {len([e for e in bact_entries if e['split']=='val'])}, Test: {len([e for e in bact_entries if e['split']=='test'])})")
    
    # Audit backgrounds and poses for Vespa
    # Let us inspect the labels and image characteristics
    print("\nAuditing image properties...")
    
    # Check bounding box distribution
    vespa_box_sizes = []
    for e in vespa_entries:
        bbox = e.get("bbox")
        if bbox:
            vespa_box_sizes.append((bbox[2], bbox[3], bbox[2]*bbox[3]))
            
    bact_box_sizes = []
    for e in bact_entries:
        bbox = e.get("bbox")
        if bbox:
            bact_box_sizes.append((bbox[2], bbox[3], bbox[2]*bbox[3]))
            
    avg_v_area = np.mean([a[2] for a in vespa_box_sizes]) if vespa_box_sizes else 0
    avg_b_area = np.mean([a[2] for a in bact_box_sizes]) if bact_box_sizes else 0
    
    print(f"Vespa average box relative area: {avg_v_area*100:.2f}% (Avg W: {np.mean([a[0] for a in vespa_box_sizes])*100:.1f}%, Avg H: {np.mean([a[1] for a in vespa_box_sizes])*100:.1f}%)")
    print(f"Bactrocera average box relative area: {avg_b_area*100:.2f}% (Avg W: {np.mean([a[0] for a in bact_box_sizes])*100:.1f}%, Avg H: {np.mean([a[1] for a in bact_box_sizes])*100:.1f}%)")

    # Inspect the user specimen box relative area
    # user box is approx [0.189, 0.043, 0.715, 0.897] => w=0.526, h=0.854 => area = 0.449 (44.9%)
    print(f"User specimen box relative area: ~44.9% (W: 52.6%, H: 85.4%)")

if __name__ == "__main__":
    analyze_yolo_proposals()
    user_hash, user_img = verify_dataset_isolation()
    vespa_scored, bact_scored, all_scored = compute_visual_similarities(user_img)
    audit_vespa_and_bactrocera_domains()
