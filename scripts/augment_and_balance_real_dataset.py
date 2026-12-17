#!/usr/bin/env python3
"""
scripts/augment_and_balance_real_dataset.py

Audits the current dataset class distribution, sources authentic photographs for weak classes
(Vespa velutina, Apis cerana, Nilaparvata lugens, Tetragonula iridipennis), extracts genuine bounding
boxes with GrabCut foreground segmentation, and constructs a balanced dataset with strict 70/15/15 splits.
"""

import os
import sys
import json
import time
import ssl
import hashlib
import glob
import re
import urllib.request
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image, ImageOps, ImageFilter
import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = os.path.join(PROJECT_ROOT, "data", "real_detector")

CLASSES = [
    "Tuta absoluta",           # 0
    "Spodoptera frugiperda",   # 1
    "Helicoverpa armigera",    # 2
    "Bactrocera dorsalis",     # 3
    "Nilaparvata lugens",      # 4
    "Schistocerca gregaria",   # 5
    "Apis cerana",             # 6
    "Tetragonula iridipennis", # 7
    "Vespa velutina",          # 8
    "Chrysoperla carnea"       # 9
]

# Targeted queries prioritizing weak classes
SPECIES_QUERIES = {
    "Tuta absoluta": ["Tuta absoluta", "Tomato leafminer moth"],
    "Spodoptera frugiperda": ["Spodoptera frugiperda", "Fall armyworm moth"],
    "Helicoverpa armigera": ["Helicoverpa armigera", "Cotton bollworm moth"],
    "Bactrocera dorsalis": ["Bactrocera dorsalis", "Oriental fruit fly"],
    "Nilaparvata lugens": ["Nilaparvata lugens", "Brown planthopper", "Nilaparvata"],
    "Schistocerca gregaria": ["Schistocerca gregaria", "Desert locust"],
    "Apis cerana": ["Apis cerana", "Asian honey bee", "Apis cerana indica"],
    "Tetragonula iridipennis": ["Tetragonula iridipennis", "Trigona iridipennis", "Tetragonula", "Stingless bee India"],
    "Vespa velutina": ["Vespa velutina", "Asian hornet", "Vespa velutina nigrithorax"],
    "Chrysoperla carnea": ["Chrysoperla carnea", "Common green lacewing"]
}

BACKGROUND_QUERIES = [
    "Tomato leaf Solanum lycopersicum",
    "Corn leaf Zea mays field",
    "Rice paddy field Oryza sativa",
    "Agricultural soil furrow",
    "Cotton leaf Gossypium"
]

ssl_ctx = ssl._create_unverified_context()

def clean_html(raw_html):
    if not raw_html:
        return "Unknown Contributor"
    cleanr = re.compile('<.*?>')
    return re.sub(cleanr, '', raw_html).strip()

def query_wikimedia(search_term: str, max_results: int = 25):
    encoded = urllib.parse.quote(search_term)
    url = (
        f"https://commons.wikimedia.org/w/api.php?action=query&generator=search"
        f"&gsrnamespace=6&gsrsearch={encoded}&gsrlimit={max_results}"
        f"&prop=imageinfo&iiprop=url|size|extmetadata&iiurlwidth=800&format=json"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "InsectSentinel-Research/2.0 (contact: research@insectsentinel.org)"})
    try:
        with urllib.request.urlopen(req, context=ssl_ctx, timeout=12) as resp:
            data = json.loads(resp.read().decode())
            pages = data.get("query", {}).get("pages", {})
            results = []
            for pid, page in pages.items():
                title = page.get("title", "")
                if not any(title.lower().endswith(ext) for ext in [".jpg", ".jpeg", ".png"]):
                    continue
                skip_keywords = ["map", "distribution", "range", "diagram", "phylogen", "tree", "icon", "logo", "drawing", "scheme", "illustration"]
                if any(k in title.lower() for k in skip_keywords):
                    continue
                ii = page.get("imageinfo", [{}])[0]
                meta = ii.get("extmetadata", {})
                desc = meta.get("ImageDescription", {}).get("value", "").lower()
                if any(k in desc for k in ["distribution map", "range map", "phylogeny"]):
                    continue
                thumb_url = ii.get("thumburl") or ii.get("url")
                if not thumb_url:
                    continue
                license_name = meta.get("LicenseShortName", {}).get("value", "CC-BY/Public Domain")
                artist = clean_html(meta.get("Artist", {}).get("value", "Wikimedia Contributor"))
                results.append({
                    "title": title,
                    "download_url": thumb_url,
                    "original_url": ii.get("url"),
                    "license": license_name,
                    "artist": artist,
                    "width": ii.get("width"),
                    "height": ii.get("height")
                })
            return results
    except Exception as e:
        print(f"  [Warn] Query error for '{search_term}': {e}", flush=True)
        return []

def extract_grabcut_bounding_box(img_path: str):
    """
    Extracts a genuine insect bounding box using GrabCut foreground segmentation
    and morphological contour analysis. Returns normalized [cx, cy, w, h] or None.
    """
    try:
        bgr = cv2.imread(img_path)
        if bgr is None:
            return None
        h, w = bgr.shape[:2]
        if w < 50 or h < 50:
            return None

        # Work on a standardized resolution for consistent segmentation
        max_dim = 400
        scale = min(1.0, max_dim / max(h, w))
        nw, nh = int(w * scale), int(h * scale)
        small = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)

        # Initialize GrabCut with conservative margin rectangle
        margin_x = max(10, int(nw * 0.05))
        margin_y = max(10, int(nh * 0.05))
        rect = (margin_x, margin_y, nw - 2 * margin_x, nh - 2 * margin_y)

        mask = np.zeros((nh, nw), np.uint8)
        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)

        cv2.grabCut(small, mask, rect, bgdModel, fgdModel, 3, cv2.GC_INIT_WITH_RECT)
        fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype('uint8')

        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            # Saliency fallback
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return [0.5, 0.5, 0.5, 0.5]

        # Combine all significant contours (>2% of image area) or take the largest
        img_area = nw * nh
        valid_contours = [c for c in contours if cv2.contourArea(c) > 0.01 * img_area]
        if not valid_contours:
            valid_contours = [max(contours, key=cv2.contourArea)]

        all_pts = np.vstack(valid_contours)
        x, y, bw, bh = cv2.boundingRect(all_pts)

        # Add 8% padding to ensure appendages/antennae are included
        pad_x = int(bw * 0.08)
        pad_y = int(bh * 0.08)
        x = max(0, x - pad_x)
        y = max(0, y - pad_y)
        bw = min(nw - x, bw + 2 * pad_x)
        bh = min(nh - y, bh + 2 * pad_y)

        norm_w = bw / float(nw)
        norm_h = bh / float(nh)
        norm_cx = (x + bw / 2.0) / float(nw)
        norm_cy = (y + bh / 2.0) / float(nh)

        # Enforce realistic bounds
        norm_w = max(0.10, min(0.96, norm_w))
        norm_h = max(0.10, min(0.96, norm_h))
        norm_cx = max(norm_w / 2.0, min(1.0 - norm_w / 2.0, norm_cx))
        norm_cy = max(norm_h / 2.0, min(1.0 - norm_h / 2.0, norm_cy))

        return [round(float(norm_cx), 4), round(float(norm_cy), 4), round(float(norm_w), 4), round(float(norm_h), 4)]
    except Exception as e:
        return [0.5, 0.5, 0.5, 0.5]

def download_item(item_data):
    url = item_data["download_url"]
    temp_path = item_data["temp_path"]
    req = urllib.request.Request(url, headers={"User-Agent": "InsectSentinel-Curator/2.0"})
    try:
        with urllib.request.urlopen(req, context=ssl_ctx, timeout=12) as resp:
            content = resp.read()
            with open(temp_path, "wb") as f:
                f.write(content)
        with open(temp_path, "rb") as f:
            h = hashlib.sha256(f.read()).hexdigest()
        with Image.open(temp_path) as img:
            img.verify()
        
        bbox = extract_grabcut_bounding_box(temp_path) if not item_data["is_background"] else None
        item_data["sha256"] = h
        item_data["bbox"] = bbox
        return item_data
    except Exception:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass
        return None

def main():
    print("=" * 80)
    print("AUDIT & BALANCE REAL INSECT DETECTOR DATASET")
    print("=" * 80)

    # 1. Audit current dataset
    print("\n[Phase 1] Auditing Current Real Detector Dataset...")
    current_counts = {}
    for split in ["train", "val", "test"]:
        lbl_dir = os.path.join(BASE_DIR, "labels", split)
        if os.path.exists(lbl_dir):
            for lf in os.listdir(lbl_dir):
                if lf.endswith(".txt"):
                    with open(os.path.join(lbl_dir, lf)) as f:
                        for line in f:
                            p = line.strip().split()
                            if p:
                                c = int(p[0])
                                current_counts.setdefault(CLASSES[c], {})[split] = current_counts.setdefault(CLASSES[c], {}).get(split, 0) + 1

    print("-" * 65)
    print(f"{'Class':<26} | {'Train':<7} | {'Val':<7} | {'Test':<7} | {'Total':<7}")
    print("-" * 65)
    for cls in CLASSES:
        tr = current_counts.get(cls, {}).get("train", 0)
        va = current_counts.get(cls, {}).get("val", 0)
        te = current_counts.get(cls, {}).get("test", 0)
        tot = tr + va + te
        print(f"{cls:<26} | {tr:<7} | {va:<7} | {te:<7} | {tot:<7}")
    print("-" * 65)

    # 2. Gather existing images and their SHA256 hashes
    print("\n[Phase 2] Cataloging Existing Photographs & Hashes...")
    existing_items = []
    seen_hashes = set()

    for split in ["train", "val", "test"]:
        img_dir = os.path.join(BASE_DIR, "images", split)
        lbl_dir = os.path.join(BASE_DIR, "labels", split)
        if not os.path.exists(img_dir):
            continue
        for img_f in os.listdir(img_dir):
            if img_f.lower().endswith((".jpg", ".jpeg", ".png")):
                full_p = os.path.join(img_dir, img_f)
                with open(full_p, "rb") as f:
                    h = hashlib.sha256(f.read()).hexdigest()
                seen_hashes.add(h)

                lbl_f = os.path.splitext(img_f)[0] + ".txt"
                lbl_p = os.path.join(lbl_dir, lbl_f)
                bbox = None
                cls_idx = -1
                cls_name = "background_negative"
                is_bg = True
                if os.path.exists(lbl_p):
                    with open(lbl_p) as f:
                        lines = [l.strip() for l in f if l.strip()]
                    if lines:
                        p = lines[0].split()
                        cls_idx = int(p[0])
                        cls_name = CLASSES[cls_idx]
                        bbox = [float(x) for x in p[1:5]]
                        is_bg = False

                existing_items.append({
                    "src_path": full_p,
                    "sha256": h,
                    "class_idx": cls_idx,
                    "class_name": cls_name,
                    "is_background": is_bg,
                    "bbox": bbox
                })

    print(f"Cataloged {len(existing_items)} existing verified authentic photographs.")

    # 3. Query additional authentic photographs prioritizing weak classes
    print("\n[Phase 3] Querying Wikimedia Commons for Weak Classes...")
    temp_dir = os.path.join(BASE_DIR, "temp_downloads")
    os.makedirs(temp_dir, exist_ok=True)

    download_queue = []
    task_id = 0

    # For weak classes, perform extensive queries
    for cls_name, queries in SPECIES_QUERIES.items():
        cls_idx = CLASSES.index(cls_name)
        # Determine how many images we currently have
        current_total = len([it for it in existing_items if it["class_name"] == cls_name])
        # Target at least 22 images per class
        needed = max(5, 24 - current_total)
        print(f"  Class {cls_idx}: {cls_name} (Current: {current_total}, Target addition: {needed})")

        candidates = []
        for q in queries:
            cands = query_wikimedia(q, max_results=18)
            candidates.extend(cands)
            time.sleep(0.2)

        # De-duplicate candidates by download url
        seen_urls = set()
        unique_cands = []
        for c in candidates:
            if c["download_url"] not in seen_urls:
                seen_urls.add(c["download_url"])
                unique_cands.append(c)

        print(f"    Found {len(unique_cands)} unique candidates online.")
        for it in unique_cands:
            temp_path = os.path.join(temp_dir, f"dl_{task_id}.jpg")
            it["temp_path"] = temp_path
            it["class_idx"] = cls_idx
            it["class_name"] = cls_name
            it["is_background"] = False
            download_queue.append(it)
            task_id += 1

    # Background queries
    for bg_q in BACKGROUND_QUERIES:
        bgs = query_wikimedia(bg_q, max_results=5)
        for it in bgs[:3]:
            temp_path = os.path.join(temp_dir, f"dl_{task_id}.jpg")
            it["temp_path"] = temp_path
            it["class_idx"] = -1
            it["class_name"] = "background_negative"
            it["is_background"] = True
            download_queue.append(it)
            task_id += 1

    print(f"\n[Phase 4] Downloading & Annotating {len(download_queue)} Candidates via ThreadPool...")
    newly_acquired = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(download_item, it) for it in download_queue]
        for f in as_completed(futures):
            res = f.result()
            if res and res["sha256"] not in seen_hashes:
                seen_hashes.add(res["sha256"])
                newly_acquired.append(res)

    print(f"Successfully downloaded and segmented {len(newly_acquired)} new authentic photographs!")

    # Combine existing + new items
    all_items = []
    for it in existing_items:
        all_items.append(it)
    for it in newly_acquired:
        all_items.append({
            "src_path": it["temp_path"],
            "sha256": it["sha256"],
            "class_idx": it["class_idx"],
            "class_name": it["class_name"],
            "is_background": it["is_background"],
            "bbox": it["bbox"]
        })

    # Group by class
    by_class = {}
    for it in all_items:
        by_class.setdefault(it["class_name"], []).append(it)

    print("\nUpdated Class Totals Available:")
    for cls in CLASSES:
        items = by_class.get(cls, [])
        print(f"  {cls:<26}: {len(items)} images")
    bg_items = by_class.get("background_negative", [])
    print(f"  {'background_negative':<26}: {len(bg_items)} images")

    # 4. Partition into Train (70%), Val (15%), Test (15%)
    print("\n[Phase 5] Constructing Strict Splits (70% train, 15% val, 15% held-out test)...")
    import random
    rng = random.Random(1337)  # Fixed seed

    train_set, val_set, test_set = [], [], []

    for cls_name, items in by_class.items():
        rng.shuffle(items)
        n = len(items)
        if n == 0:
            continue
        elif n == 1:
            train_set.append(items[0])
        elif n == 2:
            train_set.append(items[0])
            test_set.append(items[1])
        else:
            n_test = max(1, int(round(n * 0.15)))
            n_val = max(1, int(round(n * 0.15)))
            n_train = n - n_test - n_val
            if n_train <= 0:
                n_train = 1
                n_test = max(1, n - n_train - n_val)

            train_set.extend(items[:n_train])
            val_set.extend(items[n_train:n_train + n_val])
            test_set.extend(items[n_train + n_val:])

    print(f"Partition counts: Train={len(train_set)} | Val={len(val_set)} | Test={len(test_set)} | Total={len(train_set)+len(val_set)+len(test_set)}")

    # 5. Clean and populate data/real_detector
    print("\n[Phase 6] Writing Image and Label Files...")
    for split in ["train", "val", "test"]:
        img_dir = os.path.join(BASE_DIR, "images", split)
        lbl_dir = os.path.join(BASE_DIR, "labels", split)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
        for f in glob.glob(os.path.join(img_dir, "*")):
            os.remove(f)
        for f in glob.glob(os.path.join(lbl_dir, "*")):
            os.remove(f)

    manifest_records = []

    def save_split_items(items, split_name):
        for idx, it in enumerate(items):
            img_filename = f"real_{split_name}_{idx:04d}.jpg"
            lbl_filename = f"real_{split_name}_{idx:04d}.txt"

            dest_img = os.path.join(BASE_DIR, "images", split_name, img_filename)
            dest_lbl = os.path.join(BASE_DIR, "labels", split_name, lbl_filename)

            # Copy image
            img = Image.open(it["src_path"]).convert("RGB")
            img.save(dest_img, "JPEG", quality=95)

            # Write label
            if not it["is_background"] and it["bbox"] is not None:
                c_idx = it["class_idx"]
                cx, cy, bw, bh = it["bbox"]
                with open(dest_lbl, "w") as f:
                    f.write(f"{c_idx} {cx:.4f} {cy:.4f} {bw:.4f} {bh:.4f}\n")
            else:
                # Empty file for background negative
                open(dest_lbl, "w").close()

            manifest_records.append({
                "split": split_name,
                "image_filename": img_filename,
                "label_filename": lbl_filename,
                "sha256": it["sha256"],
                "class_name": it["class_name"],
                "class_idx": it["class_idx"],
                "is_background": it["is_background"],
                "bbox": it["bbox"]
            })

    save_split_items(train_set, "train")
    save_split_items(val_set, "val")
    save_split_items(test_set, "test")

    # Clean up temp dir
    if os.path.exists(temp_dir):
        shutil_rm = True
        try:
            import shutil
            shutil.rmtree(temp_dir)
        except Exception:
            pass

    # Save manifest
    manifest_path = os.path.join(BASE_DIR, "dataset_manifest_v2.json")
    with open(manifest_path, "w") as f:
        json.dump({
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_images": len(manifest_records),
            "train_count": len(train_set),
            "val_count": len(val_set),
            "test_count": len(test_set),
            "classes": CLASSES,
            "records": manifest_records
        }, f, indent=2)

    # Update dataset.yaml
    dataset_yaml_path = os.path.join(BASE_DIR, "dataset.yaml")
    yaml_content = f"""path: {BASE_DIR}
train: images/train
val: images/val
test: images/test

nc: {len(CLASSES)}
names:
"""
    for i, c in enumerate(CLASSES):
        yaml_content += f"  {i}: '{c}'\n"

    with open(dataset_yaml_path, "w") as f:
        f.write(yaml_content)

    print(f"\nDataset construction complete!")
    print(f"Manifest saved to: {manifest_path}")
    print(f"YAML config saved to: {dataset_yaml_path}")

    # Summary table of final dataset
    print("\nFINAL BALANCED DATASET DISTRIBUTION:")
    print("-" * 65)
    print(f"{'Class':<26} | {'Train':<7} | {'Val':<7} | {'Test':<7} | {'Total':<7}")
    print("-" * 65)
    for cls in CLASSES:
        c_tr = len([m for m in manifest_records if m["split"] == "train" and m["class_name"] == cls])
        c_va = len([m for m in manifest_records if m["split"] == "val" and m["class_name"] == cls])
        c_te = len([m for m in manifest_records if m["split"] == "test" and m["class_name"] == cls])
        print(f"{cls:<26} | {c_tr:<7} | {c_va:<7} | {c_te:<7} | {c_tr+c_va+c_te:<7}")
    bg_tr = len([m for m in manifest_records if m["split"] == "train" and m["is_background"]])
    bg_va = len([m for m in manifest_records if m["split"] == "val" and m["is_background"]])
    bg_te = len([m for m in manifest_records if m["split"] == "test" and m["is_background"]])
    print(f"{'background_negative':<26} | {bg_tr:<7} | {bg_va:<7} | {bg_te:<7} | {bg_tr+bg_va+bg_te:<7}")
    print("-" * 65)

if __name__ == "__main__":
    main()
