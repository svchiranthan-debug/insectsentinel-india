#!/usr/bin/env python3
"""
Leakage-Free Train/Val/Test Splitting Utility for InsectSentinel India
Groups records by field observation session (session_id or station+date)
to guarantee that frames from the exact same camera deployment session
never leak across training and evaluation splits.
"""

import json
import os
import random
import sys
from collections import defaultdict

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST_PATH = os.path.join(PROJECT_ROOT, "data", "sample_dataset_manifest.json")
SPLITS_DIR = os.path.join(PROJECT_ROOT, "data", "splits")

def split_dataset(
    manifest_file: str = MANIFEST_PATH,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
):
    print(f"[*] Loading manifest from: {manifest_file}")
    with open(manifest_file, "r") as f:
        records = json.load(f)

    print(f"[*] Total records: {len(records)}")
    random.seed(seed)

    # Group by session_id to prevent data leakage
    sessions = defaultdict(list)
    for rec in records:
        sess_id = rec.get("session_id") or f"{rec.get('station_id')}_{rec.get('date', '')[:10]}"
        sessions[sess_id].append(rec)

    session_keys = list(sessions.keys())
    random.shuffle(session_keys)
    print(f"[*] Total independent observation sessions: {len(session_keys)}")

    n_sessions = len(session_keys)
    n_train = max(1, int(n_sessions * train_ratio))
    n_val = max(1, int(n_sessions * val_ratio))

    train_sessions = set(session_keys[:n_train])
    val_sessions = set(session_keys[n_train:n_train + n_val])
    test_sessions = set(session_keys[n_train + n_val:])
    if not test_sessions and len(session_keys) >= 3:
        test_sessions = {session_keys[-1]}
        val_sessions.discard(session_keys[-1])

    train_records = []
    val_records = []
    test_records = []

    for s_id, s_records in sessions.items():
        if s_id in train_sessions:
            train_records.extend(s_records)
        elif s_id in val_sessions:
            val_records.extend(s_records)
        else:
            test_records.extend(s_records)

    # Save to data/splits
    os.makedirs(SPLITS_DIR, exist_ok=True)
    with open(os.path.join(SPLITS_DIR, "train.json"), "w") as f:
        json.dump(train_records, f, indent=2)
    with open(os.path.join(SPLITS_DIR, "val.json"), "w") as f:
        json.dump(val_records, f, indent=2)
    with open(os.path.join(SPLITS_DIR, "test.json"), "w") as f:
        json.dump(test_records, f, indent=2)

    print("[✓] Split generation complete with ZERO session data leakage:")
    print(f"    - Train split: {len(train_records)} records ({len(train_sessions)} sessions) -> data/splits/train.json")
    print(f"    - Val split:   {len(val_records)} records ({len(val_sessions)} sessions) -> data/splits/val.json")
    print(f"    - Test split:  {len(test_records)} records ({len(test_sessions)} sessions) -> data/splits/test.json")

    # Double check no image_id appears in multiple splits
    train_ids = {r["image_id"] for r in train_records}
    val_ids = {r["image_id"] for r in val_records}
    test_ids = {r["image_id"] for r in test_records}

    assert len(train_ids.intersection(val_ids)) == 0, "Leakage detected between train and val!"
    assert len(train_ids.intersection(test_ids)) == 0, "Leakage detected between train and test!"
    assert len(val_ids.intersection(test_ids)) == 0, "Leakage detected between val and test!"
    print("[✓] Verification passed: Zero duplicate image IDs across splits!")
    return True

if __name__ == "__main__":
    split_dataset()
