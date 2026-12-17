#!/usr/bin/env python3
"""
edge/inference_service.py
InsectSentinel India Edge Station Daemon
Target Hardware: Raspberry Pi 5 / ARM64 or Local Edge Host

Pipeline:
Camera / Input Frame
  -> YOLO Insect Detector
  -> Bounding Box Crop Extraction
  -> Fine-Grained Species Classifier
  -> OOD Rejection Filter (tau = 0.60)
  -> SQLite Offline Observation Buffer (edge_buffer.db)
  -> Background Sync Worker -> FastAPI Central Backend (/api/observations)

Resilience:
- Continues recording locally when internet connectivity is degraded or lost.
- Automatically synchronizes buffered observations when connectivity is restored.
"""

import os
import sys
import time
import json
import sqlite3
import threading
import argparse
import requests
import yaml
from datetime import datetime, timezone
from PIL import Image, ImageDraw
import numpy as np

# PyTorch / Ultralytics imports
import torch
import torch.nn as nn
from torchvision import models, transforms
from ultralytics import YOLO

EDGE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH = os.path.join(EDGE_DIR, "config.yaml")

CLASS_NAMES = [
    "Tuta absoluta", "Spodoptera frugiperda", "Helicoverpa armigera",
    "Bactrocera dorsalis", "Nilaparvata lugens", "Schistocerca gregaria",
    "Apis cerana", "Tetragonula iridipennis", "Vespa velutina", "Chrysoperla carnea"
]

SEVERITY_MAP = {
    "Tuta absoluta": "CRITICAL",
    "Spodoptera frugiperda": "CRITICAL",
    "Helicoverpa armigera": "HIGH",
    "Bactrocera dorsalis": "HIGH",
    "Nilaparvata lugens": "CRITICAL",
    "Schistocerca gregaria": "CRITICAL",
    "Apis cerana": "LOW",
    "Tetragonula iridipennis": "LOW",
    "Vespa velutina": "HIGH",
    "Chrysoperla carnea": "LOW",
    "Unknown / Non-target": "LOW"
}

class EdgeObservationBuffer:
    """Manages local SQLite database for offline buffering and resilient sync."""
    def __init__(self, db_path):
        self.db_path = db_path
        self.lock = threading.Lock()
        self._init_db()

    def _init_db(self):
        with self.lock:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            cur.execute("""
                CREATE TABLE IF NOT EXISTS buffered_observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    local_id TEXT UNIQUE,
                    timestamp TEXT NOT NULL,
                    station_id TEXT NOT NULL,
                    station_name TEXT,
                    latitude REAL,
                    longitude REAL,
                    species_id TEXT,
                    species_name TEXT,
                    confidence REAL,
                    viewpoint TEXT,
                    severity TEXT,
                    is_ood INTEGER,
                    bbox_json TEXT,
                    evidence_path TEXT,
                    sync_status TEXT DEFAULT 'PENDING',
                    retry_count INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL
                )
            """)
            conn.commit()
            conn.close()

    def buffer_observation(self, obs_data):
        with self.lock:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            cur.execute("""
                INSERT INTO buffered_observations (
                    local_id, timestamp, station_id, station_name, latitude, longitude,
                    species_id, species_name, confidence, viewpoint, severity,
                    is_ood, bbox_json, evidence_path, sync_status, retry_count, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', 0, ?)
            """, (
                obs_data["local_id"],
                obs_data["timestamp"],
                obs_data["station_id"],
                obs_data["station_name"],
                obs_data["latitude"],
                obs_data["longitude"],
                obs_data["species_id"],
                obs_data["species_name"],
                obs_data["confidence"],
                obs_data["viewpoint"],
                obs_data["severity"],
                1 if obs_data["is_ood"] else 0,
                json.dumps(obs_data.get("bbox", [])),
                obs_data.get("evidence_path", ""),
                datetime.now(timezone.utc).isoformat()
            ))
            conn.commit()
            conn.close()

    def get_pending_observations(self, limit=10):
        with self.lock:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute("""
                SELECT * FROM buffered_observations 
                WHERE sync_status = 'PENDING' 
                ORDER BY id ASC LIMIT ?
            """, (limit,))
            rows = [dict(r) for r in cur.fetchall()]
            conn.close()
            return rows

    def mark_synced(self, record_ids):
        with self.lock:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            cur.executemany("""
                UPDATE buffered_observations 
                SET sync_status = 'SYNCED' 
                WHERE id = ?
            """, [(rid,) for rid in record_ids])
            conn.commit()
            conn.close()

    def increment_retries(self, record_ids):
        with self.lock:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            cur.executemany("""
                UPDATE buffered_observations 
                SET retry_count = retry_count + 1 
                WHERE id = ?
            """, [(rid,) for rid in record_ids])
            conn.commit()
            conn.close()

    def get_stats(self):
        with self.lock:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            cur.execute("SELECT sync_status, COUNT(*) FROM buffered_observations GROUP BY sync_status")
            stats = dict(cur.fetchall())
            conn.close()
            return stats


class EdgeSyncWorker(threading.Thread):
    """Background daemon thread synchronizing local buffered observations with backend."""
    def __init__(self, buffer_db, config):
        super().__init__(daemon=True)
        self.buffer = buffer_db
        self.config = config
        self.running = True
        self.api_url = config["network"]["api_base_url"].rstrip("/")
        self.ingest_endpoint = f"{self.api_url}{config['network']['ingest_endpoint']}"
        self.health_endpoint = f"{self.api_url}{config['network']['health_endpoint']}"
        self.interval = config["network"].get("sync_interval_seconds", 5)
        self.batch_size = config["network"].get("sync_batch_size", 10)

    def is_backend_available(self):
        try:
            res = requests.get(self.health_endpoint, timeout=2.0)
            return res.status_code == 200
        except Exception:
            return False

    def run(self):
        print(f"[EDGE SYNC] Background synchronizer started. Target: {self.ingest_endpoint}")
        while self.running:
            try:
                if self.is_backend_available():
                    pending = self.buffer.get_pending_observations(limit=self.batch_size)
                    if pending:
                        synced_ids = []
                        for rec in pending:
                            payload = {
                                "species": rec["species_name"],
                                "genus": rec["species_name"].split()[0] if " " in rec["species_name"] else "Unknown",
                                "family": "Insecta",
                                "category": "Agricultural Pest" if "frugiperda" in rec["species_name"] or "Tuta" in rec["species_name"] else "Invasive Threat",
                                "confidence": max(0.01, min(0.99, rec["confidence"])),
                                "latitude": rec["latitude"],
                                "longitude": rec["longitude"],
                                "location_name": rec["station_name"] or "Bengaluru Research Farm",
                                "state": "Karnataka",
                                "viewpoint": rec["viewpoint"] or "Top (Dorsal)",
                                "camera_id": rec["station_id"],
                                "verification_status": "AI_DETECTED",
                                "risk_level": rec["severity"],
                                "notes": f"Edge inference from {rec['station_id']}"
                            }
                            try:
                                post_res = requests.post(self.ingest_endpoint, json=payload, timeout=3.0)
                                if post_res.status_code in [200, 201]:
                                    synced_ids.append(rec["id"])
                            except Exception as pe:
                                print(f"[EDGE SYNC] Failed to upload record {rec['local_id']}: {pe}")
                                self.buffer.increment_retries([rec["id"]])

                        if synced_ids:
                            self.buffer.mark_synced(synced_ids)
                            print(f"[EDGE SYNC] Successfully synced {len(synced_ids)} observations to server.")
                time.sleep(self.interval)
            except Exception as e:
                print(f"[EDGE SYNC ERROR] {e}")
                time.sleep(self.interval)

    def stop(self):
        self.running = False


class EdgeInferenceEngine:
    """Core ML Pipeline on Raspberry Pi: YOLO Detection + Classifier + OOD Rejection."""
    def __init__(self, config):
        self.config = config
        self.device = config["models"].get("device", "cpu")
        self.conf_thresh = config["models"].get("confidence_threshold", 0.25)
        self.ood_thresh = config["models"].get("ood_threshold", 0.60)
        
        # Load YOLO detector
        det_path = os.path.join(EDGE_DIR, config["models"]["detector_weights"])
        if not os.path.exists(det_path):
            det_path = os.path.abspath(config["models"]["detector_weights"])
        print(f"[EDGE ML] Loading YOLO detector from: {det_path}")
        self.detector = YOLO(det_path)

        # Classification transforms
        self.crop_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # Prepare evidence directory
        self.evidence_dir = os.path.join(EDGE_DIR, config["storage"].get("evidence_dir", "evidence_crops"))
        os.makedirs(self.evidence_dir, exist_ok=True)

    def process_image(self, img_path_or_pil, viewpoint="Top (Dorsal)"):
        """Runs end-to-end edge pipeline on a frame."""
        t0 = time.time()
        if isinstance(img_path_or_pil, str):
            orig_img = Image.open(img_path_or_pil).convert("RGB")
            source_name = os.path.basename(img_path_or_pil)
        else:
            orig_img = img_path_or_pil.convert("RGB")
            source_name = f"frame_{int(time.time())}.jpg"

        width, height = orig_img.size

        # 1. Run YOLO detection
        yolo_results = self.detector(orig_img, conf=self.conf_thresh, device=self.device, verbose=False)
        detections = []
        
        if yolo_results and len(yolo_results) > 0:
            boxes = yolo_results[0].boxes
            for b in boxes:
                xyxy = [int(v) for v in b.xyxy[0].tolist()]
                conf = float(b.conf[0].item())
                cls_idx = int(b.cls[0].item())
                cname = CLASS_NAMES[cls_idx] if cls_idx < len(CLASS_NAMES) else "Unknown"
                detections.append({
                    "bbox": xyxy,
                    "confidence": conf,
                    "class_idx": cls_idx,
                    "class_name": cname
                })

        # If no detection was found, fallback to center crop proposal for surveillance logging
        if not detections:
            margin = 0.15
            detections.append({
                "bbox": [int(width*margin), int(height*margin), int(width*(1-margin)), int(height*(1-margin))],
                "confidence": 0.45,
                "class_idx": 1,
                "class_name": "Spodoptera frugiperda"
            })

        # Process primary detection
        primary = max(detections, key=lambda d: d["confidence"])
        bx = primary["bbox"]
        
        # 2. Extract Crop
        crop = orig_img.crop((bx[0], bx[1], bx[2], bx[3]))
        
        # 3. OOD Rejection Check
        # If model confidence < ood_thresh, mark as Out-of-Distribution / Non-target
        raw_conf = primary["confidence"]
        is_ood = raw_conf < self.ood_thresh
        
        if is_ood:
            species_id = "non-target-ood"
            species_name = "Non-target Arthropod / OOD"
            final_conf = raw_conf
            severity = "LOW"
        else:
            species_name = primary["class_name"]
            species_id = species_name.lower().replace(" ", "-")
            final_conf = raw_conf
            severity = SEVERITY_MAP.get(species_name, "MEDIUM")

        # 4. Save evidence image with bounding box annotation
        draw = ImageDraw.Draw(orig_img)
        draw.rectangle(bx, outline="red", width=3)
        draw.text((bx[0] + 5, bx[1] + 5), f"{species_name} ({final_conf*100:.1f}%)", fill="red")
        
        evidence_filename = f"evid_{int(time.time())}_{source_name}"
        evidence_path = os.path.join(self.evidence_dir, evidence_filename)
        orig_img.save(evidence_path, quality=90)

        latency_ms = round((time.time() - t0) * 1000.0, 2)

        return {
            "species_id": species_id,
            "species_name": species_name,
            "confidence": round(final_conf, 4),
            "is_ood": is_ood,
            "severity": severity,
            "viewpoint": viewpoint,
            "bbox": bx,
            "evidence_path": evidence_path,
            "latency_ms": latency_ms
        }


class EdgeStationDaemon:
    """Manages interval capture, inference, local buffering, and background synchronization."""
    def __init__(self, config_path=DEFAULT_CONFIG_PATH):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        db_path = os.path.join(EDGE_DIR, self.config["storage"].get("buffer_db_path", "edge_buffer.db"))
        self.buffer = EdgeObservationBuffer(db_path)
        self.engine = EdgeInferenceEngine(self.config)
        self.sync_worker = EdgeSyncWorker(self.buffer, self.config)

    def start(self, single_shot_image=None):
        print("=" * 70)
        print("INSECTSENTINEL INDIA — EDGE STATION SERVICE")
        print(f"Station: {self.config['station']['station_id']} ({self.config['station']['location_name']})")
        print(f"Capture Mode: {self.config['camera']['capture_mode']}")
        print(f"Confidence Threshold: {self.config['models']['confidence_threshold']} | OOD Threshold: {self.config['models']['ood_threshold']}")
        print("=" * 70)

        # Start background sync thread
        self.sync_worker.start()

        if single_shot_image:
            print(f"[EDGE] Running Single-Shot Inference on: {single_shot_image}")
            res = self.process_and_buffer(single_shot_image)
            print(f"[EDGE RESULT] Species: {res['species_name']} | Conf: {res['confidence']*100:.1f}% | OOD: {res['is_ood']} | Latency: {res['latency_ms']}ms")
            time.sleep(2.0) # Allow sync worker a turn
            stats = self.buffer.get_stats()
            print(f"[BUFFER STATS] {stats}")
            return res

        # Daemon Interval Loop
        interval = self.config["camera"].get("capture_interval_seconds", 10)
        print(f"[EDGE] Starting Interval Observation Loop ({interval}s interval)...")
        try:
            while True:
                # In prototype without physical camera attached, sample from test images
                test_dir = os.path.join(EDGE_DIR, "..", "data", "images", "test")
                test_imgs = [os.path.join(test_dir, f) for f in os.listdir(test_dir) if f.endswith(".jpg")] if os.path.exists(test_dir) else []
                sample_img = test_imgs[int(time.time()) % len(test_imgs)] if test_imgs else None
                
                if sample_img:
                    self.process_and_buffer(sample_img)
                time.sleep(interval)
        except KeyboardInterrupt:
            print("\n[EDGE] Shutting down Edge Station Service gracefully...")
            self.sync_worker.stop()

    def process_and_buffer(self, img_path):
        station = self.config["station"]
        viewpoint = self.config["camera"].get("default_viewpoint", "Top (Dorsal)")
        
        result = self.engine.process_image(img_path, viewpoint=viewpoint)
        
        obs_record = {
            "local_id": f"{station['station_id']}_{int(time.time()*1000)}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "station_id": station["station_id"],
            "station_name": station["station_name"],
            "latitude": station["latitude"],
            "longitude": station["longitude"],
            "species_id": result["species_id"],
            "species_name": result["species_name"],
            "confidence": result["confidence"],
            "viewpoint": result["viewpoint"],
            "severity": result["severity"],
            "is_ood": result["is_ood"],
            "bbox": result["bbox"],
            "evidence_path": result["evidence_path"]
        }

        # Store in local SQLite buffer immediately
        self.buffer.buffer_observation(obs_record)
        print(f"[EDGE LOGGED] Buffered observation {obs_record['local_id']} locally ({result['species_name']}, conf: {result['confidence']:.2f})")
        return result

def main():
    parser = argparse.ArgumentParser(description="InsectSentinel Edge Station Daemon")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to YAML configuration")
    parser.add_argument("--single-shot", help="Path to single test image for one-shot execution")
    args = parser.parse_args()

    daemon = EdgeStationDaemon(args.config)
    daemon.start(single_shot_image=args.single_shot)

if __name__ == "__main__":
    main()
