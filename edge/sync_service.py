#!/usr/bin/env python3
"""
edge/sync_service.py
Resilient Offline-First Synchronization Service for InsectSentinel Edge Stations (Phase 5D)
- Manages local SQLite buffer database (edge_buffer.db)
- Implements exponential backoff on network/backend failure
- Prevents duplicate uploads via unique local transaction IDs
- Tracks detailed audit fields: sync_status, created_at, synced_at, retry_count, last_error
- Supports graceful failure recovery when network/backend drops and restores
"""

import os
import time
import json
import sqlite3
import threading
import logging
import requests
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional

EDGE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(EDGE_DIR, "edge_buffer.db")
LOGS_DIR = os.path.join(EDGE_DIR, "logs")
os.makedirs(LOGS_DIR, exist_ok=True)

logger = logging.getLogger("EdgeSyncService")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(os.path.join(LOGS_DIR, "sync_service.log"))
    fh.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s"))
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s"))
    logger.addHandler(fh)
    logger.addHandler(ch)

class OfflineBufferDatabase:
    """Thread-safe SQLite database manager for edge observation buffering."""
    def __init__(self, db_path: str = DEFAULT_DB_PATH):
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
                    local_id TEXT UNIQUE NOT NULL,
                    timestamp TEXT NOT NULL,
                    station_id TEXT NOT NULL,
                    station_name TEXT,
                    latitude REAL,
                    longitude REAL,
                    species_id TEXT,
                    species_name TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    viewpoint TEXT DEFAULT 'Top (Dorsal)',
                    severity TEXT DEFAULT 'LOW',
                    is_ood INTEGER DEFAULT 0,
                    bbox_json TEXT,
                    raw_image_path TEXT,
                    evidence_path TEXT,
                    sync_status TEXT DEFAULT 'PENDING',
                    created_at TEXT NOT NULL,
                    synced_at TEXT,
                    retry_count INTEGER DEFAULT 0,
                    last_error TEXT
                )
            """)
            conn.commit()
            conn.close()

    def insert_observation(self, obs: Dict[str, Any]) -> str:
        """Buffers an observation locally, returns the local_id."""
        with self.lock:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            now_iso = datetime.now(timezone.utc).isoformat()
            local_id = obs.get("local_id") or f"{obs.get('station_id', 'STN')}_{int(time.time()*1000)}"

            cur.execute("""
                INSERT OR IGNORE INTO buffered_observations (
                    local_id, timestamp, station_id, station_name, latitude, longitude,
                    species_id, species_name, confidence, viewpoint, severity,
                    is_ood, bbox_json, raw_image_path, evidence_path, sync_status,
                    created_at, retry_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, 0)
            """, (
                local_id,
                obs.get("timestamp", now_iso),
                obs.get("station_id", "BLR-001"),
                obs.get("station_name", "GKVK Agricultural Research Farm"),
                obs.get("latitude", 13.0827),
                obs.get("longitude", 77.5877),
                obs.get("species_id", "unknown"),
                obs.get("species_name", "Unknown Species"),
                float(obs.get("confidence", 0.0)),
                obs.get("viewpoint", "Top (Dorsal)"),
                obs.get("severity", "LOW"),
                1 if obs.get("is_ood") else 0,
                json.dumps(obs.get("bbox", [])),
                obs.get("raw_image_path", ""),
                obs.get("evidence_path", ""),
                now_iso
            ))
            conn.commit()
            conn.close()
            logger.info(f"Observation buffered locally with local_id='{local_id}'")
            return local_id

    def get_pending(self, limit: int = 10) -> List[Dict[str, Any]]:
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

    def mark_synced(self, record_ids: List[int]):
        with self.lock:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            now_iso = datetime.now(timezone.utc).isoformat()
            cur.executemany("""
                UPDATE buffered_observations 
                SET sync_status = 'SYNCED', synced_at = ?, last_error = NULL 
                WHERE id = ?
            """, [(now_iso, rid) for rid in record_ids])
            conn.commit()
            conn.close()
            logger.info(f"Marked {len(record_ids)} observations as 'SYNCED'")

    def mark_failed(self, record_id: int, error_msg: str):
        with self.lock:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            cur.execute("""
                UPDATE buffered_observations 
                SET retry_count = retry_count + 1, last_error = ? 
                WHERE id = ?
            """, (error_msg[:255], record_id))
            conn.commit()
            conn.close()

    def get_stats(self) -> Dict[str, Any]:
        with self.lock:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            cur.execute("SELECT sync_status, COUNT(*) FROM buffered_observations GROUP BY sync_status")
            status_counts = dict(cur.fetchall())
            cur.execute("SELECT COUNT(*) FROM buffered_observations")
            total = cur.fetchone()[0]
            conn.close()
            return {
                "total_buffered": total,
                "pending": status_counts.get("PENDING", 0),
                "synced": status_counts.get("SYNCED", 0),
                "failed": status_counts.get("FAILED", 0)
            }


class ResilientSyncManager:
    """Manages background transmission, exponential backoff, and heartbeat health checking."""
    def __init__(
        self,
        db: OfflineBufferDatabase,
        api_base_url: str = "http://127.0.0.1:8005/api",
        batch_size: int = 10,
        base_interval_sec: float = 5.0,
        max_interval_sec: float = 60.0
    ):
        self.db = db
        self.api_base_url = api_base_url.rstrip("/")
        self.ingest_url = f"{self.api_base_url}/observations"
        self.health_url = f"{self.api_base_url}/health"
        self.batch_size = batch_size
        self.base_interval_sec = base_interval_sec
        self.max_interval_sec = max_interval_sec
        self.current_interval_sec = base_interval_sec
        self.consecutive_failures = 0
        self.running = False
        self._thread: Optional[threading.Thread] = None

    def check_backend_health(self) -> bool:
        try:
            r = requests.get(self.health_url, timeout=2.0)
            return r.status_code == 200
        except Exception:
            return False

    def sync_once(self) -> int:
        """Executes a single synchronization sweep. Returns number of synced records."""
        if not self.check_backend_health():
            self.consecutive_failures += 1
            self.current_interval_sec = min(self.max_interval_sec, self.base_interval_sec * (2 ** min(self.consecutive_failures, 4)))
            logger.warning(f"Backend offline at {self.health_url}. Backoff interval: {self.current_interval_sec:.1f}s")
            return 0

        # Backend is reachable; reset backoff
        self.consecutive_failures = 0
        self.current_interval_sec = self.base_interval_sec

        pending = self.db.get_pending(limit=self.batch_size)
        if not pending:
            return 0

        synced_ids = []
        for rec in pending:
            payload = {
                "species": rec["species_name"],
                "genus": rec["species_name"].split()[0] if " " in rec["species_name"] else "Unknown",
                "family": "Insecta",
                "category": "Agricultural Pest" if any(p in rec["species_name"] for p in ["frugiperda", "Tuta", "armigera"]) else "Invasive Threat",
                "confidence": max(0.01, min(0.99, rec["confidence"])),
                "latitude": rec["latitude"],
                "longitude": rec["longitude"],
                "location_name": rec["station_name"] or "GKVK Agricultural Research Farm",
                "state": "Karnataka",
                "viewpoint": rec["viewpoint"] or "Top (Dorsal)",
                "camera_id": rec["station_id"],
                "verification_status": "AI_DETECTED",
                "risk_level": rec["severity"] or "LOW",
                "notes": f"Sync from edge buffer (local_id: {rec['local_id']})"
            }

            try:
                res = requests.post(self.ingest_url, json=payload, timeout=3.0)
                if res.status_code in [200, 201]:
                    synced_ids.append(rec["id"])
                else:
                    err = f"HTTP {res.status_code}: {res.text[:100]}"
                    self.db.mark_failed(rec["id"], err)
                    logger.warning(f"Upload rejected for local_id='{rec['local_id']}': {err}")
            except Exception as e:
                err = str(e)
                self.db.mark_failed(rec["id"], err)
                logger.warning(f"Network exception for local_id='{rec['local_id']}': {err}")

        if synced_ids:
            self.db.mark_synced(synced_ids)
            logger.info(f"Successfully synchronized {len(synced_ids)} observations to central platform.")

        return len(synced_ids)

    def _worker_loop(self):
        logger.info(f"Resilient Sync Worker started (Target: {self.ingest_url})")
        while self.running:
            try:
                self.sync_once()
            except Exception as e:
                logger.error(f"Unexpected error in sync worker: {e}")
            time.sleep(self.current_interval_sec)

    def start(self):
        if not self.running:
            self.running = True
            self._thread = threading.Thread(target=self._worker_loop, daemon=True)
            self._thread.start()

    def stop(self):
        self.running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        logger.info("Resilient Sync Worker stopped.")

if __name__ == "__main__":
    db = OfflineBufferDatabase()
    manager = ResilientSyncManager(db)
    print("Edge Sync Service standalone test:")
    print("Health check:", manager.check_backend_health())
    print("Buffer stats:", db.get_stats())
    synced = manager.sync_once()
    print(f"Synced {synced} records on manual sweep.")
