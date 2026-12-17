#!/usr/bin/env python3
"""
InsectSentinel India — Viva Demo Reset Script
Restores the database and edge queues to the deterministic baseline state.
Ensures zero lingering test artifacts before starting a project viva.
"""

import os
import sys
import shutil
import sqlite3

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.database import engine, Base
from backend.seed_data import init_db_and_seed

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(PROJECT_ROOT, "insectsentinel.db")
EDGE_BUFFER_PATH = os.path.join(PROJECT_ROOT, "edge", "edge_buffer.db")

def reset_demo():
    print("=" * 65)
    print("INSECTSENTINEL INDIA — RESETTING VIVA DEMONSTRATION STATE")
    print("=" * 65)

    # 1. Reset Edge SQLite Buffer
    print("[1] Clearing edge buffer database...")
    if os.path.exists(EDGE_BUFFER_PATH):
        try:
            conn = sqlite3.connect(EDGE_BUFFER_PATH)
            cur = conn.cursor()
            cur.execute("DELETE FROM buffered_observations")
            conn.commit()
            conn.close()
            print("    [✓] edge_buffer.db wiped cleanly.")
        except Exception as e:
            os.remove(EDGE_BUFFER_PATH)
            print(f"    [✓] edge_buffer.db removed: {e}")
    else:
        print("    [✓] No existing edge buffer.")

    # 2. Reset Central Database Tables & Seed
    print("[2] Resetting central SQLite database (insectsentinel.db)...")
    try:
        # Drop all tables and recreate with standard seed
        Base.metadata.drop_all(bind=engine)
        init_db_and_seed()
        print("    [✓] Database re-initialized and populated with deterministic seed data.")
    except Exception as e:
        print(f"    [!] Error resetting database: {e}")
        return False

    # 3. Verify Baseline Record Counts
    from backend.database import SessionLocal
    from backend.models import InsectObservation, MonitoringStation, SpeciesInfo, EarlyWarningAlert
    
    db = SessionLocal()
    try:
        n_obs = db.query(InsectObservation).count()
        n_stn = db.query(MonitoringStation).count()
        n_sp = db.query(SpeciesInfo).count()
        n_alt = db.query(EarlyWarningAlert).count()
        print("\n[3] Baseline Seed Verification:")
        print(f"    - Monitoring Stations: {n_stn}")
        print(f"    - Species Catalog:     {n_sp}")
        print(f"    - Base Observations:   {n_obs}")
        print(f"    - Active Alerts:       {n_alt}")
        assert n_stn >= 6
        assert n_sp >= 10
        assert n_obs >= 50
    finally:
        db.close()

    print("\n" + "=" * 65)
    print("DEMO RESET COMPLETE: System is in pristine viva state.")
    print("=" * 65)
    return True

if __name__ == "__main__":
    success = reset_demo()
    sys.exit(0 if success else 1)
