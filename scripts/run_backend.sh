#!/usr/bin/env bash
# Script to launch InsectSentinel India Backend (FastAPI) on Port 8005
set -e
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT"

echo "Starting InsectSentinel FastAPI Backend on http://127.0.0.1:8005..."
exec python3 -m uvicorn backend.main:app --host 127.0.0.1 --port 8005 --reload
