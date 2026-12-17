#!/usr/bin/env bash
# Script to launch InsectSentinel India Frontend (Vite + React) on Port 5175
set -e
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT/frontend"

echo "Starting InsectSentinel React Frontend on http://127.0.0.1:5175..."
exec npm run dev -- --host 127.0.0.1 --port 5175
