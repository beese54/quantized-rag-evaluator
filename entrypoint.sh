#!/bin/bash
set -e

# Start Phoenix observability server in the background
if [ "${PHOENIX_ENABLED:-true}" = "true" ]; then
    echo "[entrypoint] Starting Phoenix on port 6006..."
    phoenix serve --port 6006 --host 0.0.0.0 &
    PHOENIX_PID=$!
    sleep 2
    echo "[entrypoint] Phoenix started (PID $PHOENIX_PID) — UI at http://localhost:6006"
fi

exec "$@"
