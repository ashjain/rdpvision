#!/bin/bash

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="${PROJECT_DIR}/.vllm.pid"

if [ ! -f "${PID_FILE}" ]; then
    echo "[INFO] No PID file found. vLLM server does not appear to be running."
    exit 0
fi

PID=$(cat "${PID_FILE}")

if ! kill -0 "${PID}" 2>/dev/null; then
    echo "[INFO] Process ${PID} is not running. Cleaning up PID file."
    rm -f "${PID_FILE}"
    exit 0
fi

echo "[INFO] Stopping vLLM server (PID: ${PID})..."

# Send SIGTERM for graceful shutdown
kill "${PID}" 2>/dev/null

# Wait up to 30 seconds for graceful shutdown
MAX_WAIT=30
ELAPSED=0
while [ $ELAPSED -lt $MAX_WAIT ]; do
    if ! kill -0 "${PID}" 2>/dev/null; then
        echo "[OK] vLLM server stopped gracefully."
        rm -f "${PID_FILE}"
        exit 0
    fi
    sleep 1
    ELAPSED=$((ELAPSED + 1))
done

# Force kill if still running
echo "[WARN] Server did not stop gracefully. Sending SIGKILL..."
kill -9 "${PID}" 2>/dev/null
sleep 1

if ! kill -0 "${PID}" 2>/dev/null; then
    echo "[OK] vLLM server force-stopped."
else
    echo "[ERROR] Failed to stop vLLM server (PID: ${PID})."
fi

rm -f "${PID_FILE}"