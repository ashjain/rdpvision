#!/bin/bash
set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${PROJECT_DIR}/qwen_vl_env"
MODEL_DIR="${PROJECT_DIR}/Qwen3-VL-8B-Instruct"
PID_FILE="${PROJECT_DIR}/.vllm.pid"
LOG_FILE="${PROJECT_DIR}/vllm_server.log"
PORT="${VLLM_PORT:-8000}"
GPU_MEMORY_UTILIZATION="${GPU_MEM_UTIL:-0.90}"

# Check if already running
if [ -f "${PID_FILE}" ]; then
    PID=$(cat "${PID_FILE}")
    if kill -0 "${PID}" 2>/dev/null; then
        echo "[ERROR] vLLM server is already running (PID: ${PID})"
        echo "        Use ./stop.sh to stop it first."
        exit 1
    else
        echo "[WARN] Stale PID file found. Cleaning up..."
        rm -f "${PID_FILE}"
    fi
fi

# Check venv exists
if [ ! -d "${VENV_DIR}" ]; then
    echo "[ERROR] Virtual environment not found at ${VENV_DIR}"
    echo "        Run ./setup_env.sh first."
    exit 1
fi

# Check model exists
if [ ! -d "${MODEL_DIR}" ]; then
    echo "[ERROR] Model not found at ${MODEL_DIR}"
    echo "        Run ./setup_env.sh first."
    exit 1
fi

# Activate venv
source "${VENV_DIR}/bin/activate"

echo "============================================"
echo "  Starting vLLM Server"
echo "  Model: ${MODEL_DIR}"
echo "  Port:  ${PORT}"
echo "  Log:   ${LOG_FILE}"
echo "============================================"

# Start vLLM server in background
nohup python -m vllm.entrypoints.openai.api_server \
    --model "${MODEL_DIR}" \
    --served-model-name "qwen3-vl-8b" \
    --port "${PORT}" \
    --dtype bfloat16 \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
    --max-model-len 32768 \
    --trust-remote-code \
    --limit-mm-per-prompt '{"image": 10, "video": 1}' \
    > "${LOG_FILE}" 2>&1 &

VLLM_PID=$!
echo "${VLLM_PID}" > "${PID_FILE}"

echo "[OK] vLLM server started (PID: ${VLLM_PID})"
echo ""
echo "Waiting for server to be ready..."

# Wait for server to be ready (up to 5 minutes)
MAX_WAIT=300
ELAPSED=0
while [ $ELAPSED -lt $MAX_WAIT ]; do
    if curl -s "http://localhost:${PORT}/health" > /dev/null 2>&1; then
        echo "[OK] Server is ready! Listening on http://localhost:${PORT}"
        echo ""
        echo "  API endpoint: http://localhost:${PORT}/v1/chat/completions"
        echo "  Model name:   qwen3-vl-8b"
        echo ""
        echo "  To analyze a video:"
        echo "    source qwen_vl_env/bin/activate"
        echo "    python analyze_video.py <video_file>"
        exit 0
    fi
    # Check if process is still alive
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
        echo "[ERROR] vLLM server process died. Check ${LOG_FILE} for details."
        rm -f "${PID_FILE}"
        exit 1
    fi
    sleep 5
    ELAPSED=$((ELAPSED + 5))
    echo "  ... waiting (${ELAPSED}s elapsed)"
done

echo "[WARN] Server did not become ready within ${MAX_WAIT}s."
echo "       It may still be loading. Check ${LOG_FILE} for status."
echo "       PID: ${VLLM_PID}"