#!/bin/bash
set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${PROJECT_DIR}/qwen_vl_env"
MODEL_NAME="Qwen/Qwen3-VL-8B-Instruct"
MODEL_DIR="${PROJECT_DIR}/Qwen3-VL-8B-Instruct"

echo "============================================"
echo "  Screen Recording Analysis Pipeline Setup"
echo "============================================"

# Step 1: Create virtual environment
if [ -d "${VENV_DIR}" ]; then
    echo "[INFO] Virtual environment already exists at ${VENV_DIR}"
else
    echo "[STEP 1] Creating Python 3.12 virtual environment..."
    /usr/bin/python3.12 -m venv "${VENV_DIR}"
    echo "[OK] Virtual environment created."
fi

# Step 2: Activate and install dependencies
echo "[STEP 2] Installing dependencies..."
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip
pip install -r "${PROJECT_DIR}/requirements.txt"
echo "[OK] Dependencies installed."

# Step 3: Download model
if [ -d "${MODEL_DIR}" ] && [ "$(ls -A ${MODEL_DIR}/*.safetensors 2>/dev/null)" ]; then
    echo "[INFO] Model already downloaded at ${MODEL_DIR}"
else
    echo "[STEP 3] Downloading ${MODEL_NAME}..."
    huggingface-cli download "${MODEL_NAME}" --local-dir "${MODEL_DIR}"
    echo "[OK] Model downloaded to ${MODEL_DIR}"
fi

echo ""
echo "============================================"
echo "  Setup complete!"
echo "  Model: ${MODEL_DIR}"
echo "  Venv:  ${VENV_DIR}"
echo ""
echo "  Next steps:"
echo "    1. Start the vLLM server:  ./start.sh"
echo "    2. Run analysis:           source qwen_vl_env/bin/activate && python analyze_video.py <video_file>"
echo "    3. Stop the server:        ./stop.sh"
echo "============================================"