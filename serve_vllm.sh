#!/usr/bin/env bash
# Serve the fine-tuned merged model with vLLM for LC-QuAD evaluation.
#
# Usage (inside the pod):
#   ./serve_vllm.sh
# Or detached:
#   nohup ./serve_vllm.sh > vllm.log 2>&1 &
# Then:
#   curl -s localhost:8000/v1/models
#   python run_project.py 10
#
# Stop before LLM training:
#   ./stop_vllm.sh
set -euo pipefail

if [ -z "${HOME:-}" ] || [ "${HOME}" = "/" ]; then
  export HOME=/data
fi
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/data/.cache/vllm}"
export FLASHINFER_WORKSPACE_DIR="${FLASHINFER_WORKSPACE_DIR:-/data/.cache/flashinfer}"
mkdir -p "$VLLM_CACHE_ROOT" "$FLASHINFER_WORKSPACE_DIR"

VLLM_BIN="${VLLM_BIN:-/app/venv-vllm/bin/vllm}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-40960}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
SERVED_NAME="${SERVED_NAME:-Qwen/Qwen3.6-27B}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_PATH="${MODEL_PATH:-$(cd "$SCRIPT_DIR" && python -c 'import config; print(config.PATHS["merged_model"])')}"

if [ ! -d "$MODEL_PATH" ]; then
  echo "ERROR: merged model not found at: $MODEL_PATH" >&2
  echo "Make sure LLM training finished and saved the merged model first." >&2
  exit 1
fi

echo "Serving '$MODEL_PATH'"
echo "  as '$SERVED_NAME' on port $PORT (max_model_len=$MAX_MODEL_LEN, gpu_util=$GPU_MEM_UTIL)"

exec "$VLLM_BIN" serve "$MODEL_PATH" \
  --served-model-name "$SERVED_NAME" \
  --language-model-only \
  --trust-remote-code \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --port "$PORT"
