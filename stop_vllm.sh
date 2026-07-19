#!/usr/bin/env bash
# Stop the vLLM evaluation server started by serve_vllm.sh.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

python -c "from src.utils.vllm_lifecycle import stop_vllm_server; import sys; sys.exit(0 if stop_vllm_server() else 1)"
