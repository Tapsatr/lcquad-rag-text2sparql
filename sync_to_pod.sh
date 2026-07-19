#!/usr/bin/env bash
# Synchronize local FinetuneKGQA files to the remote OpenShift pod.
set -euo pipefail

echo "Detecting active kgqa / lcquad / nl2sql pod..."
POD_NAME=$(oc get pods --no-headers -o custom-columns=":metadata.name" \
  | grep -E '^(kgqa-|lcquad-|nl2sql-)' | head -n 1)

if [ -z "$POD_NAME" ]; then
  echo "Error: No running pod starting with kgqa-/lcquad-/nl2sql- was found." >&2
  exit 1
fi

echo "Syncing files to pod: $POD_NAME..."
oc rsync . "$POD_NAME:/app" \
  --no-perms \
  --exclude='results_rag_lcquad/' \
  --exclude='data/' \
  --exclude='venv/' \
  --exclude='.git/' \
  --exclude='__pycache__/' \
  --exclude='checkpoints/' \
  --exclude='eval_results/' \
  --exclude='rag_components_base/' \
  --exclude='rag_components_specialist/'

echo "Sync completed successfully."
