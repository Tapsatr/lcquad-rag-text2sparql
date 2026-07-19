#!/usr/bin/env bash
# Fetch evaluation artifacts from the OpenShift pod to local eval_results/<name>/.
set -euo pipefail

usage() {
  echo "Usage: $0 <eval_results_subdirectory_name>" >&2
  echo "Example: $0 qwen27b_oracle_links_qlever" >&2
}

if [ $# -ne 1 ]; then
  usage
  exit 1
elif [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
  usage
  exit 0
fi

RUN_NAME="$1"
if [[ "$RUN_NAME" == *"/"* || "$RUN_NAME" == *".."* || -z "$RUN_NAME" ]]; then
  echo "Error: Invalid run name '$RUN_NAME'." >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_RESULTS_DIR="${SCRIPT_DIR}/eval_results"
mkdir -p "$EVAL_RESULTS_DIR"
DEST_DIR="$(cd "$EVAL_RESULTS_DIR" && mkdir -p -- "$RUN_NAME" && cd -- "$RUN_NAME" && pwd)"

echo "Detecting active kgqa / lcquad / nl2sql pod..."
POD_NAME=$(oc get pods --no-headers -o custom-columns=":metadata.name" \
  | grep -E '^(kgqa-|lcquad-|nl2sql-)' | head -n 1)

if [ -z "$POD_NAME" ]; then
  echo "Error: No running pod starting with kgqa-/lcquad-/nl2sql- was found." >&2
  exit 1
fi

copy_if_exists() {
  local pod_path="$1"
  local dest_path="$2"
  local label="$3"
  if oc exec "$POD_NAME" -- test -f "$pod_path" 2>/dev/null; then
    echo "  Copying ${label}..."
    oc cp "${POD_NAME}:${pod_path}" "$dest_path"
  else
    echo "  Skipping ${label} (not found on pod)"
  fi
}

echo "Fetching evaluation results from pod: $POD_NAME"
echo "Destination: $DEST_DIR"

while IFS= read -r remote_file; do
  [ -z "$remote_file" ] && continue
  base_name="$(basename "$remote_file")"
  copy_if_exists "$remote_file" "${DEST_DIR}/${base_name}" "$base_name"
done < <(oc exec "$POD_NAME" -- sh -c 'ls -1 /app/data/evaluation_results* 2>/dev/null || true')

for log_file in vllm.log validation.log; do
  copy_if_exists "/app/${log_file}" "${DEST_DIR}/${log_file}" "$log_file"
done

echo "Fetch completed. Results saved to: $DEST_DIR"
