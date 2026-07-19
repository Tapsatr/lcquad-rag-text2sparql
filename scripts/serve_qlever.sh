#!/usr/bin/env bash
# Launch a local QLever Wikidata SPARQL endpoint via Docker.
#
# NOTE: This is for a Docker-capable HOST only. Inside the OpenShift pod there
# is no Docker — use the native in-pod workflow in docs/qlever_setup.md with
# scripts/Qleverfile.wikidata-truthy (qlever get-data / index / start).
#
# Prerequisites:
#   - Docker with enough disk for a Wikidata index (~100-200Gi recommended)
#   - PVC / data dir mounted (OpenShift: /data/qlever)
#
# Usage:
#   ./scripts/serve_qlever.sh
#   QLEVER_DATA=/data/qlever QLEVER_PORT=7019 ./scripts/serve_qlever.sh
#
# Then point the pipeline at it:
#   export SPARQL_EXECUTOR=qlever
#   export QLEVER_ENDPOINT=http://localhost:7019
#   python run_project.py 20   # smoke test
#
# Notes:
#   - Full Wikidata indexing is a multi-hour / multi-day job depending on hardware.
#   - For quick smoke tests without QLever, use: SPARQL_EXECUTOR=wdqs python run_project.py 20
set -euo pipefail

QLEVER_DATA="${QLEVER_DATA:-/data/qlever}"
QLEVER_PORT="${QLEVER_PORT:-7019}"
QLEVER_IMAGE="${QLEVER_IMAGE:-adfreiburg/qlever:latest}"
QLEVER_CONTAINER="${QLEVER_CONTAINER:-qlever-wikidata}"

mkdir -p "$QLEVER_DATA"

echo "QLever data dir: $QLEVER_DATA"
echo "Port: $QLEVER_PORT"
echo "Image: $QLEVER_IMAGE"
echo ""
echo "If you do not yet have an index under $QLEVER_DATA, follow docs/qlever_setup.md"
echo "to download a dump and run qlever index / qlever start."
echo ""

if docker ps -a --format '{{.Names}}' | grep -qx "$QLEVER_CONTAINER"; then
  echo "Starting existing container: $QLEVER_CONTAINER"
  docker start "$QLEVER_CONTAINER"
else
  echo "Creating container: $QLEVER_CONTAINER"
  # Generic QLever serve; adjust volume layout to match your index layout.
  # See https://github.com/ad-freiburg/qlever and docs/qlever_setup.md
  docker run -d --name "$QLEVER_CONTAINER" \
    -p "${QLEVER_PORT}:7001" \
    -v "${QLEVER_DATA}:/index" \
    "$QLEVER_IMAGE" \
    || {
      echo "Docker run failed. You may need a custom entrypoint for your index."
      echo "See docs/qlever_setup.md for the recommended host-based workflow."
      exit 1
    }
fi

echo "QLever should be reachable at http://localhost:${QLEVER_PORT}"
echo "Smoke test: SPARQL_EXECUTOR=qlever QLEVER_ENDPOINT=http://localhost:${QLEVER_PORT} python run_project.py 20"
