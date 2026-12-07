#!/usr/bin/env bash
# Fetch job output, CSVs and plots from Roihu into ./output, store into ./output/
set -euo pipefail
cd "$(dirname "$0")"                      # run from the repo root, wherever it is
[ -f .env ] && source .env                # optional per-user overrides

REMOTE_HOST="${REMOTE_HOST:-roihu-gpu}"   # an alias from ~/.ssh/config
REMOTE_DIR="${REMOTE_DIR:-si-transport-emc}"   # relative to your home on Roihu

mkdir -p output
rsync -avP "$REMOTE_HOST:$REMOTE_DIR/emc_*" "$REMOTE_HOST:$REMOTE_DIR/*.csv" \
           "$REMOTE_HOST:$REMOTE_DIR/*.png" output/
