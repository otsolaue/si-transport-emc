#!/usr/bin/env bash
# Send ./code/ to Roihu
set -euo pipefail
cd "$(dirname "$0")"
[ -f .env ] && source .env

REMOTE_HOST="${REMOTE_HOST:-roihu-gpu}"
REMOTE_DIR="${REMOTE_DIR:-si-transport-emc}"

rsync -avP code/ "$REMOTE_HOST:$REMOTE_DIR/"
