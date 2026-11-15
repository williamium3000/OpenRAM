#!/usr/bin/env bash
# Push code (never artifacts) to <host>:~/actionkit/repo. Usage: scripts/sync.sh <host>
set -euo pipefail
host=$1
cd "$(dirname "$0")/.."
rsync -az --delete \
  --exclude '.git' --exclude '.venv' --exclude '__pycache__' --exclude '*_cache' --exclude '.DS_Store' \
  --exclude '/claude/' --exclude '/runs/' --exclude '/data/' --exclude '/outputs/' --exclude '/checkpoints/' \
  --exclude '*.pt' --exclude '*.ckpt' --exclude '*.safetensors' --exclude '*.mp4' \
  ./ "$host:actionkit/repo/"
echo "synced to $host:~/actionkit/repo"
