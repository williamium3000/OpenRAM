#!/usr/bin/env bash
# Show a remote run's status. Usage: scripts/watch.sh <host> <exp> [n_log_lines]
set -euo pipefail
host=$1; exp=$2; n=${3:-20}
ssh "$host" "cd actionkit/runs/$exp && (tmux has-session -t $exp 2>/dev/null && echo 'tmux: running' || echo 'tmux: exited'); \
  cat status.json 2>/dev/null; echo; tail -n 3 metrics.jsonl 2>/dev/null; echo '--- log'; tail -n $n train.log"
