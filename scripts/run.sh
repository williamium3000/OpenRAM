#!/usr/bin/env bash
# Launch <cmd> in remote tmux session <exp>, from ~/actionkit/repo with ~/actionkit/env.sh sourced.
# Output goes to ~/actionkit/runs/<exp>/train.log. Usage: scripts/run.sh <host> <exp> <cmd...>
set -euo pipefail
host=$1; exp=$2; shift 2
ssh "$host" "mkdir -p actionkit/runs/$exp && tmux new -d -s $exp \
  'cd ~/actionkit/repo && source ~/actionkit/env.sh && $* > ~/actionkit/runs/$exp/train.log 2>&1'"
echo "started $exp on $host (log: ~/actionkit/runs/$exp/train.log)"
