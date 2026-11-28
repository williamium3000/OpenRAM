#!/usr/bin/env bash
# Launch <cmd> in remote tmux session <exp>, from ~/openram/repo with ~/openram/env.sh sourced.
# Output goes to ~/openram/runs/<exp>/train.log. Usage: scripts/run.sh <host> <exp> <cmd...>
set -euo pipefail
host=$1; exp=$2; shift 2
ssh "$host" "mkdir -p openram/runs/$exp && tmux new -d -s $exp \
  'cd ~/openram/repo && source ~/openram/env.sh && $* > ~/openram/runs/$exp/train.log 2>&1'"
echo "started $exp on $host (log: ~/openram/runs/$exp/train.log)"
