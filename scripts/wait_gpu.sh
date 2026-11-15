#!/usr/bin/env bash
# Run <cmd...> on <n> GPUs once that many have stayed under <max_used_mib> MiB in use for 4 checks a minute apart
# (the GPUs are shared with other jobs); CUDA_VISIBLE_DEVICES is set to them.
# Usage: scripts/wait_gpu.sh <n> <max_used_mib> <cmd...>
set -euo pipefail
n=$1; max=$2; shift 2
free_gpus() {
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits |
    awk -F', ' -v m="$max" '$2 < m {print $1}' | head -n "$n" | paste -sd, -
}
streak=0; last=""
until [ "$streak" -ge 3 ]; do
  sleep 60
  cur=$(free_gpus)
  if [ "$(tr , '\n' <<<"$cur" | grep -c .)" -eq "$n" ] && [ "$cur" = "$last" ]; then streak=$((streak + 1)); else streak=0; fi
  last=$cur
done
export CUDA_VISIBLE_DEVICES=$cur
echo "wait_gpu: CUDA_VISIBLE_DEVICES=$cur at $(date -u +%FT%TZ)"
exec "$@"
