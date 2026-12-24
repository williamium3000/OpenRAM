#!/usr/bin/env bash
# LingBot-VA closed-loop parity on one GPU (scripts/parity/lingbot_va_closed_loop.py): the reference server + client,
# then ours, then the comparison (<dir>/compare.json); EGL without MSAA. Other arguments go to the client and to ours
# (--task-ids .., --num-trials N). From ~/openram/repo:
#   CUDA_VISIBLE_DEVICES=5 bash scripts/parity/lingbot_va_closed_loop.sh ~/openram/runs/lingbot_cl/t0 --task-ids 0 --num-trials 2
set -uo pipefail
dir=$1; shift
export PYTHONPATH=scripts/parity/no_msaa:. HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py=$HOME/openram/envs/lingbot_ref/bin/python
sim=$HOME/openram/envs/starvla_libero/bin/sim-python
s=scripts/parity/lingbot_va_closed_loop.py
port=$((29000 + RANDOM % 900))
mkdir -p "$dir"
if [ ! -s "$dir/ref_episodes.done" ]; then
  "$py" $s server --port $port --out "$dir/ref_calls.jsonl" > "$dir/server.log" 2>&1 &
  server=$!
  "$sim" $s client --port $port --out "$dir/ref_episodes.jsonl" "$@" > "$dir/client.log" 2>&1 && date > "$dir/ref_episodes.done"
  kill $server; wait $server
fi
[ -s "$dir/ours/results.json" ] || "$py" $s ours --run-dir "$dir/ours" "$@" > "$dir/ours.log" 2>&1
"$py" $s compare --ref-calls "$dir/ref_calls.jsonl" --ref-episodes "$dir/ref_episodes.jsonl" --ours "$dir/ours" \
  > "$dir/compare.json"
tail -1 "$dir/compare.json"
