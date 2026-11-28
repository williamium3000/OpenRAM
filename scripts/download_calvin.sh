#!/usr/bin/env bash
# Download CALVIN task_ABC_D.zip (555,309,812,705 bytes; no published checksum: integrity = exact size + the zip's
# per-member CRC32, checked by the extraction) to ~/openram/data/calvin and extract it. N parallel byte ranges, each
# resumed by appending from its current size, restarted when it stalls (< 10 KB/s for 2 min). Rerunning resumes. The
# zip is deleted once the extraction is verified (<host>'s was, 2026-11-20); running again downloads it anew.
# Progress: ~/openram/runs/<exp>/status.json. Usage (server):
#   scripts/run.sh <host> reconvla_dl_calvin bash scripts/download_calvin.sh reconvla_dl_calvin
set -euo pipefail
URL=http://calvin.cs.uni-freiburg.de/dataset/task_ABC_D.zip
SIZE=555309812705
N=16
OPENRAM=$HOME/openram
OUT=$OPENRAM/data/calvin
P=$OUT/parts
STATUS=$OPENRAM/runs/$1/status.json
mkdir -p "$P"
SEG=$(( (SIZE + N - 1) / N ))
size() { stat -c %s "$1" 2>/dev/null || echo 0; }

segment() {  # $1 = index
  local start=$(( $1 * SEG )) end=$(( ($1 + 1) * SEG - 1 )) f=$P/part.$1 have
  (( end < SIZE )) || end=$(( SIZE - 1 ))
  while have=$(size "$f"); (( have < end - start + 1 )); do
    curl -sf --connect-timeout 30 --speed-limit 10240 --speed-time 120 -r $(( start + have ))-$end "$URL" >> "$f" || sleep 10
  done
}

status() {  # $1 = state
  local have=0 i
  for i in $(seq 0 $(( N - 1 ))); do have=$(( have + $(size "$P/part.$i") )); done
  local now=$(date +%s)
  local rate=$(( (have - ${LAST_HAVE:-$have}) / (now - ${LAST_T:-now} + 1) ))
  LAST_HAVE=$have LAST_T=$now
  printf '{"state": "%s", "bytes": %d, "total": %d, "pct": %.2f, "rate_mb_s": %.2f, "time": "%s"}\n' "$1" "$have" \
    "$SIZE" "$(echo "100 * $have / $SIZE" | bc -l)" "$(echo "$rate / 1000000" | bc -l)" "$(date -Is)" > "$STATUS"
}

if [ ! -f "$OUT/task_ABC_D.zip" ]; then
  pids=()
  for i in $(seq 0 $(( N - 1 ))); do segment "$i" & pids+=($!); done
  while [ -n "$(jobs -r)" ]; do status downloading; sleep 60; done
  wait "${pids[@]}"
  status assembling
  cat $(for i in $(seq 0 $(( N - 1 ))); do echo "$P/part.$i"; done) > "$OUT/task_ABC_D.zip.tmp"
  mv "$OUT/task_ABC_D.zip.tmp" "$OUT/task_ABC_D.zip"
  rm -r "$P"
fi
[ "$(size "$OUT/task_ABC_D.zip")" -eq "$SIZE" ]
printf '{"state": "extracting", "time": "%s"}\n' "$(date -Is)" > "$STATUS"
# No unzip on the servers; Python's zipfile checks every member's CRC32. The official
# validation/.hydra/merged_config.yaml replaces the vendored copy (checked below).
"$OPENRAM/envs/openram/bin/python" -m zipfile -e "$OUT/task_ABC_D.zip" "$OUT"
echo "75c1c15067e4bd543d1b69a654769836f6cbbf55c4e44ae30da255c45609523f  $OUT/task_ABC_D/validation/.hydra/merged_config.yaml" \
  | sha256sum -c
rm "$OUT/task_ABC_D.zip"
printf '{"state": "done", "time": "%s"}\n' "$(date -Is)" > "$STATUS"
echo DOWNLOAD_DONE
