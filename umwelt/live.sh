#!/usr/bin/env bash
# The whole Umwelt live: vLLM first (unless already serving :8010), then live.py. Runs ON THE JETSON.
#   umwelt/live.sh [live.py args...]       e.g.  umwelt/live.sh --video --vlm-periodic --seconds 120
# env: VIEWER=1 serves MJPEG on :5000 (§8) · VLLM_MIN_AVAIL_MB launcher gate (default 6500) · COSMOS_ENV
# Rig: /ssd/umwelt/rig-selfcal/latest (selfcal.sh) if present, else the Part 2 rig. Stops vLLM on exit
# if it started it.
set -u
cd "$(dirname "$0")"
export COSMOS_ENV=${COSMOS_ENV:-$HOME/cosmos-env-058}
OUT=/ssd/umwelt/live/$(date +%Y%m%d-%H%M%S)
mkdir -p "$OUT"
STARTED=
if ! curl -sf -m 3 localhost:8010/v1/models > /dev/null; then
  echo "starting vLLM (log $OUT/launch.log)"
  if ! ~/launch_vllm.sh > "$OUT/launch.log" 2>&1; then
    echo "vLLM launch failed: $(grep -E 'GATE|FAIL|DEVIATION' "$OUT/launch.log" | tail -2)"; exit 1
  fi
  STARTED=1
fi
trap '[ -n "$STARTED" ] && ~/launch_vllm.sh stop > /dev/null' EXIT
RIG=/ssd/umwelt/rig-selfcal/latest
[ -e "$RIG" ] || RIG=/ssd/umwelt/rig
python3 live.py --out "$OUT" --rig "$RIG" "$@" 2> >(grep -v 'default stream' >&2)
result=$?
echo "out: $OUT"
exit "$result"
