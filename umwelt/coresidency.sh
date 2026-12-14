#!/usr/bin/env bash
# Co-residency screen (§3.5; Part 7 reuses it with a longer duration): vLLM
# first, then the detector at the 10 Hz sector cadence, a VLM request every
# 15 s, vmstat throughout. Runs ON THE JETSON from the repo checkout:
#   umwelt/coresidency.sh <minutes> [out_dir]      env: COSMOS_ENV (default ~/cosmos-env-058)
#
# Limits, declared 2026-12-13 before the first run:
#   - MemAvailable < 200 MB once the detector is up (VLM idle) -> stop: that is the result (Part 7 step 2)
#   - any 5 s sample: MemAvailable < 100 MB, or swap used > 256 MB -> abort
# Exit: 0 ran to the end · 1 vLLM did not launch · 2 a limit stopped it
set -u
MIN=${1:?minutes}
OUT=${2:-/ssd/umwelt/cores/$(date +%Y%m%d-%H%M%S)-${MIN}min}
ENGINE=/ssd/umwelt/det/yolo11n-fp16-384x640.engine
SRC=/ssd/ny_streets.mp4
FRAMES=/ssd/umwelt/det/road/src
export COSMOS_ENV=${COSMOS_ENV:-$HOME/cosmos-env-058}
cd "$(dirname "$0")"
mkdir -p "$OUT"

log() { echo "[$(date +%T)] $*" | tee -a "$OUT/screen.log"; }
avail() { free -m | awk 'NR==2{print $7}'; }
swap() { free -m | awk 'NR==3{print $3}'; }
mem() { log "$1: $(free -m | awk 'NR==2{printf "used %s avail %s", $3, $7} NR==3{printf " swap_used %s", $3}')"; }

DET= VLM= VM=
cleanup() {
  kill $DET $VLM $VM 2>/dev/null
  wait $DET $VLM 2>/dev/null
  ~/launch_vllm.sh stop | tee -a "$OUT/screen.log"
  sleep 3
  mem after_stop
  docker ps -a --format '{{.Names}}' | tee -a "$OUT/screen.log"
}
trap cleanup EXIT

log "screen ${MIN} min, env $COSMOS_ENV, launcher gate ${VLLM_MIN_AVAIL_MB:-6500} MB, out $OUT"
vmstat -t 5 > "$OUT/vmstat.log" & VM=$!
mem before_launch
~/launch_vllm.sh > "$OUT/launch.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then log "vLLM launch failed rc=$rc: $(grep -E 'GATE|FAIL|KV cache' "$OUT/launch.log" | tail -2)"; exit 1; fi
sleep 5
mem vllm_idle
docker logs cosmos-vllm 2>&1 | grep -E 'KV cache|Loading took|Model loading' | tee -a "$OUT/screen.log"
docker stats --no-stream --format '{{.Name}} mem={{.MemUsage}}' | tee -a "$OUT/screen.log"

python3 detector.py loop --engine $ENGINE --src $SRC --seconds $((MIN * 60)) --log "$OUT/detector.jsonl" \
  2> >(grep -v 'default stream' >> "$OUT/detector.err") & DET=$!
sleep 20
mem detector_up
if [ "$(avail)" -lt 200 ]; then log "STOP: under 200 MB available with the detector up"; exit 2; fi

python3 - "$FRAMES" "$OUT/vlm.jsonl" $((MIN * 60 - 20)) <<'PY' & VLM=$!
import base64, glob, json, sys, time, urllib.request
import cv2
frames, out, seconds = sorted(glob.glob(sys.argv[1] + '/*.png')), sys.argv[2], float(sys.argv[3])
Q = ('Describe the traffic scene ahead in two sentences: the road users, '
     'where they are, and anything that could cross the vehicle\'s path.')
t_end, k = time.time() + seconds, 0
while time.time() < t_end:
    jpg = cv2.imencode('.jpg', cv2.imread(frames[k % len(frames)]))[1].tobytes()
    body = {'model': 'cosmos-reason2-2b', 'max_tokens': 150, 'messages': [{'role': 'user', 'content': [
        {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(jpg).decode()}},
        {'type': 'text', 'text': Q}]}]}
    t0 = time.time()
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(
            'http://localhost:8010/v1/chat/completions', json.dumps(body).encode(),
            {'Content-Type': 'application/json'}), timeout=120))
        rec = {'t': t0, 's': round(time.time() - t0, 2), 'usage': r.get('usage'),
               'finish': r['choices'][0].get('finish_reason'), 'text': r['choices'][0]['message'].get('content')}
    except Exception as e:
        rec = {'t': t0, 's': round(time.time() - t0, 2), 'error': repr(e)}
    open(out, 'a').write(json.dumps(rec) + '\n')
    k += 1
    time.sleep(max(0.0, 15 - (time.time() - t0)))       # 15 s cooldown between dispatches
PY

min_avail=$(avail)
max_swap=$(swap)
while kill -0 $DET 2>/dev/null; do
  a=$(avail); s=$(swap)
  [ "$a" -lt "$min_avail" ] && min_avail=$a
  [ "$s" -gt "$max_swap" ] && max_swap=$s
  echo "$(date +%s) $a $s" >> "$OUT/mem.log"
  if [ "$a" -lt 100 ] || [ "$s" -gt 256 ]; then log "ABORT: avail $a MB, swap used $s MB"; exit 2; fi
  sleep 5
done
mem end_of_run
log "min avail ${min_avail} MB, max swap used ${max_swap} MB"
