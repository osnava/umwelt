#!/bin/sh
# Recalibrate the camera yaw from the scene (fusion.py selfcal), for a camera that is not fixed.
#   selfcal.sh [seconds=60]
# While it records, walk across in front of the rig, 1.5-4 m away, left to right and back, whole
# body in the image. Prints the new rig dir; /ssd/umwelt/rig-selfcal/latest points to the last good one.
set -e
S=${1:-60}; T=$(date +%Y%m%d-%H%M%S)
REC=/ssd/umwelt/rec/$T-selfcal; RIG=/ssd/umwelt/rig-selfcal/$T
cd "$(dirname "$0")"
python3 camera.py record --cam /dev/v4l/by-id/*EMEET*-video-index0 --lidar /dev/serial/by-id/*CP2102* \
  --seconds "$S" --out "$REC" --ctrl focus_automatic_continuous=0,focus_absolute=500,zoom_absolute=100 > "/tmp/selfcal-$T.log" 2>&1
python3 fusion.py selfcal "$REC" --out "$RIG" 2>&1 | grep -v 'default stream'
ln -sfn "$RIG" /ssd/umwelt/rig-selfcal/latest
echo "rig: $RIG   ->   python3 fusion.py run <rec> --out DIR --rig /ssd/umwelt/rig-selfcal/latest"
