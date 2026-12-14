# Umwelt

Extending a planar sensor's perceptual world with vision-language reasoning.

Umwelt is a road-scene understanding **logger** for the Jetson Orin Nano 8GB.
An LDROBOT STL-27L planar LiDAR supplies metric geometry — a single horizontal
scan plane at 0.45 m. A USB camera and YOLO11n on bare TensorRT add detection,
and Cosmos-Reason2-2B annotates asynchronously what the scan plane cannot see.
Everything is recorded for offline analysis.

**This is a logger, not a control system.** No output of this stack may be
wired to actuation on a public road.

## Why "Umwelt"

From von Uexküll (1934): an organism's *Umwelt* is the world as its sensors
permit it to perceive — not the world as it is. The STL-27L's Umwelt is one
plane; everything above or below it does not exist, as far as the sensor is
concerned. This project uses a small language model to extend that Umwelt past
its physical limit, and that thesis shapes every design decision — the
`ON_PLANE`/`OFF_PLANE` split, `MIN_BEAMS`, the entire role of the VLM. The
full story is in the plan, [`umwelt.md`](umwelt.md).

## Repository layout

| Path | What it is |
|---|---|
| [`umwelt.md`](umwelt.md) | The plan and spec: thesis, settled decisions, build order |
| [`umwelt/`](umwelt/) | The logger — `lidar.py`, `camera.py`, `detector.py`, `calib.py`, tests |
| [`agent/`](agent/) | Operating kit for the Jetson: agent rulebook, `jetson.sh`, hardware-doc corpus tooling |
| [`docs/`](docs/) | Runbooks (boot, storage, vLLM) and reference docs |
| [`src/`](src/) | Reference code inherited from learnJetson (single-inference-owner conventions) |
| [`cameras/`](cameras/) | Camera attach notes and capture-format findings |
| [`vlm-candidates-2026-09.md`](vlm-candidates-2026-09.md) | The VLM selection log that picked Cosmos-Reason2-2B |

## Status

Early hardware phase, building in the plan's order:

- **Part 1 — LiDAR**: STL-27L reader over raw UART — CRC8 framing, sector
  trigger, raw capture. Report gates pass.
- **Part 2 — camera + calibration**: capture formats mapped, intrinsics
  calibrated, LiDAR↔camera yaw alignment measured (`YAW_OFFSET 7.86°`) with
  held-out edge-residual verification.
- **Part 3 — detector**: yolo11n FP16 at 384×640 on bare TensorRT — 2.95 ms
  GPU compute, 6.8 ms end-to-end, 99.9 % parity with the Ultralytics
  reference, −2.8 pt mAP50-95 for the non-square shape.
- **Step 3.5 — co-residency screen**: Cosmos-Reason2-2B on vLLM and the
  detector ran together for 10 minutes on the 8 GB board, with 198 MB of
  memory left at the tightest point.

## The rig

Camera stacked above the LiDAR, the Jetson beside them on the desk.

![The rig](results/rig.jpg)

## Results

**Part 1 — one LiDAR sweep, seen from above.** Range rings every metre; the
green lines are the camera's field of view. The STL-27L sees one plane at
0.45 m: walls, furniture legs, a doorway.

![LiDAR polar plot](results/part1-lidar-polar.png)

**Part 2 — camera intrinsics.** The checkerboard frame before (top) and after
(bottom) undistortion; the straightened edges are what keeps image columns
honest as bearings.

![Undistortion check](results/part2-undistort-check.jpg)

**Part 2 — LiDAR edges on the image.** Red lines are where the LiDAR finds
depth edges, projected through the calibration; the strip along the bottom
is every return, coloured by range. The edges land on the bottle's sides.

![LiDAR edges on a bottle](results/part2-lidar-edges-bottle.jpg)
![LiDAR edges on a stack](results/part2-lidar-edges-stack.jpg)

**Part 3 — detections on a street scene.** The 384×640 engine on frames from
a Manhattan street video: green boxes are on-plane classes (the LiDAR should
range them), orange are off-plane (traffic lights, signs).

![Road detections 1](results/part3-road-detections-1.jpg)
![Road detections 2](results/part3-road-detections-2.jpg)

**Step 3.5 — co-residency.** Available memory and swap over the 10-minute
screen: vLLM loads first, then the detector runs at the LiDAR's 10 Hz with a
VLM request every 15 s. Neither crossed its declared limit.

![Co-residency memory](results/part3.5-coresidency-memory.png)

## License

[MIT](LICENSE). `agent/`, `docs/`, and `src/` are derived from
[osnava/learnJetson](https://github.com/osnava/learnJetson), also MIT.
