# Umwelt

Extending a planar sensor's perceptual world with vision-language reasoning.

▶ **[Watch the live demo](results/umwelt-live-demo.mp4)** — the whole stack
running on the Jetson for 2 min 44 s ([what's on screen](#results)).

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
- **Part 4 — fusion and tracking**: boxes ranged by the LiDAR, α-β tracks,
  closing time; built and tested indoors. The road gates (cars at 5–20 m)
  are pending a road session. The camera is not rigidly mounted, so its yaw
  is re-fitted each session from a person walking in view (`selfcal.sh`).
- **Live demo**: the whole stack running together on the board — perception
  loop, Cosmos as an asynchronous annotator, live viewer (see below). Built
  ahead of the plan's order for a demo; the Part 6 value test and Part 7
  soak are still to do.

## The rig

Camera stacked above the LiDAR, the Jetson beside them on the desk.

![The rig](results/rig.jpg)

## Results

**Live demo — the whole stack on the Jetson, in a room (2 min 44 s).** Click
the preview for the full video.

[![Umwelt live demo preview](results/umwelt-live-demo-preview.webp)](results/umwelt-live-demo.mp4)

[Full video (MP4, 5.5 MB)](results/umwelt-live-demo.mp4)

Everything runs at once on the 8 GB Orin Nano: the LiDAR and camera at 10 Hz,
yolo11n on TensorRT, the fusion and tracker, and Cosmos-Reason2-2B on vLLM.
On screen:

- **Left — the camera.** The green box is the detected person, labelled with
  the LiDAR range, the number of beams that hit them, the track ID and the
  range rate. A red **CLOSING** banner appears when someone approaches fast
  enough, with the time to reach the rig at that rate. The strip along the
  bottom is every LiDAR return in view, coloured by range.
- **Right, top — the LiDAR from above.** The rig is the triangle; grey dots
  are walls and furniture; the person is highlighted with their track and
  range.
- **Right, bottom — the VLM.** Every ~6 s the frame and the LiDAR geometry
  go to Cosmos, which answers what the person is doing. The answer
  describes the moment it was asked about, shown with its latency and age;
  it never slows the perception loop.

Over the run: 1,790 sweeps with none dropped, detection + fusion 10.4 ms per
sweep, 30 VLM answers with no failures (4.0 s typical), and at least 270 MB
of memory free throughout. Cosmos describes activities well — drinking from
a bottle, holding a phone or a book — but is unreliable at repeating the
distance it was given: the numbers on the boxes and the map come from the
LiDAR, never from the language model. That split is the design.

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
