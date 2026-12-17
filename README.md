# Umwelt

**Extending a planar sensor's perceptual world with vision-language reasoning.**

![Jetson Orin Nano 8GB](https://img.shields.io/badge/Jetson-Orin%20Nano%208GB-76B900?logo=nvidia&logoColor=white)
![TensorRT 10.3](https://img.shields.io/badge/TensorRT-10.3-76B900?logo=nvidia&logoColor=white)
![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![No ROS · No PyTorch at runtime](https://img.shields.io/badge/runtime-no%20ROS%20%C2%B7%20no%20PyTorch-555)
![License: MIT](https://img.shields.io/badge/license-MIT-blue)

A road-scene logger that runs **a LiDAR, a camera, an object detector and a
2-billion-parameter vision-language model at the same time on an 8 GB edge
board**. The LiDAR measures, the detector names, and the language model
explains what the LiDAR cannot see.

It is a learning project built on the idea behind NVIDIA's
[Alpamayo](https://www.nvidia.com/en-us/solutions/autonomous-vehicles/alpamayo/):
machines that **sense, perceive, reason and act**. Here that idea is scaled down
to an 8 GB board and a $142 LiDAR, with one hard rule: it may plan, but only in
shadow. [How it maps ↓](#from-alpamayo-to-umwelt)

[![Umwelt live demo: camera with LiDAR-ranged person box, top-down LiDAR map, and VLM answers](results/umwelt-live-demo-preview.webp)](results/umwelt-live-demo.mp4)

▶ **[Watch the full live demo](results/umwelt-live-demo.mp4)** (2 min 44 s, MP4, 5.5 MB):
the whole stack running live on the Jetson. [What's on screen ↓](#the-live-demo)

> **This is a logger, not a control system.** No output of this stack may be
> wired to actuation on a public road.

---

## Contents

- [At a glance](#at-a-glance)
- [How it works](#how-it-works)
- [From Alpamayo to Umwelt](#from-alpamayo-to-umwelt)
- [Engineering highlights](#engineering-highlights)
- [Status](#status)
- [Results](#results)
- [Known limits](#known-limits)
- [Learn from this repo](#learn-from-this-repo)
- [Repository layout](#repository-layout)
- [Why "Umwelt"](#why-umwelt)

## At a glance

| | |
|---|---|
| **Board** | NVIDIA Jetson Orin Nano 8GB Super, JetPack 6.2.2, MAXN_SUPER |
| **Sensors** | LDROBOT STL-27L planar LiDAR (10 Hz, one plane at 0.45 m) over raw UART, plus a USB camera |
| **Detector** | YOLO11n, FP16, 384×640, on bare TensorRT: **2.95 ms** GPU, **6.8 ms** end-to-end, **99.9 %** parity with the Ultralytics reference |
| **VLM** | NVIDIA Cosmos-Reason2-2B (FP8) on vLLM, asynchronous, never in the perception loop |
| **Live run** | 1,790 LiDAR sweeps, **0 dropped**; detection + fusion **10.4 ms** per sweep; 30 VLM answers, 0 failures, ~4 s each |
| **Memory** | Everything co-resident in 8 GB; **198 MB** free at the tightest point of a 10-minute stress screen |
| **Code** | ~3,000 lines of Python, one process, one CUDA context, unit tests beside each module |

## How it works

Three jobs, one process. The language model sits beside the loop, never in it.

```mermaid
flowchart LR
    L["STL-27L LiDAR<br/>raw UART, 10 Hz"] --> S["Sector trigger<br/>(camera's field of view)"]
    C["USB camera"] --> P["Pair the nearest<br/>buffered frame"]
    S --> P
    P --> D["YOLO11n<br/>bare TensorRT"]
    D --> F["Fusion<br/>image column → bearing → LiDAR range"]
    F --> T["Tracker<br/>range rate, closing time"]
    T --> R[("Recording<br/>replayable logs")]
    T --> V["Live viewer<br/>MJPEG"]
    T -. "async, fire-and-forget" .-> Q["Cosmos-Reason2-2B<br/>on vLLM"]
    Q -. "descriptions" .-> R
```

**Division of labour.** The LiDAR measures distance. The detector names what
it knows (cars, people, bikes). The VLM explains the rest: things above or
below the scan plane, LiDAR returns with no matching detection, and sensor
disagreements that point at glass or mirrors.

**Failure degrades in one direction.** VLM down → tracks lose their
descriptions, geometry is unaffected. Detector slow → sweeps drop. LiDAR
silent → hard stop, and it is the most reliable part of the stack.

## From Alpamayo to Umwelt

[Alpamayo 2 Edge for robotics](https://developer.nvidia.com/blog/enable-reasoning-based-robotic-navigation-with-nvidia-alpamayo/)
(NVIDIA, December 2026) is a 2B model that takes camera frames and an
instruction and returns a plan: eight future waypoints (x, y, heading) for a
motion controller to follow. Umwelt follows the same four stages, with the
pieces split apart so each one can be measured.

| Stage | Alpamayo | Umwelt today | Next in Umwelt |
|---|---|---|---|
| **Sense** | Up to 4 cameras, with a history of frames | LiDAR at 10 Hz plus one camera, read with raw drivers | — |
| **Perceive** | Inside the model, end to end | YOLO11n + LiDAR fusion + tracker: measured range, range rate, closing time | — |
| **Reason** | Cosmos backbone reasons about layout and intent | Cosmos-Reason2-2B (same family) describes one frame, asynchronously | Add the object's measured path over the last few seconds; ask what is happening, why, and what comes next |
| **Act** | 8 waypoints to a motion controller | Nothing, by design | Shadow mode: predict where each tracked object goes next, log it, never act on it |
| **Evaluate** | Success rate; distance between predicted and real paths (minADE / minFDE) | A verification gate per part; VLM value test pending | Score each prediction against where the LiDAR actually saw the object go |

Where Umwelt differs on purpose:

- **The model is graded, not trusted.** The LiDAR measures, so every
  prediction the reasoning model makes can be checked against a measured
  track. That turns a demo into an experiment.
- **Other objects' paths first, not the rig's own.** Alpamayo plans the robot's
  own path, which needs the robot's own motion. Umwelt has no odometry, so it
  starts with the paths of the people and vehicles it tracks.
- **Orin Nano, not Thor.** Alpamayo 2 Edge targets Jetson Thor. Whether it can
  run on this board at all is an open question, tracked in the
  [VLM selection log](vlm-candidates-2026-09.md#addendum-5--alpamayo-2-edge-for-robotics-the-small-release-exists-2026-12-14).

**Roadmap on the Alpamayo track**, in order.

1. 🟡 *Built and replayed on recorded runs; not yet run live.*
   Cause-and-effect questions to Cosmos-Reason2-2B: one camera image plus the
   person's last 4 s of LiDAR track as text, answered as NOW / WHY / NEXT.
   The deployment allows one image per question, so the measured path stands
   in for extra frames. On 45 replayed questions every answer came back
   complete and in format, but NEXT was right only for people standing
   still (16 of 25) and wrong for all 20 who moved: the model describes
   well and does not extrapolate. ([details](umwelt.md#agent-completion-report))
2. ⬜ Shadow-mode waypoints for tracked objects, in Alpamayo's 8 × (x, y, heading)
   format, scored with minADE / minFDE against the LiDAR tracks.
3. ⬜ Export recordings to [LeRobot](https://github.com/huggingface/lerobot)
   format, so drives can feed NVIDIA's
   [Alpamayo training recipes](https://github.com/NVlabs/alpamayo-recipes).
4. ⬜ A memory test of Alpamayo 2 Edge on this board, like the Step 3.5
   co-residency test, once a JetPack 6 runtime for it exists.

## Engineering highlights

Each of these is a decision taken against a specific alternative, with the
reasoning in [the spec](umwelt.md#settled-decisions).

- **A VLM and a detector sharing 8 GB.** vLLM alone wants most of the board.
  Fitting both meant measuring memory rather than estimating it, controlling
  launch order, and keeping everything else lean. A 10-minute co-residency
  screen proved the fit before the fusion code was written, so the project
  could fail cheaply if it was going to.
- **No PyTorch at runtime.** A PyTorch CUDA context costs 0.6–1.0 GB before any
  weights load. The detector is exported to ONNX, built into an engine with
  `trtexec` on the target, and driven by the bare TensorRT runtime through
  `ctypes` bindings to CUDA, then checked box-for-box against the reference.
- **No ROS 2.** The LiDAR protocol is parsed straight off the serial port (CRC8
  framing, per-packet timestamps). That saves 300–600 MB, keeps one CUDA
  context, and gives true per-point timing that `LaserScan` would discard.
- **1-D late fusion.** Image column → bearing → LiDAR range. Calibration is a
  handful of numbers, not a full 3-D extrinsic. The camera's yaw against the
  LiDAR (7.86°) was measured and checked on held-out edges, and is re-fitted
  each session from a person walking through view.
- **Robust where it matters.** The sweep trigger is driven by angle, never by
  return validity, so a glass wall cannot stall the 10 Hz cadence. Range is the
  20th percentile inside a box, so one background point through a gap cannot
  wreck it.
- **Honest about what language models are good at.** In the demo, Cosmos
  describes activities well (drinking from a bottle, holding a phone) but
  repeats the distance it was given unreliably. So every number on screen comes
  from the LiDAR, never from the model.
- **Built with an AI agent under a written rulebook.** The Jetson is operated
  through [`agent/AGENTS.md`](agent/AGENTS.md): what an agent may do, what needs
  the owner's approval, and what is forbidden, with field notes on every trap
  already paid for.

## Status

[GitHub issues](https://github.com/osnava/umwelt/issues) track current work.
Use the [label guide](docs/issue-labels.md) to find tasks by component,
status and required equipment. The [vehicle plan](docs/vehicle.md) covers
the move from the indoor demo to street logging.

Built in the [spec's order](umwelt.md#build-order); each part has a
verification gate that must pass before the next starts.

| Part | What | State |
|---|---|---|
| 1 | LiDAR reader over raw UART: CRC8 framing, sector trigger, raw capture | ✅ Gates pass |
| 2 | Camera capture, intrinsics, LiDAR↔camera yaw alignment | ✅ Gates pass |
| 3 | YOLO11n engine on bare TensorRT, parity gate | ✅ Gates pass |
| 3.5 | Co-residency screen: VLM + detector, 10 min | ✅ 198 MB to spare |
| 4 | Fusion and tracking: ranged boxes, tracks, closing time | 🟡 Indoor-tested; road session pending |
| 6 | Asynchronous VLM client | 🟡 Running live; value test pending |
| 7 | 30-minute screen and ≥ 2 h soak | ⬜ To do |
| 8 | Live viewer (MJPEG) | 🟡 LAN demo done; in-car link pending |

Parts 6 and 8 were built ahead of order for the live demo.

## Results

### The rig

Camera stacked above the LiDAR, the Jetson beside them on the desk.

![The rig](results/rig.jpg)

### The live demo

Everything at once on the 8 GB board: LiDAR and camera at 10 Hz, YOLO11n on
TensorRT, fusion and tracking, and Cosmos-Reason2-2B on vLLM.
[Watch it](results/umwelt-live-demo.mp4). On screen:

- **Left, the camera.** The green box is the detected person, labelled with the
  LiDAR range, the number of beams that hit them, the track ID and the range
  rate. A red **CLOSING** banner appears when someone approaches fast enough,
  with the time to reach the rig at that rate. The strip along the bottom is
  every LiDAR return in view, coloured by range.
- **Right, top: the LiDAR from above.** The rig is the triangle; grey dots are
  walls and furniture; the person is highlighted with their track and range.
- **Right, bottom: the VLM.** Every ~6 s the frame and the LiDAR geometry go to
  Cosmos, which answers what the person is doing. Each answer is shown with its
  latency and age; it never slows the perception loop.

Over the run: 1,790 sweeps with none dropped, detection + fusion 10.4 ms per
sweep, 30 VLM answers with no failures (4.0 s typical), and at least 270 MB of
memory free throughout.

### Part 1: one LiDAR sweep, seen from above

Range rings every metre; the green lines are the camera's field of view. The
STL-27L sees one plane at 0.45 m: walls, furniture legs, a doorway.

![LiDAR polar plot](results/part1-lidar-polar.png)

### Part 2: camera calibration

The checkerboard before (top) and after (bottom) undistortion. Straight edges
are what keep image columns honest as bearings.

![Undistortion check](results/part2-undistort-check.jpg)

Red lines are where the LiDAR finds depth edges, projected into the image
through the calibration. They land on the bottle's sides.

![LiDAR edges on a bottle](results/part2-lidar-edges-bottle.jpg)
![LiDAR edges on a stack](results/part2-lidar-edges-stack.jpg)

### Part 3: detections on a street scene

The 384×640 engine on frames from a Manhattan street video. Green boxes are
on-plane classes the LiDAR should range; orange are off-plane (traffic lights,
signs).

![Road detections 1](results/part3-road-detections-1.jpg)
![Road detections 2](results/part3-road-detections-2.jpg)

### Step 3.5: co-residency

Available memory and swap over the 10-minute screen: vLLM loads first, then the
detector runs at the LiDAR's 10 Hz with a VLM request every 15 s. Neither
crossed its declared limit.

![Co-residency memory](results/part3.5-coresidency-memory.png)

## Known limits

Stated up front because they define where the results are valid
([full table](umwelt.md#operating-envelope)):

- **One plane.** Blind to overhangs, kerbs and anything above or below 0.45 m.
  That gap is what the VLM is for.
- **Range.** 25 m on white targets, about 10 m on black ones: at 50 km/h that
  is under a second of warning on a dark car.
- **Glass and mirrors** read as free space. Whether the VLM catches them is a
  hypothesis to test, not an assumed capability.
- **VLM latency** of seconds rules it out of any control decision.

Valid for logging at ≤ 30 km/h, in parking lots, campus and residential roads,
with a human driving.

## Learn from this repo

Each topic has working code and a spec section that explains the *why*,
including the traps.

| If you want to learn… | Read the code | Then the reasoning |
|---|---|---|
| Parsing a sensor's binary protocol off a serial port | [`umwelt/lidar.py`](umwelt/lidar.py) | [Part 1](umwelt.md#part-1--lidar-over-raw-uart) |
| Camera calibration and LiDAR↔camera alignment | [`umwelt/calib.py`](umwelt/calib.py), [`umwelt/camera.py`](umwelt/camera.py) | [Part 2](umwelt.md#part-2--camera-and-calibration) |
| Running YOLO on TensorRT without PyTorch | [`umwelt/detector.py`](umwelt/detector.py) | [Part 3](umwelt.md#part-3--detector-engine), [INT8 engines](docs/performance/int8-tensorrt-engines.md) |
| Sensor fusion and simple tracking | [`umwelt/fusion.py`](umwelt/fusion.py) | [Part 4](umwelt.md#part-4--fusion-and-tracking) |
| Serving a VLM on an 8 GB edge board | [`agent/launch_vllm.sh`](agent/launch_vllm.sh) | [Cosmos on vLLM](docs/cosmos-reason2-vllm.md), [Part 7](umwelt.md#part-7--co-residency-test) |
| An async VLM annotator and live viewer | [`umwelt/live.py`](umwelt/live.py) | [Part 6](umwelt.md#part-6--vlm-client), [Part 8](umwelt.md#part-8--passenger-view-mjpeg-tap) |
| Choosing a small VLM | | [VLM selection log](vlm-candidates-2026-09.md) |
| Jetson pitfalls already paid for | | [Do not do these things](umwelt.md#do-not-do-these-things), [field notes](agent/FIELD_NOTES.md), [runbooks](docs/troubleshooting/README.md) |
| Letting an AI agent operate hardware safely | [`agent/jetson.sh`](agent/jetson.sh) | [The rulebook](agent/AGENTS.md) |

The tests sit beside the code (`umwelt/test_*.py`) and show each module's
contract in a few lines.

## Repository layout

| Path | What it is |
|---|---|
| [`umwelt.md`](umwelt.md) | The spec: thesis, settled decisions, traps, build order, measurements |
| [`umwelt/`](umwelt/) | The logger: `lidar.py`, `camera.py`, `calib.py`, `detector.py`, `fusion.py`, `live.py`, tests |
| [`results/`](results/) | Figures and the demo video shown above |
| [`agent/`](agent/) | Operating kit for the Jetson: agent rulebook, `jetson.sh`, vLLM launcher, hardware-doc tooling |
| [`docs/`](docs/) | Runbooks (boot, storage, vLLM) and performance notes |
| [`cameras/`](cameras/) | Camera profiles and capture-format findings |
| [`src/`](src/) | Reference code inherited from learnJetson |
| [`vlm-candidates-2026-09.md`](vlm-candidates-2026-09.md) | The VLM selection log that picked Cosmos-Reason2-2B |

## Why "Umwelt"

From Jakob von Uexküll (1934): an organism's *Umwelt* is the world as its
senses let it perceive it, not the world as it is. A tick's Umwelt has three
dimensions: butyric acid, warmth and touch. That is its whole world, and it is
enough to live in.

The STL-27L's Umwelt is a single horizontal plane. Everything above or below it
does not exist, as far as the sensor is concerned. This project asks: with a
$142 LiDAR plane and a 2B model, what can be measured, and what must be
inferred? That question shapes every design decision, from the on-plane /
off-plane class split to the entire role of the VLM. The full story is in
[`umwelt.md`](umwelt.md).

## License

[MIT](LICENSE). `agent/`, `docs/` and `src/` are derived from
[osnava/learnJetson](https://github.com/osnava/learnJetson), also MIT.
