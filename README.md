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

## License

[MIT](LICENSE). `agent/`, `docs/`, and `src/` are derived from
[osnava/learnJetson](https://github.com/osnava/learnJetson), also MIT.
