# Umwelt

Extending a planar sensor's perceptual world with vision-language reasoning.

Implementation plan for a two-sensor road-scene understanding logger on Jetson
Orin Nano 8GB. A planar LiDAR supplies metric geometry; a physical-AI VLM
explains what the scan plane cannot see.

**Stack:** LDROBOT STL-27L + USB camera + YOLO11n + Cosmos-Reason2-2B.

**This is a logger, not a control system.** No output of this stack may be wired
to actuation on a public road. See [Operating envelope](#operating-envelope).

### On the name

Jakob von Uexküll (1934): an organism's *Umwelt* is the world as its sensors
permit it to perceive — not the world as it is, but the world as it is
accessible. A tick's Umwelt has three dimensions: butyric acid, warmth, touch.
That is its entire world, and it is enough to live in.

The STL-27L's Umwelt is a single horizontal plane at 0.45 m. Everything above or
below it does not exist as far as the sensor is concerned.

This project uses a language model to extend that Umwelt past its physical
limit. That is the thesis, and every design decision follows from it — the
`ON_PLANE`/`OFF_PLANE` split, `MIN_BEAMS`, the entire role of the VLM.

The world-model literature asks what an agent's internal representation looks
like given rich sensing. Umwelt asks the inverse: with a $142 plane and a 2B
model, what can be measured, and what must be inferred?

---

## AGENT EXECUTION PROTOCOL

**Read this section fully before executing any command.** The rulebook for this
device is [`agent/AGENTS.md`](agent/AGENTS.md) — allowed / ask-first /
forbidden, discovery, escalation. It overrides anything here; this section only
adds what the plan needs on top of it.

### Actor labels

- `# HOST: jetson` — run over SSH on the Jetson (`agent/jetson.sh ssh <ip> …`)
- `# HOST: pc` — run on the operator's PC

Never run a `HOST: pc` command on the Jetson or vice versa (aarch64 vs x86_64).

### Step markers

Same vocabulary as `docs/cosmos-reason2-vllm.md` (one meaning per marker across
the repo), plus `[DETACHED]` and `[MEASURE]`.

| Marker | Meaning |
|---|---|
| `[AUTO]` | Execute directly. Idempotent unless noted. |
| `[CONFIRM]` | Destructive, session-affecting, needs the owner's sudo, or installs a package. Ask the operator first. |
| `[HUMAN]` | The agent **cannot** do this. Stop and hand off. |
| `[BLOCKING]` | Nothing downstream may start until this is done (the runbook's meaning). |
| `[DETACHED]` | Does not return. `setsid nohup … &` with a file log, polled from another session. |
| `[GATE]` | Verification. If it fails, **stop** — do not continue. |
| `[MEASURE]` | Record the number in the completion report. It is a result. |

### Failure policy

- Do not skip past a failed `[GATE]`. Every gate exists because a later failure
  would be misattributed.
- Do not substitute a different model, container tag, or precision without
  telling the operator. Several options in this ecosystem look interchangeable
  and are not — see [Settled decisions](#settled-decisions).
- Change **one** parameter at a time, retest, record. Changing several at once
  makes the cause unrecoverable.
- If a command needs `sudo` beyond the scoped whitelist below, stop and report —
  it is `[CONFIRM]`.

### This box (verified over SSH 2026-09-10)

- **Discovery:** the DHCP lease changes per boot — `agent/jetson.sh find`, then
  `agent/jetson.sh ssh <ip>`; USB-C fallback `192.168.55.1`. There is no
  `ssh jetson` alias. The router DHCP reservation is still a pending human item
  in `agent/inventory.md`; doing it is what makes a stable alias possible.
- **sudo is scoped** (`/etc/sudoers.d/agent-toolkit`): passwordless only for
  `docker`, `journalctl`, `systemctl start|stop|restart docker|gdm`.
  `sudo -n true` **fails by design** — never use it as the check. `usermod`,
  udev rules, `sysctl`, `apt`, `pip install`: all `[CONFIRM]`.
- **Page-cache drop without sudo:** `agent/jetson.sh dropcache <ip>` (privileged
  alpine container) — the only sanctioned form of `vm.drop_caches=3` here, and
  only before TRT builds / multi-GB loads (FIELD_NOTES #6).
- **Env file over exports, scripts over SSH strings, `[DETACHED]` for anything
  long** — FIELD_NOTES #17. Stream a script: `agent/jetson.sh ssh <ip> 'cat > ~/x.sh' < x.sh`.
- **Skills and corpus:** detector/export questions go through the installed
  Ultralytics skills (AGENTS.md §Domain agent skills); pin/voltage/header
  questions through `agent/hw-docs/INDEX.md` (route → search → declare, cite
  `doc §section (p. N)`).

---

## Contents

- [What this builds](#what-this-builds)
- [Hardware](#hardware)
- [Settled decisions](#settled-decisions)
- [Do not do these things](#do-not-do-these-things)
- [Part 0 — Machine state and envelope (measured)](#part-0--machine-state-and-envelope-measured-2026-09-10)
- [Part 1 — LiDAR over raw UART](#part-1--lidar-over-raw-uart)
- [Part 2 — Camera and calibration](#part-2--camera-and-calibration)
- [Part 3 — Detector engine](#part-3--detector-engine)
- [Part 4 — Fusion and tracking](#part-4--fusion-and-tracking)
- [Part 5 — Metric depth (future work)](#part-5--metric-depth-optional-phase-2--future-work)
- [Part 6 — VLM client](#part-6--vlm-client)
- [Part 7 — Co-residency test](#part-7--co-residency-test)
- [Part 8 — Passenger view (MJPEG tap)](#part-8--passenger-view-mjpeg-tap)
- [Operating envelope](#operating-envelope)
- [Agent completion report](#agent-completion-report)
- [References](#references)

---

## What this builds

Three loops in one process. The VLM is in none of them.

```
LiDAR 10 Hz  ──┬─► safety ring (360°, cheap obstacle check)
               └─► FOV sector complete ──► pair nearest buffered frame
                                            │
Perception     ────────────────────────────►│ yolo11n → merge riders
                                            │ → cluster → associate → range
                                            │   → track → closing time
                                            │
VLM ~1 per 15s ◄─── event trigger ──────────┘  fire-and-forget, async
```

**Division of labor.** The LiDAR measures. The detector names what it knows.
The VLM explains the rest — objects off the scan plane, LiDAR returns with no
matching detection, and sensor disagreements that indicate glass or mirrors.

**Failure degrades in one direction.** VLM down → tracks lose labels, geometry
unaffected. Detector slow → sweeps drop, safety ring still at 10 Hz. LiDAR
silent → hard stop, and it is the most reliable component in the stack.

---

## Hardware

| | |
|---|---|
| Compute | Jetson Orin Nano 8GB Super (P3767-0005), JetPack 6.2.2 / L4T R36.5.2, TensorRT 10.3.0.30, CUDA 12.6 — verified 2026-09-10 |
| Power mode | MAXN_SUPER, locked at boot by `jetson_clocks.service` (verified active). **Verify, never set** — `nvpmodel -q`, `systemctl is-active jetson_clocks.service`; the boot service owns clocks and fan |
| LiDAR | LDROBOT STL-27L — 25 m, 10 Hz, 0.167°, 921600 baud, UART. Attached 2026-12-13 via CP2102 (`10c4:ea60`) at `/dev/serial/by-id/usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_Controller_0001-if00-port0`; 0° (the arrow on the housing) is the rig's forward |
| Camera | EMEET SmartCam C960 4K (UVC), attached 2026-12-13 on the onboard USB2 hub, mounted on top of the LiDAR, about 8° left of its arrow; profile and measured facts in [`cameras/emeet-smartcam-c960-4k.yaml`](cameras/emeet-smartcam-c960-4k.yaml). Model-agnostic by design: each physical camera is described by a profile in [`cameras/`](cameras/) (schema + regeneration tools there); a profile existing is not a selection. `[HUMAN]` prerequisite for Part 2: attach one and enumerate it on-target |
| Storage | NVMe: rootfs on p1, data on `/ssd` (578 GB free). Everything this plan produces lives under `/ssd/umwelt/` — the `/ssd/int8/` convention |

**No IMU. No OBD-II. No wheel odometry.** Two sensors only. This is a
deliberate constraint — the rig bolts onto any vehicle with no integration.

---

## Settled decisions

Do not re-litigate these. Each was chosen against a specific alternative.

### No ROS 2

LiDAR is read directly from UART in Python. Saves 300–600 MB RSS, and more
importantly keeps the whole perception stack in **one process with one CUDA
context**. Separate ROS nodes would each carry their own context at a few
hundred MB apiece.

Also gains something ROS removes: `sensor_msgs/LaserScan` forces one timestamp
and uniform `angle_increment` across a 100 ms sweep. Raw packets carry
per-packet timestamps, giving true per-point timing for free.

Accepted losses: RViz2 (replace with a `cv2` polar plot), tf2 (irrelevant — the
extrinsic is 3 constants on a rigid mount), `slam_toolbox` (only needed if
Part 5's mapping extension is built).

### No PyTorch in the perception runtime

A PyTorch CUDA context alone is 0.6–1.0 GB before loading any weights. Export
ONNX in the ultralytics container on the Jetson, build the engine on the host
with `trtexec`, load with the bare TensorRT Python runtime plus a CUDA memory
binding.

Precedent on this box: `/ssd/int8/lean_build.py` (copy in
`jetson-recovery/int8/`) builds with only `tensorrt` imported — ~200 MB RSS
against ~2.8 GB for the ultralytics/torch path (issue #7). Same lever, same
reason — and after Part 0 it is not a preference but the only shape that has a
chance next to vLLM.

System `python3` 3.10.12 on 2026-09-10: `tensorrt` 10.3.0, `cv2` 4.10.0,
`numpy` 2.2.6, `onnx` 1.19.1, `onnxruntime` 1.21.1, `torch` 2.9.1 present;
**`pyserial`, `pycuda`, `cuda-python` absent** — one `[CONFIRM]` install
(`pip install --user pyserial`). `cuda-python` is **not** needed: ctypes over
libcudart drives the CUDA bindings, proven by `~/umwelt_rss.py` (2026-09-10).
`ultralytics` exists only inside
`ultralytics/ultralytics:latest-jetson-jetpack6` (8.3.225).

### Detector: `yolo11n`, FP16, `imgsz=384,640`

First reason: this board already has Tier-1 numbers and production engines for
`yolo11n` (FP16 4.271 ms / INT8 3.346 ms GPU compute at 640², −1.5 pt mAP50-95 —
`docs/performance/int8-tensorrt-engines.md`), and `/ssd/yolo11n.pt` is on disk.
The YOLO26 notes below are why not to *switch*, not why to choose. The installed
Ultralytics skills default to YOLO26 — revisit only when the export issues under
References are closed.

Not YOLO26. Ultralytics documents the end-to-end branch **auto-disabling on
TensorRT 10.3.0 with `quantize=8` on JetPack 6** — this exact stack. A Hackster
benchmark on Orin Nano reported bbox drift and confidence misalignment where
YOLOv8 converted cleanly, unrefuted since January 2026. The export path is
still churning (v8.4.124 restored dynamic-size exports that could "silently
bypass confidence filtering"). Silent bypass is the worst failure mode here:
wrong boxes → wrong bearings → wrong ranges, no error anywhere.

Not YOLO12/13 — Ultralytics does not recommend them for production.

Not INT8. Measured on this board: FP16 4.271 ms vs INT8 3.346 ms, for −1.5 pt
mAP50-95. The detector is ~4 ms in a pipeline whose slowest stage is 13.8 s.
Keep INT8 as a memory lever for Part 7 if co-residency comes up short.

`imgsz` tuples are **(height, width)**. `384,640` is landscape. `640,384` is
portrait and would cut the horizontal resolution the bearing lookup depends on.

### VLM: Cosmos-Reason2-2B FP8, vLLM pinned 0.14.0

Post-trained from Qwen3-VL-2B-Instruct for Physical AI, with a self-driving
domain. Shares the Cosmos-Reason backbone that NVIDIA's Alpamayo 1 is built on
— same lineage, correct family for this task.

Deployment per `docs/cosmos-reason2-vllm.md`. Non-negotiable settings:
`--max-model-len 1024`, `--gpu-memory-utilization 0.55`, `--enforce-eager`,
`--enable-prefix-caching`, `--reasoning-parser qwen3`,
`--limit-mm-per-prompt '{"image":1}'`, and the `preprocessor_config.json` patch
to `longest_edge: 50176`.

FP8 on Orin (SM 8.7, Ampere) has **no native tensor core support**. It buys
memory footprint, not throughput. Do not budget latency assuming FP8 speedup.

**The fit is marginal and drifts.** With identical flags, vLLM had 0.2 GiB of KV
cache on 2026-09-01 and **0.08 GiB on 2026-09-10** (0.11 needed for a 1024
window) and refused to start; 0.58 serves — Part 0. The utilization fraction is
of *total* memory. On Orin, vLLM reads free memory **system-wide**
(`psutil.virtual_memory().available` — vLLM 0.14's UMA branch) and sizes the KV
pool as `total×util − (weights + peak activations + the non-torch increase since
vLLM's start)`, so machine state during startup moves the headroom and a launch
is refused at admission (startup ValueError, or the launcher's ≥6500 MB gate).
A *steady* process started before vLLM does **not** shrink the computed KV pool
(it is in the baseline); it eats the real headroom and fails the gates — launch
order still matters. The pool itself can be pinned with
`--kv-cache-memory-bytes` (Part 7, fallback 1): the pool becomes
deterministic; admission does not. Serving, the container holds ~5.9–6.0 GiB
and the box has
**~0.5–0.7 GB available** — there is no slack inside or outside the vLLM budget
worth planning around; Part 7 starts from that number.

### Fusion: 1D, late

Image column → bearing → range. No 3D projection, no point-in-box counting.
Calibration is 2–3 parameters, not a full SE(3) extrinsic.

### No ego-motion estimation

Deliberately removed. The reasoning:

```
Per-box sweep span:  car at 15 m subtends 6.7°
                     6.7/360 × 100 ms = 1.9 ms
Ego travel at 50 km/h: 1.9 ms × 13.9 m/s = 2.6 cm
STL-27L accuracy:      ±2–3 cm
```

The smear inside a bounding box is at or below the sensor noise floor.
Deskewing corrects an error that cannot be measured.

Range rate is barely affected: each object sits at a roughly fixed bearing, so
it is sampled at the same rotational phase every revolution, and any constant
skew cancels in the difference. Δt comes from **measured** timestamps —
rotation is only nominally 10 Hz (datasheet: 6–13 Hz under external control) —
never from an assumed revolution period.

Smear also scales as **1/range**: the 15 m figure sits at the noise floor, but
the same car at 5 m spans ~20° → ~5.6 ms of sweep → ~7.7 cm at 50 km/h, ~2.5×
the ±3 cm accuracy. The argument that generalizes is the range-rate one
(same-phase sampling cancels constant skew); instantaneous close-range range
carries smear above noise — acceptable for a logger, but do not quote the 15 m
figure as if it covered close range.

Radial closing time is range ÷ **relative** closing rate. It never required
absolute ego velocity.

Ego-motion returns only if the semantic-mapping extension is built (Part 5),
because SLAM needs a consistent pose.

---

## Do not do these things

Traps already found and paid for.

| Trap | Consequence | Correct action |
|---|---|---|
| Load an Ultralytics-exported `.engine` with bare TensorRT | Phantom `LLVM ERROR: out of memory` | Build from ONNX with `trtexec`, or strip the 4-byte-LE + JSON metadata header |
| Build a TRT engine without dropping page cache | TRT tactic timing sees *free*, not *available*; tactics silently skipped as "insufficient memory" → quietly slower engine, no error | `agent/jetson.sh dropcache <ip>` first (no sudo; never as a ritual — FIELD_NOTES #6) |
| Build the engine on the PC and copy it over | Engines are bound to TensorRT version and SM; TRT-8-era engines will not deserialize on 10.3 | Export ONNX on PC, build engine on target |
| Trust `laser_scan_dir` without checking | STL-27L is left-hand, **clockwise**; ROS/math convention is CCW. Mirrored data looks exactly like a bad extrinsic | Verify in a polar plot against an asymmetric scene *before* calibrating |
| Byte-at-a-time serial reads | 1800 packets/sec eats a core | Chunked `read(max(1, in_waiting))` |
| Assume the USB-serial adapter is FTDI | The 16 ms latency timer and `setserial low_latency` are FTDI mechanisms; LDROBOT's adapter is typically CP2102, where they do nothing (`setserial` is not installed here anyway). Drivers on this kernel: `cp210x`, `ftdi_sio` — **no `ch341`/`pl2303`**, so a CH340 clone will not enumerate | `lsusb` first, fix the chip you actually have. Or skip USB-serial: 40-pin pins 8/10 are UART1 at 3.3 V → `/dev/ttyTHS1`, free (no getty) — `devkit-carrier-spec.md` §3.3 Table 3-3 (p. 22) |
| Leave a crashed vLLM container un-removed | An exited-but-not-removed `cosmos-vllm` kept ~1 GB of memory held with no process owning it (Part 0, 2026-09-10) — the next launch then profiles against less memory | `~/launch_vllm.sh stop` (or its next preflight's `docker rm -f`) before measuring anything |
| Use mean depth inside a box | One background point through a gap wrecks it | 20th percentile |
| Chain fine-tunes across datasets | Catastrophic forgetting — a documented BDD100K→license-plate run lost accuracy on *all* prior classes | Merge datasets, train once |
| Raise `--gpu-memory-utilization` above 0.60 | Unpredictable mid-session crash instead of a clean error | **Admission refusal** (clean startup error, "KV cache … needed/available"): step **up** to 0.58 or pin the pool (`VLLM_KV_CACHE_BYTES`, Part 7) — stepping *down* makes it worse. **Mid-session OOM only**: then step down (0.52) and shrink the window |

---

## Part 0 — Machine state and envelope (measured 2026-09-10)

Read over SSH on 2026-09-10 with `agent/jetson.sh` (read-only diagnostics plus
the project's own vLLM container). It replaces the assumptions the original
draft made without access to the box.

### Verified facts

| Item | Verified |
|---|---|
| Board / software | Orin Nano 8GB Super (P3767-0005), L4T R36.5.2, kernel 5.15.199-tegra, TensorRT 10.3.0.30, CUDA 12.6 |
| Clocks | MAXN_SUPER, `jetson_clocks.service` active, `multi-user.target` (headless) |
| Memory idle | 7607 MB total, 623 MB used, 6519 MB available; swap 20 GB (16 GB file + 6×634 MB zram), 0 used; `min_free_kbytes` 128 MB |
| Containers | none running; images: vLLM 0.14.0 pin (22.3 GB), ultralytics jetpack6 (14.5 GB, ultralytics 8.3.225), alpine |
| System python3 3.10.12 | tensorrt 10.3.0, cv2 4.10.0, numpy 2.2.6, torch 2.9.1, onnx 1.19.1, onnxruntime 1.21.1, jtop 4.3.2; **no pyserial, pycuda, cuda-python, ultralytics** |
| Tools | `v4l2-ctl` present, `setserial` absent |
| Serial | `/dev/ttyTHS1`, `/dev/ttyTHS2` exist (`root:dialout 660`), no getty on THS1; no `/dev/ttyUSB*`; USB-serial drivers available: `cp210x`, `ftdi_sio` (no `ch341`, no `pl2303`) |
| Groups for `oscar` | docker, gpio, i2c, video, jtop… — **not `dialout`** |
| Attached hardware | nothing on USB beyond hubs and Bluetooth: no camera (`/dev/video*` absent), no LiDAR |
| Storage | `/ssd` 578 GB free; `/ssd/yolo11n.{pt,onnx,engine}`, `/ssd/yolo11n-int8.engine`, `/ssd/int8/` toolchain, COCO val2017 at `/ssd/datasets/coco/`, `/ssd/bus.jpg` |
| Cosmos kit | `~/launch_vllm.sh` + `~/.cosmos-env` in place (1024 / 0.55), NGC FP8 checkpoint present, `preprocessor_config.json` patched (`longest_edge: 50176`) |

### vLLM envelope (the co-residency premise)

Two launches of the project's own vLLM container (`~/launch_vllm.sh`, no other
containers running, page cache dropped by the launcher):

| Run | Flags | Result |
|---|---|---|
| 18:25 | 1024 / **0.55** (the runbook's known-good pair) | **Refused to start**: `0.11 GiB KV cache is needed, 0.08 GiB available; estimated maximum model length 752`. Weights loaded at 2.91 GiB exactly as on 2026-09-01, but the KV headroom that measured 0.2 GiB then was 0.08 GiB now — same flags, same box |
| 18:29 | 1024 / **0.58** (one flag, under the 0.60 ceiling, via `COSMOS_ENV=~/cosmos-env-058`; the real `~/.cosmos-env` untouched) | **Serves.** READY in ~70 s |

With vLLM serving and idle (`free -m`): **used 6435 MB, available 711 MB**;
`docker stats` shows the container at **5.92 GiB / 7.43 GiB**. After four image
requests: available **544 MB**, container 6.03 GiB. After `launch_vllm.sh stop`:
650 MB used / 6499 MB available — nothing leaks.

Pre-retry state worth knowing: after the *failed* 0.55 launch, `used` sat at
1616 MB with no process owning it until the next preflight's `docker rm -f`
removed the exited container. An exited-but-not-removed vLLM container keeps
~1 GB held.

**What this decides.** The runbook's "6–8 GB resident" for vLLM serving is
confirmed at ~5.9–6.0 GiB: the 0.58 fraction (≈ 4.3 GiB of weights, KV and
activations) *plus* the host process, CUDA context and torch outside it. What
is left for perception is **0.5–0.7 GB before margin**, and vLLM's own
activations move ~170 MB between idle and a request. A bare-TensorRT perception
process at ~200–400 MB RSS is numerically possible with no margin; any excess
lands in the 16 GB swapfile with erratic latency. Part 7's fallback ladder
starts at "shrink the VLM", not at "trim perception".

**Image tokens — measured, not 500–600.** `usage.prompt_tokens` with the patched
preprocessor (`longest_edge: 50176`):

| Input | prompt_tokens (image + ~30 tokens of question and chat template) |
|---|---|
| `bus.jpg` full-res, 810×1080 | **83** |
| same image resized to 640×384 client-side | **80** |

An image costs **~50 tokens**; ~820 of the 1024 window remain for text after a
150-token answer. The draft's "550 image tokens / ~120 dynamic" was the WebUI
tuning note from before the preprocessor patch — wrong by 10×.

**Latency and chain-of-thought — measured.** Four requests, `max_tokens`
1 / 1 / 150 / 150: **5.6 s, 0.3 s, 5.9 s, 5.7 s**. The first request after
launch pays ~5 s of warm-up; steady state is ~0.3 s prefill for 80 tokens and
~19 tok/s decode (105 tokens in ~5.6 s). That reconciles the runbook's 13.8 s:
first request plus 150 tokens. Both 150-token answers ended with
`finish_reason: stop` at 102–105 tokens and `reasoning_content` empty — with
`--reasoning-parser qwen3` and no reasoning instruction the model **answers
directly, no `<think>` block**; the 6.5 truncation failure only appears if the
prompt asks for reasoning. Prefix caching bought nothing measurable (prefill is
already ~0.3 s).

Raw logs on the Jetson: `~/logs/umwelt-measure.log` (1024/0.55) and
`~/logs/umwelt-measure-058.log` (1024/0.58). Script: `~/umwelt_measure.sh`
(launch → `free -m` → `docker stats` → four image requests → stop → `free -m`).

---

## Part 1 — LiDAR over raw UART

**Start here. No GPU involved.** Everything above this is straightforward once
the sector fires at a steady 10 Hz.

### 1.1 Port setup `[CONFIRM]`

Needs the owner's sudo (not in the scoped whitelist). Verified 2026-09-10: user
`oscar` is **not in `dialout`**, and every serial node here is `root:dialout 660`.

```bash
# HOST: jetson  [AUTO] — identify the adapter chip before touching anything
lsusb                          # CP2102 10c4:ea60 / FTDI 0403:6001 / CH340 1a86:7523 (no driver on this kernel)
ls -l /dev/serial/by-id/       # stable path (directory absent until an adapter is plugged in)

# HOST: jetson  [CONFIRM] — owner's sudo
sudo usermod -aG dialout oscar # takes effect on the next SSH login
# udev rule mapping the adapter's serial number to /dev/ldlidar (GROUP="dialout"; no chmod 777 rituals)
```

No `setserial` step: it is FTDI-only and not installed. If the adapter *is* FTDI,
`/sys/bus/usb-serial/devices/ttyUSB0/latency_timer` is the knob (1 ms).

**Alternative — no USB-serial at all:** LiDAR TX → 40-pin pin 10 (UART1_RXD),
GND → pin 6, 5 V from pin 2 → `/dev/ttyTHS1` at 921600, no adapter, no latency
timer. Pins and levels per `devkit-carrier-spec.md` §3.3 Table 3-3 (p. 22): all
40-pin signals are 3.3 V. Verified 2026-09-10: `ttyTHS1` exists and nothing
holds it. Still needs `dialout`. Datasheet-verified (LDROBOT STL-27L V0.3,
2022-10-12): TX is 3.3 V TTL (0/3.3/3.6 V), supply 5 V (4.5–5.5 V) — and the
**PWM input must be grounded** when it is not externally driven (grounding
selects internal regulation, 10 Hz default). Do not leave PWM floating.
JetPack note: the JP6 mapping below is verified on this box; a JetPack 7 /
L4T R39.2 report has this UART's TX pad not driving (NVIDIA forum thread
373290) — re-verify after any JetPack upgrade.

### 1.2 Packet format — reference

47-byte frame at **921600 baud** (not 230400 — that is the LD06):

```
offset  size  field
0       1     0x54            header
1       1     0x2C            ver_len (lower 5 bits = 12 points)
2       2     speed           deg/sec, uint16 LE
4       2     start_angle     0.01°, uint16 LE
6       36    12 × {dist:uint16 mm, intensity:uint8}
42      2     end_angle       0.01°, uint16 LE
44      2     timestamp       ms, uint16, rolls over at 30000
46      1     crc8
```

Sanity check: 21600 Hz ÷ 12 = 1800 packets/s × 47 B × 10 bits = ~846 kbps,
fits inside 921600 with margin.

Per-point angle is linear interpolation with wraparound:

```python
diff = (end_angle - start_angle + 36000) % 36000
step = diff / 11.0          # 11 intervals across 12 points
```

**Lift the CRC8 lookup table from `ldlidar_driver/` in the vendor SDK** —
verified 2026-09-10: the 256-entry table and `CalCRC8` live in
`ldlidar_driver/src/dataprocess/lipkg.cpp`; the packed frame struct in
`include/dataprocess/lipkg.h` is exactly the 47-byte layout above. Do not
derive the polynomial.

### 1.3 Reader `[AUTO]` — after a `[CONFIRM]` `pip install --user pyserial` (absent on 2026-09-10)

```python
import serial

ser = serial.Serial('/dev/ldlidar', 921600, timeout=0.05)
buf = bytearray()

while True:
    chunk = ser.read(max(1, ser.in_waiting))
    if not chunk:
        continue
    log_chunk(monotonic_ns(), chunk)  # transport stream, BEFORE parsing — see 1.4
    buf += chunk

    while True:
        i = buf.find(b'\x54\x2c')
        if i < 0:
            del buf[:-1]              # keep one byte; header may straddle
            break
        if i + 47 > len(buf):
            del buf[:i]
            break
        pkt = bytes(buf[i:i+47])
        if crc8(pkt[:46]) == pkt[46]:
            del buf[:i+47]            # valid — consume the whole frame
            handle(pkt)
        else:
            crc_failures += 1
            del buf[:i + 1]           # invalid — resync ONE byte past the false
                                      # header: advancing 47 could swallow a real
                                      # frame that starts inside the candidate
```

Run in a thread. It is I/O bound and releases the GIL.

### 1.4 Raw logging — mandatory `[AUTO]`

Log **raw bytes with host timestamps**, never parsed scans.

```
lidar_raw.bin     # [8-byte host monotonic ns][u32 chunk_len][raw chunk] repeated —
                  # the transport stream as received, before any parsing
frames/000123.jpg
frames.csv        # frame_idx, host_monotonic_ns
```

**Raw chunks are lossless and replayable** — they include the bytes a frame
parser would discard, so corruption events and parser bugs are reproducible
offline (a packet-level log cannot show what it never framed). Parsed scans
bake in every decision not yet made. Cost: ~100 KB/s — an hour is ~350 MB.
The writer runs on a **bounded queue** in its own thread and never blocks the
reader; count discarded bytes, CRC failures, and writer drops per session — a
recording with drops is marked incomplete.

**Replay is a first-class input.** The perception process opens either the live
devices or a log directory (`lidar_raw.bin` + `frames.csv` + `frames/`) through
one switch — the `SOURCE` convention `src/detection_server.py` already uses for
camera-or-file. There is no camera or LiDAR on the box today; after one recorded
drive, Parts 3–6 are developed against the log and Part 7 repeats on identical
input.

### 1.5 Sector trigger `[AUTO]`

```python
# State machine driven by ANGLE, never by return validity:
# OUTSIDE → COLLECTING (FOV entry) → COMPLETE (FOV exit), one emission/rev.
# Validity decides what is STORED; it must never decide whether the trigger
# fires — otherwise a glass wall or open gap (all-zero returns inside the FOV)
# silently suppresses the 10 Hz cadence.
for k in 0..11:
    bearing = to_ccw_radians((start + step*k) % 360.0)   # left-hand CW → CCW
    dist_mm = u16le(pkt, 6 + k*3)
    conf    = u8(pkt, 8 + k*3)
    valid   = dist_mm != 0 and conf >= CONF_MIN

    if in_sector(bearing, FOV_MIN, FOV_MAX):
        if state == OUTSIDE:
            state = COLLECTING; sector_buffer.clear()
        if valid:
            sector_buffer.append((bearing, dist_mm/1000.0, conf, t_host))
    else:
        if state == COLLECTING:               # FOV exit — emit, even if empty
            emit((sector_buffer.copy(), sweep_mid_t, n_fov_points))
            state = OUTSIDE
        if valid:
            safety_ring.update(bearing, dist_mm/1000.0, t_host)  # ring spans 360°,
            # including inside the FOV — the old sketch left the ring blind there
```

`emit` writes a **single pending slot**: if the previous sector was not yet
consumed, replace it and count replacements — a busy consumer must never block
or kill the reader, and a stale sweep must never look current. Emissions carry
a validity status; **empty sectors are emitted as empty** (that is data — glass
and open gaps must not change the cadence). Discard the first partial sector
after startup or resynchronization. A watchdog (no CRC-valid packet for a
configured interval) invalidates current geometry: mark tracks stale, emit
nothing, recover on the next clean revolution.

### 1.6 Verification `[GATE]` `[MEASURE]`

- `cv2` polar plot renders and is usable for orientation/replay checks — its
  refresh rate is a development aid, **not a release gate**
- Sector fires ≈10 Hz **independent of scene content** — count empty-sector
  emissions separately (a glass wall must not change the cadence)
- CRC failure rate recorded — should be near zero. A high rate means baud or
  cabling (there is no `low_latency` knob on CP2102 — see the trap table)
- Scan direction confirmed against an asymmetric scene (a wall on one side only)
- Packet timestamp deltas ≈ 0.55 ms, sector fires ≈ 10 Hz

**Do not proceed until scan direction is confirmed.** A mirrored scan will make
Part 2's calibration converge on a wrong answer that looks plausible.

---

## Part 2 — Camera and calibration

**Camera-agnostic by construction.** Capture formats, stable device paths and
FOV placeholders come from a profile file in [`cameras/`](cameras/) — one YAML
per physical camera, regenerable for any model (`enumerate_dshow.py` on
Windows, `v4l2-ctl --list-formats-ext` on the Jetson) — never hardcoded. A
profile carries device facts (VID:PID, serial, formats, focus/exposure type);
it never carries calibration: `fx`, `cx`, distortion and `YAW_OFFSET` are
properties of the mounted rig (2.1–2.2), and a vendor FOV number does not even
state which axis it measures. Two profile-driven items to resolve at attach
time: **autofocus** (lock or fix focus *before* 2.1 — intrinsics are valid per
focus state; the first profiled candidate, `cameras/emeet-smartcam-c960-4k.yaml`,
has PDAF/TOF AF) and **auto-exposure** (prefer locked exposure/white balance
if the UVC controls allow — `v4l2-ctl -l`; vendor pages only promise
"automatic").

### 2.0 Temporal pairing `[AUTO]`

Camera capture runs **continuously** into a bounded, timestamped frame ring
(the frames are logged anyway, §1.4); sector completion does not fire a
capture — it **pairs** the sweep with the frame nearest the sector's
measurement midpoint. Record pairing skew (frame receipt ts − sector mid ts)
with every sweep; keep device time and host receipt time separate; reject
pairs beyond a declared skew limit (start: 50 ms) as *unsynchronized* rather
than passing them downstream as synchronized. A USB webcam's exposure instant
is not recoverable — measure skew against frame receipt time and set the limit
knowing that.

### 2.1 Intrinsics `[HUMAN]`

Standard checkerboard calibration. Record the **full intrinsics including
distortion coefficients**, and undistort (the horizontal component is what
biases bearings) before any bearing lookup — only `fx` and `cx` are used
after that; this is still a 1D problem.

### 2.2 Extrinsic `[HUMAN]`

Mount the LiDAR directly below the camera, roughly coaxial. Then:

```python
def bearing_of_column(u):
    return atan((u - CX) / FX) + YAW_OFFSET
```

Define the image-coordinate contract once and check it at every hop: canonical
origin/axis convention, boxes mapped back through the detector's
resize/letterbox before `u` is used (the lean runtime restores coordinates
itself — verify, don't assume), and undistorted columns (2.1). For
CCW-positive (left-positive) bearings, image-right is negative — the sign gate
below enforces it.

Solve `YAW_OFFSET` by holding a thin vertical pole at several positions across
the FOV and matching the LiDAR's local range minimum to the pixel column —
**fit on a subset of placements, validate on withheld near/far placements
across the FOV**. Least-squares fit. Add a small lateral offset term only if
coaxial mounting is impossible.

Do **not** attempt `direct_visual_lidar_calibration` or similar — those are
built for 3D scanners and have nothing to register against with a single plane.

### 2.3 Verification `[GATE]` `[MEASURE]`

Overlay projected LiDAR returns onto the live image as a tick strip. Returns
must land on object edges. Report residual as median / p95 / max, in pixels
and radians, against a predeclared tolerance (**declared 2026-12-13, before
measuring: p95 ≤ 1.0°, ≈10 px at fx 562** — a pedestrian at 10 m spans ~2.9°,
a car at 15 m 6.7°, so 1° keeps the range lookup inside the box).
**Range-dependent residuals**
(parallax from a non-coaxial mount) mean the lateral-offset term is required —
or restrict the declared calibrated range band.

**Sign gate first.** `bearing_of_column` is positive for image-right, while the
sector buffer is in CCW radians (image-right is negative). A mirrored convention
cannot be absorbed by `YAW_OFFSET` — least squares converges on a plausible wrong
answer. Before fitting, move the pole from image-left to image-right and confirm
the LiDAR bearing moves the way the code expects; fix the sign in one place,
then fit.

---

## Part 3 — Detector engine

### 3.1 Export ONNX `[AUTO]`

The PC holds the Ultralytics *skills*, not necessarily the package; the container
on the Jetson has 8.3.225 and the weights are already on `/ssd`. CPU export,
seconds. Export from a **suffixed copy** — `yolo export` writes next to its input
and would overwrite the production `/ssd/yolo11n.onnx` (FIELD_NOTES #11).

```bash
# HOST: jetson
mkdir -p /ssd/umwelt && cp -n /ssd/yolo11n.pt /ssd/umwelt/yolo11n-384x640.pt
docker run --rm -v /ssd:/ssd ultralytics/ultralytics:latest-jetson-jetpack6 \
  yolo export model=/ssd/umwelt/yolo11n-384x640.pt format=onnx opset=17 \
  simplify=True imgsz=384,640
```

`imgsz` is **(height, width)**. 384,640 is landscape. (`rect` is a train/val
argument, not an export one — dropped.) The first export may pip-install
`onnxslim` inside the throwaway container; expected.

Rationale for the aspect ratio: the camera is 16:9, square input letterboxes
~40% dead pixels, and only horizontal resolution matters for the bearing
lookup. Keeps all 640 columns, cuts ~40% of the compute.

### 3.2 Build engine `[AUTO]`

```bash
# HOST: pc
agent/jetson.sh dropcache <ip>        # event-time drop, no sudo (FIELD_NOTES #6)

# HOST: jetson
/usr/src/tensorrt/bin/trtexec \
  --onnx=/ssd/umwelt/yolo11n-384x640.onnx \
  --saveEngine=/ssd/umwelt/yolo11n-fp16-384x640.engine \
  --fp16 --memPoolSize=workspace:512M
```

The unit suffix is `M`: trtexec 10.3 reads `512MiB` as **512 bytes** (its log
prints `workspace: 0.00048828 MiB`), and the build then fails on the C2PSA
attention block with "insufficient workspace" — 2026-12-13.
`/ssd/int8/build_trtexec.sh` carries the same `MiB` spelling.

Precedent: `/ssd/int8/build_trtexec.sh` (same `trtexec`, `workspace:…MiB`
syntax proven on TRT 10.3, logs under `/ssd/int8/logs/`). Building from ONNX
with `trtexec` produces a clean engine with no Ultralytics metadata header —
which is why this path is used rather than `yolo export format=engine`. If a
header-carrying twin is ever needed for `yolo val`, `lean_build.py` shows the
4-byte-LE + JSON prefix.

**Accuracy gate for the new shape** `[GATE]` `[MEASURE]`: COCO val2017 is already
at `/ssd/datasets/coco/`. Val the 384×640 ONNX in the container
(`/ssd/int8/val_all.sh` pattern) and record mAP50-95 against the 640² baseline
**0.391**. The Ultralytics skill's rule is *verify parity after every export*;
the draft had no accuracy number for its own engine.

The container's 8.3.225 cannot val a fixed non-square ONNX (it warms up at
`imgsz²` and onnxruntime rejects the shape — 2026-12-13). Instead
`umwelt/detector.py coco` scores val2017 through the shipping runtime
(pycocotools, val settings: conf 0.001, IoU 0.7, multi-label, 300 dets), on
this engine **and** on the 640² production engine; the shape change is the
difference, independent of any scorer offset against 0.391. **Declared
2026-12-13, before measuring: drop ≤ 3.0 pt mAP50-95.** COCO val is mostly
640×480, so 384×640 scores it at 0.8× scale; the 640×360 camera frame is not
downscaled at all — COCO is the pessimistic side.

### 3.3 Class filter `[AUTO]`

```python
DRIVE_CLASSES = {
    0:'person', 1:'bicycle', 2:'car', 3:'motorcycle', 5:'bus',
    6:'train', 7:'truck', 9:'traffic light', 10:'fire hydrant',
    11:'stop sign', 12:'parking meter',
    16:'dog', 17:'horse', 18:'sheep', 19:'cow',
}

ON_PLANE  = {0,1,2,3,5,6,7,16,17,18,19}   # expect a lidar return
OFF_PLANE = {9,11,12}                      # expect None — that is correct

CONF = {9: 0.20, 11: 0.25}                 # traffic light, stop sign
CONF_DEFAULT = 0.35
```

The `ON_PLANE`/`OFF_PLANE` split matters more than the filter. A `car` with
`range=None` is a **fusion anomaly worth counting**; a `traffic light` with
`range=None` is **expected**. Same null, opposite meaning — never alert on the
second. But grade the nulls — `insufficient` (1–4 beams), `ambiguous` (two
candidate clusters), `invalid_scan`, `stale`, `off_plane_expected` — different
failures with different fixes. Class membership is an expectation, not proof
of plane intersection: a low sedan may sit under the beam.

Filter classes **before** NMS.

### 3.4 Verification `[GATE]` `[MEASURE]`

- Detections correct on a road scene
- **GPU compute latency** via `trtexec --loadEngine` — expect ~3 ms
- **End-to-end latency** in Python including pre/post — this board's measured
  640² GPU-compute figure is 4.271 ms (`docs/performance/int8-tensorrt-engines.md`);
  the published SDG-Track end-to-end figure is ~8.3 ms (References). Measure your
  own at 384×640 rather than budgeting from either. The pre/post gap is the real
  slack.
- **Runtime parity** `[GATE]` `[MEASURE]` — the shipping path (bare-TRT engine +
  handwritten letterbox/decode/conf-thresholds/class-aware-NMS/coordinate
  restoration) must match the container reference on identical images: record
  per-class recall and box-coordinate deltas. **Declared 2026-12-13, before
  measuring:** reference = ultralytics predict on the FP32 ONNX in the
  container, same lossless frames; pass = ≥ 97 % of its detections at the
  §3.3 thresholds matched (same class, IoU ≥ 0.5) and matched box corners
  p95 ≤ 2 px. The ONNX val above covers the
  *shape change*; this gate covers *conversion and runtime parity*. Reused
  engines carry the Ultralytics metadata header — strip before bare-TRT load
  (deserialize fails with a `plan->header.magicTag` assertion otherwise).
  Follow `src/detection_server.py`'s SOURCE / single-inference-owner conventions
  **without** its import-time model load (`src/detection_server.py:17`) — the
  perception process must not instantiate an Ultralytics model.
- **RSS and system cost of the perception process** — measured 2026-09-10,
  steady-state after 100 inferences (`~/umwelt_rss.py`, ctypes libcudart,
  header-stripped production engines): INT8 378 MB RSS / **263 MB system
  cost**; FP16 400 MB / **209 MB**. Budget with the **system cost**
  (MemAvailable delta) — CUDA/NvMap allocations barely show in RSS on Tegra.
  This is the number Part 7 lives or dies on (0.5–0.7 GB is all that is
  available next to vLLM, Part 0).

---

## Part 4 — Fusion and tracking

**This is the core result. Parts 1–4 are a complete, publishable system with no
VLM at all.**

### 4.1 Order of operations

```
decode → filter_classes → nms → merge_riders → cluster → associate → range → unmatched
```

`merge_riders` **must** precede association, or the merged box's beams get
counted twice and a phantom unmatched cluster appears at that bearing.
Clustering **must** precede `range_for_box` (4.3): a percentile over
unclustered returns inside a box's angular span blends objects.

### 4.2 Rider merge `[AUTO]`

COCO labels a cyclist as two overlapping boxes — the vehicle and the person.
One physical object, one LiDAR bearing.

```python
def merge_riders(boxes):
    pairs = scored_person_vehicle_pairs(boxes)   # overlap + relative placement
    for p, v in deterministic_one_to_one(pairs): # best-first; each box used once
        v.cls_label = 'rider'
        p.suppressed = True                      # original boxes stay in the log
    return [b for b in boxes if not b.suppressed]
```

One-to-one, best-first with a deterministic tiebreak: under occlusion one
person can overlap two vehicles, and the naive nested loop would relabel both
(double counting). Keep component boxes and original classes in the log —
`rider` is a display/association label. Ambiguous pairs stay separate and
surface downstream as two detections over one cluster, resolved by range
ownership (4.3). Validate on riders, adjacent pedestrians, two bicycles, and
partial occlusion.

### 4.3 Range association `[AUTO]`

**Cluster first, associate, then range.** Five beams need not belong to one
object: a bare percentile over everything inside a box's angular span blends
surfaces — the 20th percentile of `[5,20,20,20,20]` is 17 m, representing
neither the stray at 5 m nor the car at 20 m, and `MIN_BEAMS=5` happily passes
it. Reuse the 1D gap clustering of 4.5, associate clusters to detections by
angular overlap + temporal consistency, and range only from the **accepted
cluster**.

```python
def range_for_box(box, sector):
    th_lo, th_hi = sorted((bearing_of_column(box.x1), bearing_of_column(box.x2)))
    span = (th_lo, th_hi)

    candidates = [c for c in sector_clusters if overlaps(c.bearing_span, span)]
    cluster = associate(candidates, box, tracks)      # 1:1, gated
    if cluster is None:
        return (RangeStatus.ambiguous, None)          # two plausible owners
    if cluster.n_beams < MIN_BEAMS:                   # MIN_BEAMS = 5, inside the
        return (RangeStatus.insufficient, cluster)    #   accepted cluster only
    return (RangeStatus.ok, percentile(cluster.ranges, 20))
```

`None` is a first-class result, not an error. On a planar LiDAR it usually
means the object is off the scan plane. **Ownership matters downstream**: only
an accepted association removes a cluster from the unmatched set (4.5).

20th percentile, not minimum — the minimum picks up any stray return between
sensor and object. Not mean — one background point through a gap ruins it.

### 4.4 Kinematics `[AUTO]`

A defined α-β filter, not a one-line gain (the old sketch updated the rate but
never the position state):

```python
def update_kinematics(track, z, t_new):
    dt = t_new - track.t_last                      # measured timestamps, never 1/10
    r_pred = track.range + track.range_rate * dt
    e = z - r_pred
    track.range = r_pred + ALPHA * e               # ALPHA  = 0.3 initial
    track.range_rate += BETA / dt * e              # BETA   = ALPHA²/(2−ALPHA) initial
    track.t_last = t_new
```

±20–30 mm accuracy → ~0.3 m/s single-sweep noise: the filter exists to bury
that. **Reset or withhold `range_rate`** after association discontinuities
(track switch, missed sweeps > N) — smoothing cannot repair identity switches.
Tracks carry gated 1:1 assignment, missed-update limits, and generation IDs.

Report `closing_time` — a **constant-range-rate extrapolation**, not a
collision prediction (radial closure does not establish intersecting
trajectories; crossing traffic closes radially and passes). Compute it only
for fresh, supported tracks with established closing motion (≥3 rate
updates); `unknown` for insufficient evidence, a separate `not_closing`
otherwise. The −0.5 m/s deadband is an **initial value to evaluate**, not a
validated threshold — at 0.4 m/s true closure it masks a real hazard; tune
gains and deadband against stationary noise (false triggers) and approach
onset (response delay), and report both error classes.

### 4.5 Unmatched clusters `[AUTO]`

```python
clusters  = cluster_sector(sector)          # gap-based, 1D (also feeds 4.3)
unmatched = [c for c in clusters if c.owner is None]   # ownership from 4.3's
                                                        # association, not mere
                                                        # angular overlap
```

On a street these are cones, barriers, parked scooters, debris, low walls —
precisely the long tail COCO does not cover. **This is where the value is.**

### 4.6 Verification `[GATE]` `[MEASURE]`

- Ranges for vehicles are stable and plausible (a car at 15 m should return
  ~40 beams at 0.167°)
- `MIN_BEAMS` rarely trips on vehicles
- Traffic lights consistently return `None` and never alert
- Record: mean beams per detection by class, `None` rate by class,
  full-pipeline latency

---

## Part 5 — Metric depth (optional, phase 2 — **future work**)

> **Off the critical path** (2026-09-10 review): treat everything in this part
> as future work, kept here for context. Nothing in Parts 1–4 or 6–7 depends
> on it, and the downstream "unlocks" below are hypotheses to evaluate, not
> commitments.

Only after Parts 1–4 are working and recorded.

Anchor a relative-depth model to LiDAR ground truth. The overlap row gives
HFOV / 0.167° measurements per frame — ~420 for a 70° webcam, ~490 for 82° —
roughly one range per 3 image columns. The HFOV comes from the calibrated `fx`
in Part 2; the 82° in the Part 6 prompt is a placeholder for the same number.

```python
# D = affine-ambiguous inverse depth from Depth Anything V2-S (TensorRT)
# v_lidar = image row where the scan plane projects
mask = valid_lidar & (conf > thresh)
A = np.stack([D[v_lidar, mask], np.ones(mask.sum())], axis=1)
y = 1.0 / ranges[mask]
a, b = huber_lstsq(A, y)              # RANSAC or Huber — glass and dynamic
                                      # objects produce outliers
metric_depth = 1.0 / (a * D + b)
```

Solve per frame, then temporally smooth `a, b`. They should be near-constant on
a fixed mount; large jumps are a failure signal. **Log the residual** — it is a
clean uncertainty channel for the VLM prompt.

### Known prior art

Global scale-shift alignment on sparse anchors is **established**, including
work on single-line depth (Relative-to-Metric distillation with a Line Depth
Prior). Current methods have moved to per-pixel or basis-decomposed scale
fields because two global parameters are not good enough.

Treat this as solid engineering, not a contribution. The contributions are
elsewhere: characterization on a low-cost planar sensor, the edge power/latency
envelope, and sensor-disagreement detection.

### Downstream unlocks

3D boxes, object heights, negative-obstacle detection from ground-plane fit,
and the **glass/mirror contradiction detector** — LiDAR reports 8 m (beam
passed through), monocular reports 1.5 m (sees the surface). The disagreement
is the signal, not a bug to average away.

---

## Part 6 — VLM client

### 6.1 Contract

**~6 s measured** for a ~105-token image answer (2026-09-10, Part 0: ~0.3 s prefill, ~19 tok/s decode, +~5 s on the first request after launch; the 13.8 s of 2026-09-01 was first request plus 150 tokens). The VLM is an
**asynchronous annotator**, never a loop component. Ask about *places and
objects*, not *this instant*. Attach answers to persistent track IDs; expire
after ~30 s.

```python
VLM_COOLDOWN = 15.0        # measured from DISPATCH, including failures — no retry storms

def maybe_query_vlm(frame, tracks, unmatched):
    if (now() - last_dispatch_t) < VLM_COOLDOWN:      # one worker, no backlog
        return
    if not worth_asking(tracks, unmatched):
        return
    last_dispatch_t = now()                           # reserve BEFORE spawning
    vlm_inflight = True
    snapshot = immutable(frame_id, capture_t, track_generations, tracks, unmatched)
    spawn_thread(vlm_worker, snapshot)

def worth_asking(tracks, unmatched):
    return any([
        any(t.cls in ON_PLANE and t.range_status in (INSUFFICIENT, AMBIGUOUS)
            for t in tracks),                         # covers 1–4 beams, not only 0
        persistent(unmatched, min_sweeps=2),          # confirmed, not a one-sweep ghost
        materially_changed(track_generations),
        depth_disagreement_detected(),                # Part 5 only
    ])
```

The snapshot is **immutable** (frame/event IDs, capture time, track
generations). Answers are stored against that observation; stable attributes
attach to a live track only if its generation is still valid — signal state
and hazard judgments remain capture-time observations, never live
annotations. Ordinary new detections do not burn the slot; deduplicate by
event and generation. Start at 2-sweep persistence and record the
missed-events vs delay tradeoff.

Never block perception on the VLM. Timeout 40 s, log errors, always clear
`vlm_inflight` in a `finally`. **After a timeout, admit the next request only
once the previous backend work has ended or cancellation is confirmed** — with
`--max-num-seqs 1` a timed-out request still occupies the server, and a new
request would queue behind it.

### 6.2 Token budget — measured

`usage.prompt_tokens` on 2026-09-10 (Part 0): **80–83 tokens for image + question
+ chat template** with the `longest_edge: 50176` preprocessor patch → an image
costs ~50 tokens, not the 500–600 the draft carried over from the pre-patch
WebUI note.

```
1024 total
-  ~50  image tokens (measured)
- 150   output (Max Tokens)
──────
  ~820  for all text  →  ~180 static + ~640 dynamic
```

~640 dynamic tokens is ~30 object rows at ~20 tokens — more than the model will
reason over well. Keep a **nearest-first cap of ~8–10 rows**: the budget is no
longer the constraint, attention is.

**Enforce the total, don't estimate it**: the rendered prompt (template + rows
+ image tokens) must fit `1024 − max_tokens` = **874** tokens at
`max_tokens=150`. Validate `prompt_tokens` after every static-block change
(Part 0: 80–83 with question included; the 3-token spread is portrait-vs-
landscape image grids, 48 vs 45 tokens) and trim rows deterministically —
the nearest-first cap is the trimmer.

Keep the system block short and stable for clarity; leave
`--enable-prefix-caching` on but **budget no speedup from it** — prefill
measured ~0.3 s at 80 prompt tokens, no measurable gain. No padding, no
tuning task, no gate on it. If a future static block grows to hundreds of
tokens, re-measure then.

### 6.3 Do not burn annotations into the image

The `preprocessor_config.json` patch sets `longest_edge: 50176` — a
**224×224-equivalent pixel budget**. A 640×384 frame is downscaled to roughly
290×174 before the model sees it. Range ticks and numeric labels become mush.

Put geometry in the **text prompt**. If any visual marking is used, thick
colored boxes only — no numbers, no thin lines, no small glyphs. Verify by
downscaling to 50k pixels and looking at it.

Resize client-side to the same budget before sending, to save transfer and
prefill.

### 6.4 Prompt shape

```
IMAGE 640x384, HFOV {from calibrated fx}°, bearing CCW-positive (image-right
negative), capture t={capture_t}s.

  car   id12 bbox[.59,.55,.84,.86] norm  14.2m  -3°   38 beams  closing 9.1s
  rider id07 bbox[.95,.49,1.00,.89] norm   8.4m +11°   12 beams  closing 1.2s
  truck id03 bbox[.17,.37,.45,.94] norm  19.8m -19°   44 beams  not closing

OFF-PLANE (detected, no return expected — above scan plane):
  light id21 bbox[.81,.10,.86,.25] norm  conf 0.31

UNMATCHED LIDAR (return, no detection): cluster -26°±1.2°, 6.1m, 9 beams

Q (one, bounded): is the unmatched cluster a hazard for id12? Answer with
visible / uncertain / unreadable plus one sentence.
```

Declare the coordinate contract in every prompt (dims, HFOV, bearing sign,
capture time, IDs); use normalized boxes and cluster spans, not raw pixels and
bare angles. Ask **one bounded question** and permit `visible / uncertain /
unreadable` — at the 50k-pixel budget the model sees roughly 290×174 pixels
(6.3), so fine judgments like a distant light's state may legitimately be
`unreadable`; that is a valid answer, not a failure. Ask about the unmatched
cluster and the off-plane objects. Do not ask about the
cars — those are already understood. Supplied geometry is measured input: the
model should trust it over the image when they disagree.

### 6.5 Chain-of-thought conflict `[GATE]`

The model card recommends **4096+ output tokens** to avoid truncating CoT. The
deployment runs at **150**. These conflict, and the failure is silent: the model
opens `<think>`, exhausts the budget, never emits `<answer>`, and
`--reasoning-parser qwen3` hands back an empty answer field.

Measured 2026-09-10 (Part 0): with `--reasoning-parser qwen3` and *no*
reasoning instruction, both 150-token image answers returned `reasoning_content`
empty and `finish_reason: stop` at 102–105 tokens — the model answered directly.
The truncation failure above appears only when the prompt asks for `<think>`.

**Primary mode — the measured one:** direct answer, no reasoning instruction,
no assistant prefill, `max_tokens=150`. `[GATE]`: non-empty answer in the
agreed compact format; count malformed / empty / length-truncated responses
per session.

The drafted "Budgeted" CoT mode is **arithmetically impossible** in this
deployment: 800 output + 180 static + 50 image = 1030 > 1024 before any
dynamic rows (vLLM rejects the request), and 800 tokens at ~19 tok/s ≈ 42 s
exceeds the 40 s timeout. The card's 4096+ recommendation is structurally
incompatible with `--max-model-len 1024` — record that incompatibility as the
finding. Extended reasoning is a separate experiment that must first raise the
context budget (a deployment change, not a prompt change); out of scope unless
Part 7 finds headroom.

### 6.6 Value test `[MEASURE]`

Deployment success is not annotation quality. On a fixed labeled replay, run
image-only vs image-plus-geometry prompts (same frames, same questions,
including negative and unreadable cases) and compare against ground truth.
Report the delta — it is the only measurement that says whether the VLM earns
its 0.5–0.7 GB.

---

## Part 7 — Co-residency test

**This measurement is the point of the project — and Part 0 already took most
of it.**

`docs/cosmos-reason2-vllm.md` states: *8 GB leaves no headroom for ROS 2 or a
second stack while serving.* That gate was measured against **PyTorch-bearing
containers** (~2–3 GB resident each). This stack is deliberately not that — but
the 2026-09-10 measurement says the constraint is vLLM's own size, not the
neighbour's.

### Budget — measured, not derived

```
 7607 MB  total (7.43 GiB)
-6435 MB  used with vLLM serving idle at 1024/0.58 (container 5.92 GiB: 0.58×total
          for weights 2.91 + KV + activations, plus host process, CUDA ctx, torch)
─────────
  711 MB  available idle · 544 MB after a request (activations move ~170 MB)
  650 MB  is what the headless OS alone uses (baseline)
```

The draft's "~3.2 GiB unaccounted, perception 0.8–1.5 GiB" does not exist. A
bare-TensorRT perception process costs **209–263 MB of system memory**
(measured 2026-09-10, steady-state, `~/umwelt_rss.py`: INT8 263 MB, FP16
209 MB — the MemAvailable delta, not RSS, because CUDA/NvMap allocations
barely show in RSS on Tegra) — it fits *numerically* with little margin; any
overshoot goes to the 16 GB swapfile and latency turns erratic. The
2026-09-01 known-good 1024/0.55 did not start on 2026-09-10 (0.08 GiB KV);
1024/0.58 is the **observed-working configuration**, not a proven minimum —
the same flags drift by ~±0.1 GiB run to run (Part 0; a rerun the same
evening failed the launcher gate at 6402 MB available after fwupd
D-Bus-activated at 179 MB).

### Procedure `[MEASURE]`

1. **vLLM first**, via `~/launch_vllm.sh`. On Orin, vLLM sizes its budget from
   *total* memory and reads free memory system-wide (psutil available): a
   perception process started earlier does **not** shrink the computed KV pool
   — it is in the baseline — but it eats the real headroom and fails admission
   (the launcher's ≥6500 MB gate, `agent/launch_vllm.sh`, exits 2 first; a
   2026-09-10 rerun failed that gate at 6402 MB with nothing but a
   D-Bus-activated fwupd running).
   Consequence: a VLM restart while perception runs needs its own sequence —
   stop perception → relaunch vLLM → restart perception — the gate will not
   pass otherwise. Record the `Available KV cache memory` log line and `free -m`.
2. **Then perception.** Record its RSS and `free -m` again. If `available`
   drops under ~200 MB idle, stop: that is the result.
3. **Screen 30 min, then soak ≥2 h.** 30 min buys only ~120 VLM dispatches at
   the 15 s cooldown — enough to check admission and gross drift, nothing
   more. The soak covers maximum production prompts, continuous recording,
   dense scenes, idle→active transitions, and one VLM restart via the full
   sequence above; repeat process launches to measure admission variability
   (Part 0 drift). Record minimum available memory, per-component and combined
   peaks, swap-in/out (`vmstat 5` si/so), clocks/thermal, VLM latency
   distribution, dropped sweeps. Predeclare memory/freshness limits; stop on
   OOM, sustained paging stalls, or a breached limit. Stop/remove every
   experiment container and record the cleanup.
4. Record: peak memory, swap activity (`free -m` swap used, `vmstat 5` si/so),
   VLM latency drift, dropped sweeps.

If the launcher gate ever needs relaxing for an experiment, add a
`VLLM_MIN_AVAIL_MB` override to `agent/launch_vllm.sh` (`[CONFIRM]`, default
unchanged) and log its use as a deviation — never edit the 6500 in place.

Safety net: the 16 GB `/ssd` swapfile plus zram (20 GB swap total, 0 used idle).
A modest overcommit lands in swap rather than a hard OOM — but log if it does,
because latency will go erratic.

### Fallbacks, in order

1. **Pin the KV pool — `VLLM_KV_CACHE_BYTES`** (passes vLLM 0.14's
   `--kv-cache-memory-bytes`; verified in the pinned container,
   `config/cache.py:143`). The pool is set directly instead of derived from
   free memory — which is where the run-to-run drift lives. A 1024-token
   window × 1 sequence needs 0.11 GiB (Part 0), so ~160 MiB is the sane pin
   (the 0.58 pool held 0.38 GiB / 3,568 tokens). **Caveats from the same
   source**: the profiling pass still runs, and admission still checks
   `free ≥ util × total` (keep util ≤ 0.60) — the pool is pinned, the launch
   is not guaranteed. `[MEASURE]` post-launch `free -m`; do not budget the
   freed ~0.2 GiB until it shows up.
2. `[CONFIRM]` **Mask fwupd** — 179 MB RSS, D-Bus-activated at 18:37 on
   2026-09-10 (its activation is what pushed the launcher gate under 6500
   that evening). Needs the owner's sudo; measure admission and runtime
   margin before/after.
3. INT8 detector engine — **measured not to be a memory lever** (2026-09-10:
   263 MB system cost vs FP16's 209 MB on the production engines; latency
   3.30 vs 4.20 ms — its value is compute, not headroom). Non-square INT8
   calibration needs ultralytics ≥ 8.4.31 (PR #24028); the container has
   8.3.225 — and ≥8.4 moved the export API to `quantize=8` and added a
   calibration `split=` arg. Or build from a calibration cache the lean way
   (`lean_build.py`).
4. llama.cpp instead of vLLM — ~38 tok/s, Q4_K_M, port 8080, same
   OpenAI-compatible API, materially less memory — but a **separately
   validated** backend: image-input, prompt-format, output-quality, memory and
   latency gates before trusting it as a drop-in. Only one server can hold the
   GPU at a time.
5. Split across two boards, or move to Orin NX 16GB — a separate project
   decision, not a fallback step.

**A negative result is publishable.** "Physical-AI VLM + planar LiDAR + detector
does not co-reside on 8 GB, here are the exact numbers and here is what does
fit" is useful to everyone attempting this. Report it either way.

---

## Part 8 — Passenger view (MJPEG tap)

See the stack live from the passenger seat **without loading a UI on the
Jetson**. Same split as the VLM runbook (§ topology): Jetson = headless
producer, PC = browser. The pattern is the repo's own — one loop, N viewers,
flat cost (FIELD_NOTES #15, `src/detection_server.py`); copy the pattern, not
the Flask.

```
perception process (one process, ~290 MB)
│  reader ──► perception loop (10 Hz) ──► logger (always)
│                        │
│                        └──► viewer tap: draw 1 annotated JPEG/sweep,
│                             publish latest bytes (condition variable),
│                             stdlib http.server MJPEG ── :5000 ──► PC browser
│                             (~600 KB/s at 10 Hz)
└── vLLM :8010 (already serving; the tap never touches it)
```

### 8.1 The tap `[AUTO]`

- Lives **inside** the perception process as a thread: cv2 draw (boxes +
  class + conf, fused range/beams/closing time, OFF_PLANE marks, unmatched
  clusters as bearing arrows, §2.3 tick strip, polar mini-map) + VLM answer
  with its age + a telemetry strip (sweep rate, CRC failures, dropped sweeps,
  replaced sectors, available MB, VLM latency). Drawing is µs; one
  `cv2.imencode` per sweep is ms — no NVENC needed (FIELD_NOTES #9).
- **stdlib only** (`http.server` + multipart) — ~10 MB, no Flask import. The
  renderer is the §1.6/§2.3 verification instrument with a socket on it; one
  renderer serves the drive and the gates.

### 8.2 Measurement purity `[GATE]`

- `VIEWER` env var, **default off**; the thread starts only when enabled.
  Part 7 soaks run with it OFF — or explicitly ON with its overhead recorded
  in the report. It is a variable, never an accident.
- **Demo drives vs measurement drives.** Manual VLM traffic (Live VLM WebUI
  pointed at `:8010`, or curl) is fine on demo drives and **forbidden on
  measurement drives** — `--max-num-seqs 1` means a manual request queues
  ahead of the pipeline's event-triggered ones and pollutes the latency
  record.

### 8.3 The car link

USB-C device-mode: the Jetson is always at **`192.168.55.1`** over a plain
data cable — no hotspot, no DHCP surprises, no `jetson.sh find`. Browser opens
`http://192.168.55.1:5000`. Phone-hotspot Wi-Fi works as a fallback but
changes the subnet per phone. Binding `:5000` (the repo's existing Flask port
— do not run both at once) is a one-time `[CONFIRM]` per `agent/AGENTS.md`
(opening network ports is ask-first).

### 8.4 Replay rides free

The renderer draws from the live source **or a log directory** (`lidar_raw.bin`
+ `frames/` + `frames.csv`, §1.4) through the same `SOURCE` switch the rest of
the pipeline uses — so the exact drive you eyeballed replays on the PC later,
same picture, no Jetson involved.

---

## Operating envelope

State these limits in any writeup. They are not defects; they define validity.

| Limit | Value | Consequence |
|---|---|---|
| Max range | 25 m on 80 %-reflective white; **10 m on 4 % black** (datasheet §4.1) | At 50 km/h: 1.8 s lookahead on white — equals stopping distance, zero margin; **0.7 s on dark targets** — a dark vehicle at night is inside half the stopping distance at first return |
| Scan plane | single, ~0.45 m | Blind to overhangs, stairs, ledges, tabletop-height objects |
| Glass / mirrors | beam passes or reflects | Phantom free space — whether the VLM catches it is an **evaluation hypothesis** (6.6), not an assumed capability |
| Suspension pitch | 2° → 0.87 m at 25 m | Plane intermittently hits pavement or lifts above bumper height |
| Sunlight | 60 klux ambient-light immunity (datasheet §4.1, verified 2026-09-10) vs 100k+ lux direct sun | Degraded range and dropout in bright conditions |
| Ingress | IP5X — dust only, **no water rating claimed** (datasheet §4.1) | Road spray and grime on the optical window are outside spec; expect wipe-downs |
| Ambient | −10…50 °C operating (datasheet §4.1) | A dashboard or enclosure in direct sun can exceed 50 °C — log thermals in the Part 7 soak |
| VLM latency | ~6 s per ~100-token answer, up to ~14 s first request / 150 tokens (Part 0) | Cannot participate in any control decision |

**Valid:** ≤30 km/h, parking lots, campus and residential roads, controlled test
areas, daytime with sun behind. Passive logging and offline analysis.

**Not valid:** any control authority on a public road. Human driving throughout.

The residual ambiguity worth naming: without ego-motion, "closing on a stopped
car" and "stopped car reversing toward me" produce identical radial closing
time — and a **single** VLM frame does not resolve it either; only a temporal
sequence can. Log it as a limitation; do not delegate it. Radial closure also
does not establish intersecting trajectories — crossing traffic closes radially
and still passes.

---

## Build order

```
[x] 0. Machine state + vLLM envelope measured       ← 2026-09-10, Part 0
[x] 1. UART parse + raw chunk logging + polar plot   ← 2026-12-13, Part 1 (umwelt/lidar.py)
[x] 2. Temporal pairing + intrinsics + yaw_offset (pole trick) ← 2026-12-13, Part 2 (umwelt/camera.py, umwelt/calib.py)
[x] 3. yolo11n engine @ 384,640 + runtime parity gate  ← 2026-12-13, Part 3 (umwelt/detector.py)
[x] 3.5 Co-residency screen (vLLM@0.58 + bare-TRT, 10 min) ← 2026-12-14: co-resident, min 198 MB available (umwelt/coresidency.sh)
[~] 4. cluster → associate → range → track → closing time ← built + indoor-tested 2026-12-14; road gates PENDING (owner)
[ ] 5. (future work — Part 5 note)
[~] 6. VLM client, async, unresolved events only + value test ← client built + run live 2026-12-14 (umwelt/live.py); value test PENDING
[ ] 7. Co-residency: 30-min screen + ≥2 h soak       ← the measurement
[~] 8. Passenger view tap (VIEWER=1, MJPEG :5000)    ← built, LAN demo 2026-12-14; car link + overhead PENDING
```

The 3.5 screen is nearly free — Part 3's RSS measurement plus one launch — and
it kills the project's premise cheaply if co-residency is impossible, before
Parts 4–6 are built.

Steps 1–4 stand alone as a complete system. Step 7 is a result whichever way it
lands.

---

## Agent completion report

```
[x] JetPack version, TensorRT version      6.2.2 / L4T R36.5.2 / TRT 10.3.0.30 (2026-09-10)
[x] Power mode = MAXN_SUPER                 jetson_clocks.service active (2026-09-10)
[x] Part 0: free -m with vLLM idle          711 MB available at 1024/0.58; 0.55 refused (2026-09-10)
[x] Part 0: image prompt_tokens (50176 px)  80–83 incl. question + template → ~50 image tokens (2026-09-10)
[x] Part 0: VLM latency                     ~5.8 s / ~105 tokens (~19 tok/s), +~5 s first-request warm-up (2026-09-10)
[x] Part 0: adapter chip (lsusb)            CP2102 10c4:ea60, cp210x driver (2026-12-13)
[x] Part 0: camera model, fx                EMEET SmartCam C960 4K, MJPG 640×360 (full FOV); fx 562.03 px, hfov 59.3° (2026-12-13)
[x] Part 1: sector trigger rate            9.95 Hz  (= rotor 3581 °/s ÷ 360; 597 sectors/60 s, 0 empty; person moving in FOV) (2026-12-13)
[x] Part 1: sector interval p95/p99/max    101.07 / 101.11 / 101.71 ms (p50 100.79) (2026-12-13)
[x] Part 1: CRC failure rate               0 %      (0 / 107989; 14 B discarded at startup; packet Δt 0.556 ms; 0 writer drops) (2026-12-13)
[x] Part 1: scan direction verified        pass     (room photo vs polar plot: near right wall, person on the left, doorway right of centre) (2026-12-13)
[x] Part 2: fx, cx, YAW_OFFSET             562.03 / 305.28 px / +7.86° (sign gate slope +0.98; RMS 0.139 px, 52 views, 37/48 cells) (2026-12-13)
[x] Part 2: projection residual med/p95    see notes (tolerance p95 ≤ 1.0° ≈ 10 px, declared first). Automatic edge score 4.95 / 21.3 px FAIL;
                                           owner accepted the visual check 2026-12-13 (LiDAR edges on object sides in all 6 independent spots)
[x] Part 2: pairing skew median/p95        16.6 / 31.0 ms (max 34.0; limit 50; 0 unsynchronized of 295; 15 fps, 0 gaps) (2026-12-13)
[x] Part 3: engine built via trtexec       yes (FP16, workspace:512M; header-free) (2026-12-13)
[x] Part 3: mAP50-95, 384×640 vs 640²      0.362 vs 0.390, Δ −2.8 pt (declared ≤ 3.0; same runtime + pycocotools) (2026-12-13)
[x] Part 3: GPU compute latency            2.95 ms   (trtexec --loadEngine median; p99 2.96) (2026-12-13)
[x] Part 3: end-to-end latency             6.77 / 7.06 ms p50/p95 (pre 1.34 + infer 3.88 + post 1.50; JPEG decode excluded) (2026-12-13)
[x] Part 3: runtime parity vs reference    pass: recall 99.9 % (1977/1979, both misses near threshold); box corners p95 0.41 px, max 9.4 (2026-12-13)
[ ] Part 4: mean beams/detection by class  PENDING road session (owner, 2026-12-14); indoor person 74–177
[ ] Part 4: None-rate, ON_PLANE classes    PENDING road session; indoor person 0.8–10 %
[ ] Part 4: None-rate, OFF_PLANE classes   PENDING road session (none indoors)
[ ] Part 4: track switches / generation    PENDING road session; walk test 4 tracks, 7 reinits / 100 s
[ ] Part 4: closing-time false triggers    walk test 0 standing; delay ~1.9 s at 0.6 m/s — road PENDING
[x] Part 4: full pipeline latency          8.2 / 8.5 ms p50/p95 (detect 7.05 + fuse 1.14; JPEG decode 1.7 extra) (2026-12-14)
[~] Part 6: answers valid/abstained/trunc  room demos only: 42/42 finish=stop, 0 empty, 0 errors (2026-12-14); road PENDING
[ ] Part 6: value test (img-only vs +geom) Δ___
[ ] Part 6: CoT direct-answer mode         latency ___ / accuracy ___
[ ] Part 7: perception system cost         ___ MB (209 FP16 / 263 INT8 measured 2026-09-10)
[ ] Part 7: peak combined memory           ___ GiB
[ ] Part 7: swap activity observed         yes / no
[ ] Part 7: VERDICT — co-resident on 8 GB  yes / no
[ ] Part 8: viewer overhead (RSS + per-sweep cost) ___ MB / ___ ms
[ ] Any deviation from Settled decisions   none through 3.5; launcher gate lowered to 6400 MB for the screen (logged, below)
```

Part 1 implementation notes (2026-12-13; recording
`/ssd/umwelt/lidar/20261213-203313-cap60/`, numbers in its `stats.json`):

- No udev rule: the stable `/dev/serial/by-id/` path replaces `/dev/ldlidar`.
- Raw log rate is **~128 KB/s, not ~100** (~460 MB/h): the CP2102 delivers
  ~3600 chunks/s of ~23.5 B, each with a 12-byte record header. Format kept.
- The §1.5 360° safety ring is not built yet: nothing reads it before Part 4.
- The capture tool reads in its main loop; the reader thread arrives with the
  perception process, which is its first concurrent consumer.
- Any bytes skipped between CRC-valid packets count as a resync: the sector in
  progress is discarded, like the first sector after startup.
- Scene-independence of the cadence: no empty sector occurred indoors (0 of
  597). The empty-sector path is covered by `umwelt/test_lidar.py` only.
- A return at ~4 cm, bearing ~−110° (rear right), appears in every revolution:
  something touches the housing (cable or mount).

Part 2 implementation notes (2026-12-13; calibration files
`/ssd/umwelt/rig/intrinsics.json`, `/ssd/umwelt/rig/extrinsic.json`):

- **Capture is raw V4L2** (`umwelt/camera.py`: ioctls + mmap, stdlib only),
  not OpenCV: OpenCV opens YUYV, which never delivers a frame here, and every
  tool (OpenCV, ffmpeg, v4l2-ctl) hit a ~50 % first-frame stall at stream
  start. The original 8 fixed retries could all stall. See
  [issue #4](https://github.com/osnava/umwelt/issues/4) for the December 17
  follow-up. Capture now probes for a first buffer for 150 ms after
  STREAMON, closes silent streams and staggers retries by 1–100 ms.
  Stop after 36 attempts or a 24 s budget (driver calls may overrun).
  Discard 5 settling frames after the probe. Kernel timestamps are
  monotonic and logged beside host receipt time (receipt − kernel ≈ 4.0 ms).
- **Exposure cannot be locked** on this camera (manual auto_exposure is
  accepted but not honoured); AE frame rate runs 15–21 fps. Focus is locked
  at `focus_absolute=500` (far end), zoom 100: these reset on replug/reboot.
  Anti-flicker is set to 50 Hz — the owner has not confirmed the mains
  frequency.
- **Intrinsics** from a checkerboard shown on the laptop screen (no printer;
  19.33 mm squares), two recordings merged; `k3` fixed at 0 (k2 and k3
  cancelled each other); `cx` moved 305–327 px between solutions — the yaw
  fit absorbs it.
- **Yaw fit used a bottle on a stand**, not a pole: placements found by
  background subtraction in both sensors (LiDAR cluster median bearing vs the
  image's topmost changed blob), one 8 s recording per spot. 8 spots,
  +29°..−18°, 0.88–2.78 m: fit-half yaw 7.57°, withheld half |residual|
  median/max 0.70 / 0.96°; final yaw from all 8, leave-one-out median/max
  0.36 / 0.80°. A lateral offset fits at 1.3 cm and does not improve the
  leave-one-out residuals: **no lateral term**.
- **§2.3, recorded as measured.** Tolerance declared before measuring (above).
  (a) Fresh 20 s scene, LiDAR depth edges vs image edges: p95 0.23° — but
  every edge was the same door frame at ~1.4 m. (b) The same matcher over the
  yaw-spot recordings: p95 3.0° FAIL — it locked onto wardrobe wood grain and
  stand edges. (c) Independent redo, 6 high-contrast spots (white bottle on the
  dark wardrobe, dark book on the light door), scored with the fixed yaw
  7.86°, both side edges: 12 edges, median 0.51°, p95 2.18°, max 2.26° FAIL;
  10 of 12 within 0.95°. The two misses are where the overlay shows the
  image-side edge finder off the object (inside the bottle at spot 1, off the
  book at spot 4) while the LiDAR edges sit on the object's sides. **Owner
  decision 2026-12-13: accept the visual check.** The automatic §2.3 score is
  not a pass; a gradient-based image edge finder would make it one honestly.
  Overlays: `/ssd/umwelt/rec/20261213-verify20/verify*/`,
  `/ssd/umwelt/rec/20261213-edgespots/edge_check.json`.
- Camera lens centre sits ~5 cm above the LiDAR scan plane (owner, by ruler,
  2026-12-13). Not used for bearings; with a level camera the plane falls at
  image row ≈ cy + fy·0.05/r (≈203 px at 1 m, ≈182 px at 4 m).
- Open for the owner: mains frequency.

Part 3 implementation notes (2026-12-13; artifacts in `/ssd/umwelt/det/`):

- Detector files live in `/ssd/umwelt/det/` (the plan said `/ssd/umwelt/`):
  `yolo11n-384x640.{pt,onnx}`, `yolo11n-fp16-384x640.engine`, build and
  load logs. The ONNX output is `1×84×5040`.
- **trtexec reads `workspace:512MiB` as 512 bytes**; the build fails with
  "insufficient workspace" on the attention block. `512M` builds (§3.2 fixed).
- **Accuracy gate run through the shipping runtime**, not container val
  (8.3.225 cannot val a fixed non-square ONNX). The 640² production engine
  scores 0.3895 here against ultralytics' own 0.391, so the scorer offset is
  0.15 pt. The drop is mostly in small objects (0.194 → 0.160) — COCO's 4:3
  frames are scored at 0.8× in this shape; the camera's 640×360 is not
  scaled. Pass by 0.2 pt of the declared 3.0.
- **Parity reference** is ultralytics predict on the FP32 ONNX (onnxruntime
  CUDA) in the container, on 200 lossless frames from `/ssd/ny_streets.mp4`
  (640×360, a Manhattan street). 33 of our 2010 boxes have no reference
  match: same near-threshold effect, the other way. Conf delta p95 0.01.
- **Road scene**: detections checked by eye on the annotated frames
  (`/ssd/umwelt/det/road/ann/`): taxis, cars, vans (as truck), pedestrians,
  traffic lights; boxes on the objects.
- **System cost of the detector process: 271 MB** (MemAvailable delta,
  engine + context + 200 frames of real pre/post; cv2 and numpy imported
  before the baseline), RSS 593 MB including the 200 held frames. The
  2026-09-10 figure (209 MB) was the 640² engine on zeros with no pre/post.
  Part 7 budgets with 271.
- Inference runs on the default CUDA stream (TensorRT warns it adds
  syncs). Infer is 3.88 ms against 2.95 GPU compute: copies plus syncs. Not
  worth a stream until a budget needs the ~1 ms.
- Class filter, per-class thresholds and class-aware NMS (OpenCV
  `NMSBoxesBatched`, IoU 0.7) are in `decode()`; the unit tests run on the
  Jetson (`python3 -m pytest umwelt`: the PC has no cv2).
- pycocotools exists only inside the throwaway scoring container
  (`pip install` from a wheel there); nothing was installed on the host.

Build-order 3.5 screen notes (2026-12-14; logs `/ssd/umwelt/cores/20261214-screen10/`):

- **Result: co-resident for 10 min, inside every declared limit, with
  ~200 MB of margin.** vLLM 1024/0.58 first (KV 0.43 GiB, 3,984 tokens;
  container 5.96 GiB; 583 MB available idle), then the detector at 10 Hz on
  `/ssd/ny_streets.mp4`, a VLM request every 15 s.
- Memory: 376 MB available once the detector was up (stop line 200);
  **minimum 198 MB** over the run, 469 MB at the end; swap used peaked at
  226 MB (abort line 256). The swap-out happened at vLLM load and detector
  start (~33 MB/s for a few seconds); afterwards paging was a trickle
  (single-digit KB/s in, a few bursts out ≤ 1.7 MB/s). After stop: 6418 MB
  available, 73 MB left in swap, no containers.
- Detector: 5958 frames, 2 late (both in the first window: start-up, one
  214 ms frame); per-window p50 7.2 ms, worst p95 10.3 ms (solo: 7.1 ms).
- VLM: 39 requests, 0 errors, all `finish: stop`, 82 prompt tokens, ≤ 106
  completion tokens; latency p50 4.0 s, p95 5.6 s, max 9.4 s (the first,
  warm-up). Answers describe the road frames correctly.
- **Deviations, owner-approved:** fwupd, snapd (+socket) and packagekit
  stopped by the owner (not masked: back at reboot), which still left 6489 MB
  at the launcher's check; the gate was lowered to 6400 for this run with the
  new `VLLM_MIN_AVAIL_MB` (default unchanged, the launcher prints
  `DEVIATION`). The launch itself measured 6494 MB.
- Not covered (Part 7): LiDAR + camera capture in the same process, the 30-min
  screen and the ≥ 2 h soak, a VLM restart, thermals. 200 MB is the margin
  Parts 4–6 have to live inside.

Part 4 implementation notes, interim (2026-12-14; `umwelt/fusion.py`, replays
under `/ssd/umwelt/fusion/`). **Not complete: the vehicle gates need a road
recording, and the camera moved on the LiDAR (below), so Part 2 must be redone
first.**

- Pipeline as §4.1, replayed over camera.py recordings (`fusion.py run`):
  merge riders → gap clusters (1° hole or 0.3 m + 5 % range step) → 1:1
  association → 20th-percentile range from the owned cluster only → α-β
  tracks (α 0.3, β = α²/(2−α), measured Δt) → closing time → unmatched
  clusters. Every threshold is a named knob at the top of the file.
- Two rules the indoor replays forced. (1) A cluster wider than the box but
  covering it (≥ 80 %) is a candidate too, ranged from its returns inside the
  box only: otherwise parked cars bumper to bumper (one long cluster) would all
  read `no_return`. (2) Tracks match by bearing-span overlap (IoU ≥ 0.3) as
  well as by centre (≤ 4°): a close person's box spans 40° and its centre
  wanders more than any fixed gate.
- Null grades as built: `ok`, `insufficient` (owned cluster < 5 beams),
  `ambiguous` (two similar candidates and no track to decide, or the cluster
  already owned — duplicate boxes), `no_return` (nothing at that bearing:
  the fusion anomaly for ON_PLANE classes), `off_plane_expected`. `stale` /
  `invalid_scan` belong to the live loop, which is not built: replay drops
  unpaired sweeps (0 here).
- Indoor replay, person only (2381 sweeps of the Part 2 recordings): 90 %
  `ok`, mean 177 beams at 0.5–1 m; the rest `ambiguous` — a duplicate person
  box the detector emits at IoU < 0.7, or the scan plane splitting body,
  laptop and chair into clusters at < 1 m. 0 closing reports.
- **Walk test** (`/ssd/umwelt/rec/20261214-walk`, 100 s, owner walking toward
  and away from the rig three times, then across): with the Part 2 yaw the
  boxes sat ~16° left of the person's LiDAR cluster (median −15.96° over 248
  sweeps, p10–p90 −18.2…−14.4°) — **the camera turned on the LiDAR when the
  rig was moved**, and the boxes ranged the wardrobe behind. Replayed with a
  provisional yaw (−8.10°, `/ssd/umwelt/rig-provisional-20261214-walk/`,
  walk-test only, not a calibration): 99 % → 91 % `ok`, 4 tracks.
  - Stationary noise: range flat to ±5 mm, rate within ±0.03 m/s while
    standing — 0 false closing reports.
  - Approaches were slow: ~0.13, ~0.4 and ~0.6 m/s peak. Only the third
    crossed the −0.5 m/s deadband: `closing` for 8 sweeps, 3.3 → 2.5 s, first
    report ~1.9 s after the range began to fall (deadband plus the filter's
    ramp). The first two were correctly `not_closing` *by the deadband* — the
    §4.4 warning in practice: walking-speed closure sits under it. Stationary
    noise is ~15× below the deadband, so there is room to lower it; tune on
    road data, where the closure rates that matter live.
  - Crossing at ~1.3–2 m produced a radial rate of −0.42 m/s (the range does
    fall while crossing): under the deadband here, but crossing traffic
    closes radially, as §4.4 says.
  - Under ~0.8 m the plane splits the legs: `ambiguous` and generation
    bumps while standing close.
- **Deviation from §2.2 (owner, 2026-12-14): YAW_OFFSET is refit per session
  from the scene**, because the camera cannot be fixed rigidly to the LiDAR and the
  bottle procedure is too slow to repeat. `fusion.py selfcal` (wrapper
  `umwelt/selfcal.sh`: 60 s recording while someone walks across 1.5–4 m in
  front): on-plane boxes vs LiDAR *foreground* clusters (the §2.2 background
  model; walls match any yaw) → coarse span-IoU grid search → median
  box/cluster centre offset. Refuses under 200 pairs. Intrinsics stay Part 2's.
  Checked against the one independent reference, the bottle yaw +7.86°: the
  Part 2 checkerboard recording gives +7.33° (0.53° off, 1090 pairs; inside
  the 1.0° tolerance, but one reference only). Walk test −8.13° (504 pairs),
  and its replay matches the hand estimate exactly (870 ok, 8 closing). Refused
  correctly: 63 pairs (fit −31°, wrong) and 37 pairs. The offset IQR is wide
  (±1.5–4°): single boxes are noisy, the median over hundreds is not. A road
  check (cars at 5–20 m: box ≈ object width) is still owed.
- **Next, `[HUMAN]`**: `selfcal.sh` at the start of each session, then a road
  session (vehicles at 5–20 m) for the §4.6 gates.

Live stack, room demos (2026-12-14; `umwelt/live.py` + `live.sh`, out under
`/ssd/umwelt/live/`). **Built ahead of the order at the owner's request, for a
demo; not a Part 6/7/8 result.**

- One process at the sector cadence: LiDAR reader → §1.5 trigger → frame
  nearest the sweep's mid-time (≤ 50 ms) → detector → §4 fusion/tracks →
  `fusion.jsonl`; the raw recording is logged alongside, so every live run
  replays. VLM client per §6.1 (one worker, cooldown from dispatch, snapshot,
  40 s timeout, drain `/metrics` after a timeout), §6.4 prompt, 50k-pixel
  image. View per §8.1: camera + boxes/ranges/tracks, CLOSING banner,
  top-down LiDAR map, VLM answer + age, telemetry; `--video` → `view.mp4`,
  `VIEWER=1` → MJPEG :5000 (owner approved the port for the demo).
- Memory: after a reboot with fwupd, snapd, packagekit and **jtop** stopped,
  6534 MB available before vLLM (the 6500 gate passed unmodified); before the
  reboot it had drifted to 6355 with nothing visible holding the difference.
  Live + vLLM: min 277 / 270 MB available over two 3-min runs, 0 aborts.
- Take 1 (§6.1 events + demo periodic, 15 s): 1791 sweeps, 0 replaced,
  0 unsynchronized, detect+fuse 8.6 / 10.7 ms p50/p95; 12 VLM requests,
  0 failures, 1.8 s p50. The §6.1 events dominated — new unmatched clusters
  appear constantly indoors (furniture, the moving person) — and the bounded
  answer format gave "Uncertain" on 11/12.
- Take 2 (demo mode `--vlm-periodic --vlm-cooldown 6`: always the nearest
  person; supplied x/y from the LiDAR row; free two-sentence answer):
  1790 sweeps, 0 replaced/unsynchronized, detect+fuse 10.4 / 12.9 ms; 30
  requests, 0 failures, 4.0 / 5.7 / 9.7 s p50/p95/max. Activity descriptions
  were specific and mostly right (drinking from a bottle, holding a phone or a
  book, sitting vs standing). **The numbers were not**: the model restated
  the supplied distance correctly in roughly a third of answers and often
  substituted ~1.4 m; it copied x/y better but flipped a sign once. That is
  §6.4's rule demonstrated — geometry comes from the LiDAR and is drawn from
  the LiDAR; the VLM's restatement of it is never a source.
- Demo question changed after Take 2 (Alpamayo track, step 1; README *From
  Alpamayo to Umwelt*): the nearest person's last `HIST_S` = 4 s of LiDAR
  track goes in as text, one sample per second plus the net motion in words,
  and the model answers NOW / WHY / NEXT (next = toward / away / left /
  right / staying in 2 s, or uncertain). It no longer restates distance or
  x/y. Several *images* per question are out: `--limit-mm-per-prompt
  '{"image":1}'` is a settled deployment flag, and tiling frames into one
  50k-pixel image would leave each ~145×80 px (§6.3) — the measured path is
  the history instead. Event mode (§6.1/§6.4) is unchanged. Not yet run
  live on the rig.
- Replay of that question (2026-12-14, `umwelt/replay_vlm.py` over Takes 1
  and 2, vLLM alone — launcher gate lowered to 6400 MB as a logged
  DEVIATION, 6650 MB were available at launch; out under
  `/ssd/umwelt/replay/`): 45 questions every 6 s, NEXT scored against the
  same track's LiDAR position 2 s later (< 0.3 m of motion = staying, else
  the larger of radial and lateral change).
  - **v1 prompt** ("answer in three short lines", the labels inline):
    **fails the §6.5 gate** — 18/45 `finish=length` at 150 tokens, 6/45 in
    format; the model opens with "Based on the provided data…" preambles.
  - **v2 prompt** (a literal three-line template, ≤ 10 words per line, NEXT
    one word): **passes** — 45/45 `finish=stop`, 45/45 in format,
    `prompt_tokens` ≤ 500 (cap 874), ≤ 74 completion tokens, ≤ 4.4 s.
  - **NEXT has no skill yet.** Right 16/45, all of them "staying" (16/25 of
    the still cases); **0/20 on the moving cases**, with history (0/12) or
    without (0/8). It says "toward" for people who go left or away, and 8
    answers used words the scorer does not read ("remain", "continue" — 6
    of them still-like). Ground truth here is 25/45 staying, so "always
    staying" would score 25/45. The activity lines (NOW) stay specific, as
    in Take 2. Reading: a 2B model given a 4-second path does not
    extrapolate it; the path is better used by code, which is step 2's
    shape (the model explains, the LiDAR predicts).
- Fixed on the way: the §2.3 tick strip called `applyColorMap` per beam
  (110 ms per frame → pixel writes from a LUT); the loop now waits out the
  camera's ~1-in-3 failed stream start before pairing.

State plainly which `[HUMAN]` steps remain outstanding. Do not report the build
complete while Part 2 calibration is unverified — every downstream number
depends on it.

---

## References

Consult these when a decision needs re-checking. **Source tier matters** — where
a vendor doc and a community report conflict, both are listed, and the conflict
itself is usually the finding.

### Tier 1 — Measured on this exact hardware

Trust these over anything else. They were produced on this board, this JetPack,
this TensorRT.

| Source | Use for |
|---|---|
| `docs/cosmos-reason2-vllm.md` (this repo) | vLLM serve flags, preprocessor patch, 13.8 s latency, memory ladder, container pin, troubleshooting |
| `docs/performance/int8-tensorrt-engines.md` (this repo) | FP16 vs INT8 numbers, engine metadata header, page-cache-before-build, TRT 10.3 segmentation INT8 failure |
| `agent/AGENTS.md`, `agent/FIELD_NOTES.md` (this repo) | The rulebook (sudo scope, ask-first list, discovery) and the *why* — #6/#7 cache policy, #11 export hygiene, #14 container is the compatibility unit, #17 SSH quoting, #21 skills |
| `agent/hw-docs/INDEX.md` → `devkit-carrier-spec.md` §3.3 Table 3-3 (p. 22) | 40-pin header pinout: UART1 on pins 8/10, all signals 3.3 V; debug UART on the button header §3.4. Route → search → declare, cite `doc §section (p. N)` |
| `/ssd/int8/lean_build.py`, `build_trtexec.sh`, `val_all.sh` (Jetson; copies in `jetson-recovery/int8/`) | Bare-TensorRT build precedent, trtexec flags proven on TRT 10.3, COCO val pattern |
| `~/umwelt_rss.py`, `~/logs/umwelt-rss.log` (Jetson) | Steady-state RSS + **system-cost** measurement of both production engines (2026-09-10): INT8 378/263 MB, FP16 400/209 MB; the ctypes-libcudart CUDA-binding pattern (no cuda-python needed) |
| `~/logs/umwelt-measure*.log`, `~/umwelt_measure.sh` (Jetson) | Part 0 raw output and the script that produced it, 2026-09-10 |
| `plans_ideas/umwelt/cameras/` (this repo) | Camera profiles (schema: `cameras/README.md`) — enumerated USB identity, advertised capture modes, focus/exposure type per physical camera; PC-side raw dumps in `cameras/raw/`. Profiled on Windows; re-enumerate on the Jetson at attach time |

### LiDAR — LDROBOT STL-27L

| Source | Use for |
|---|---|
| [ldrobotSensorTeam/ldlidar_stl_ros2](https://github.com/ldrobotSensorTeam/ldlidar_stl_ros2) | **Packet format and CRC8 lookup table — lift from `ldlidar_driver/`** (verified 2026-09-10: `src/dataprocess/lipkg.cpp` + `include/dataprocess/lipkg.h`, packed 47-byte struct). Also baud (921600), left-hand CW coordinate note. Last stable release Nov 2022, targets Foxy/Ubuntu 20.04 |
| [STL-27L datasheet (LDROBOT V0.3, DFRobot SEN0589 rehost)](https://pdf.direnc.net/upload/sen0589-datasheet.pdf) | **Electrical + environmental, verified 2026-09-10**: 3.3 V TTL TX / 5 V supply / PWM must be grounded (§5.3); 60 klux, IP5X, ±20 mm @2–8 m / ±30 mm @>8 m, 25 m white-80 % / 10 m black-4 % range (§4.1/§7.2) |
| [Issue #12 — communication abnormal](https://github.com/ldrobotSensorTeam/ldlidar_stl_ros2/issues/12) | The `ldlidar communication is abnormal` failure; usually baud or USB-serial adapter |
| [myzhar/ldrobot-lidar-ros2](https://github.com/myzhar/ldrobot-lidar-ros2) | Better-engineered alternative driver (lifecycle node, YAML params). **Reference only** — this project does not use ROS |

### VLM — Cosmos-Reason2-2B

| Source | Use for |
|---|---|
| [Model card](https://huggingface.co/nvidia/Cosmos-Reason2-2B) | `<think>/<answer>` format, 4096-token CoT recommendation, FPS=4 for video, burned-in timestamp behavior, **"only tested at BF16"** caveat |
| [Jetson AI Lab — Cosmos Reason 2 2B](https://www.jetson-ai-lab.com/models/cosmos-reason2-2b/) | Orin Nano tab, official serve flags, 8B-not-supported note |
| [Full tutorial](https://www.jetson-ai-lab.com/tutorials/cosmos-reason2-vlm/) | End-to-end deployment walkthrough |
| [NVIDIA deployment writeup](https://huggingface.co/blog/nvidia/cosmos-on-jetson) | Cross-check on flags and expectations |
| [NGC checkpoint](https://catalog.ngc.nvidia.com/orgs/nim/teams/nvidia/models/cosmos-reason2-2b) | The FP8 weights. Requires NGC account with `nim` org access |
| [vLLM container tags](https://github.com/orgs/nvidia-ai-iot/packages/container/package/vllm) | **Pin to `0.14.0-r36.4-tegra-aarch64-cu126-22.04`.** Tag naming mixes dots and dashes inconsistently — browse, do not guess |
| [Live VLM WebUI](https://github.com/NVIDIA-AI-IOT/live-vlm-webui) | Prototyping prompts before committing to the pipeline |
| [dusty-nv/jetson-containers](https://github.com/dusty-nv/jetson-containers) | Dependency hell insurance for anything else Jetson-side |
| [Jetson AI Lab benchmarks](https://www.jetson-ai-lab.com/archive/benchmarks.html) | Sanity-check any latency figure |

### Detector — YOLO

| Source | Use for |
|---|---|
| [Ultralytics end-to-end detection guide](https://docs.ultralytics.com/guides/end2end-detection) | **The JetPack 6 / TensorRT 10.3 / `quantize=8` auto-disable carve-out.** Primary evidence for not using YOLO26 here |
| [Predict mode docs](https://docs.ultralytics.com/modes/predict) | **`imgsz` tuples are (height, width).** `rect=False` for fixed-size exports. Training coerces a list to its largest value |
| [Export mode docs](https://docs.ultralytics.com/modes/export) | Export args, quantization schemes, QAT vs PTQ numbers |
| [TensorRT integration](https://docs.ultralytics.com/integrations/tensorrt) | Export recipes, INT8 calibration caveats, first-call latency warning |
| [NVIDIA Jetson guide](https://docs.ultralytics.com/guides/nvidia-jetson) | Jetson-specific benchmarks. Note: DLA sections do not apply — Orin **Nano** has no DLA cores |
| [YOLO26 paper (arXiv 2606.03748)](https://arxiv.org/abs/2606.03748) | Citable reference if YOLO26 is discussed in a writeup |
| [Hackster — YOLOv8 vs v26 on Jetson Orin Nano](https://www.hackster.io/qwe018931/pushing-limits-yolov8-vs-v26-on-jetson-orin-nano-b89267) | **Community report of YOLO26 bbox drift and confidence misalignment on this board**, where YOLOv8 converted cleanly. Unrefuted as of the last check |
| [Ultralytics releases](https://github.com/ultralytics/ultralytics/releases) | Check whether the export-path issues below have been resolved before revisiting YOLO26 |

Open/known YOLO26 export issues — check status before any revisit:

- [#23645](https://github.com/ultralytics/ultralytics/issues/23645) — `end2end` + `half` exports emit FP32 `output0` anyway; reporter notes YOLO11 is unaffected
- [#23756](https://github.com/ultralytics/ultralytics/issues/23756) — export warnings with `end2end=True`
- [#23549](https://github.com/ultralytics/ultralytics/issues/23549) — OpenVINO int64 `Floor` operator failure; YOLO11 works through the identical workflow
- [#24028](https://github.com/ultralytics/ultralytics/pull/24028) (v8.4.31, Mar 2026) — fixed INT8 calibration for non-square `imgsz`. Relevant only if INT8 is adopted in Part 7

### Physical AI lineage — context, not benchmarks

Cosmos-Reason2-2B and NVIDIA's Alpamayo 1 share the Cosmos-Reason backbone;
Alpamayo 2 Edge (December 2026) moved to the Cosmos 3 Edge backbone. These
explain the family; they are **not targets to beat**. Alpamayo's output
contract (8 waypoints × (x, y, yaw), scored by minADE/minFDE) is the format
for Umwelt's planned shadow-mode predictions (README, *From Alpamayo to
Umwelt*); not runnable on this box today — VLM log Addendum 5.

| Source | Use for |
|---|---|
| [NVIDIA Alpamayo](https://www.nvidia.com/en-us/solutions/autonomous-vehicles/alpamayo/) | Overview of the AV reasoning stack |
| [Alpamayo technical writeup](https://huggingface.co/blog/drmapavone/nvidia-alpamayo) | 10B CoT VLA on the Cosmos-Reason backbone; Teacher→Student distillation to 0.5–2B for DRIVE AGX |
| [NVIDIA newsroom announcement](https://nvidianews.nvidia.com/news/alpamayo-autonomous-vehicle-development) | AlpaSim, Physical AI Open Datasets (1,700+ hours of driving data) |
| [Alpamayo for robotic navigation](https://developer.nvidia.com/blog/enable-reasoning-based-robotic-navigation-with-nvidia-alpamayo/) (2026-12-03) | Alpamayo 2 Edge for robotics: 2B VLA, cameras + instruction → 8 waypoints; minADE/minFDE; Jetson Thor target |
| [NVlabs/alpamayo-recipes](https://github.com/NVlabs/alpamayo-recipes) | Post-training (SFT, MoE) and Edge-LLM acceleration recipes; data in LeRobot format |

### Calibration — reference for what NOT to use

These are **3D-scanner** tools. They have nothing to register against with a
single scan plane. Listed so an agent does not waste a day discovering that.

| Source | Note |
|---|---|
| [direct_visual_lidar_calibration](https://github.com/koide3/direct_visual_lidar_calibration) | Target-less, ICRA 2023. **3D LiDAR only** |
| [hku-mars/joint-lidar-camera-calib](https://github.com/hku-mars/joint-lidar-camera-calib) | Joint intrinsic + extrinsic, no chessboard. **3D LiDAR only** |
| [Awesome-LiDAR-Camera-Calibration](https://github.com/Deephome/Awesome-LiDAR-Camera-Calibration) | Full survey of the space, for orientation |

**Use instead:** the pole method in Part 2.2. For the 2D case the classic
reference is Zhang & Pless (2004), *Extrinsic calibration of a camera and laser
range finder* — search by title, not by URL.

### Prior art — read before claiming novelty

| Source | Use for |
|---|---|
| [Multimodal Fusion and VLMs: A Survey for Robot Vision (arXiv 2504.02477)](https://arxiv.org/abs/2504.02477) | Start here for framing and related work |
| [ConceptGraphs](https://concept-graphs.github.io/) | Closest published relative — open-vocab 3D scene graphs from 2D foundation models. Known limits: computationally intensive, no online construction |
| [OpenScene](https://github.com/pengsongyou/openscene) | Zero-shot open-vocab 3D scene understanding (CVPR'23) |
| [OpenGraph](https://github.com/BIT-DYN/OpenGraph) | Outdoor / large-scale variant, validated on SemanticKITTI |
| [Point2Graph (arXiv 2409.10350)](https://arxiv.org/abs/2409.10350) | Scene graph from point cloud alone, no posed RGB-D |
| [LOSC (arXiv 2507.07605)](https://arxiv.org/abs/2507.07605) | Open-vocab LiDAR segmentation |
| [IGLOSS](https://github.com/valeoai/IGLOSS) | Image-text modality gap in LiDAR segmentation (Valeo) |

Search by name — for depth anchoring prior art specifically, look up
**LidarCLIP**, **LidarTouch** (few-beam LiDAR → monocular metric depth), and
work on **single-line depth priors / Relative-to-Metric distillation**. Global
scale-shift alignment on sparse anchors is established; recent methods use
per-pixel or basis-decomposed scale fields instead of two global parameters.

### Datasets — only if fine-tuning is added later

Not needed for the current plan, which uses stock COCO weights.

| Source | Use for |
|---|---|
| [Roboflow Self Driving Car](https://universe.roboflow.com/roboflow-gw7yv/self-driving-car) | 15k images, 97,942 labels, 11 classes. **Includes traffic light state** (Red/Green/Yellow + Left variants), which COCO lacks entirely. Re-labeled to fix Udacity's missing annotations. Caveat: duplicated boxes — filter by IoU first |
| [Roboflow transportation](https://universe.roboflow.com/browse/transportation) | Cones, barriers, potholes, signage, `rider`, `pole` — the classes COCO does not have |
| [10Nico17/Object-Detection-BDD100K](https://github.com/10Nico17/Object-Detection-BDD100K) | Working `convert_to_yolo.py` (BDD100K JSON → YOLO txt) and split script. **Also documents catastrophic forgetting from chained fine-tunes** — merge datasets, train once |
| NVIDIA Physical AI Open Datasets | 1,700+ hours of driving data, released with Alpamayo. The lineage-aligned choice |

No public `yolo11n` BDD100K checkpoint exists. The BDD100K + YOLO ecosystem is
stuck at v3/v5/v8 hobby projects — do not spend time hunting for one.

### Reference hardware benchmarks

| Source | Use for |
|---|---|
| [hokwangchoi/jetson-orin-nano-benchmarks](https://github.com/hokwangchoi/jetson-orin-nano-benchmarks) | Independent Orin Nano figures |
| SDG-Track (arXiv 2512.04883), Table 1 | Published YOLO11n on Orin Nano: **120.6 FPS @ 640² (~8.3 ms end-to-end)**. Reconciles against 4.271 ms GPU-only — the ~4 ms gap is pre/post/Python overhead, and that gap is the real slack budget |
