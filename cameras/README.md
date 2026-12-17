# Camera profiles

One YAML per physical camera. The plan (`../umwelt.md`) stays camera-agnostic:
anything model-specific a script needs (capture formats, stable USB identity,
focus/exposure type) is **data here**, not code. A profile existing does not
mean that camera is *the* rig camera — it means someone plugged it in and ran
the enumerator.

## Rules

1. **A profile never carries calibration.** `fx`, `cx`, distortion and
   `YAW_OFFSET` are properties of the mounted rig (umwelt.md Part 2), not of a
   camera. Vendor FOV numbers are placeholders for sanity checks only — the
   calibrated `fx` always wins, and the vendor page does not even say which
   axis its FOV refers to.
2. **Every value carries provenance** via the section header comments:
   - `enumerated` — read from the device through the OS (PnP / DirectShow /
     V4L2). Reproducible with the tools below.
   - `vendor` — from the manufacturer page/FAQ. URL + date recorded.
   - `measured` — a real capture/perf test, with conditions.
   - `unknown` — not determinable where profiled; check on the target with
     `v4l2-ctl` before first use.
3. **Enumerate on the target before trusting.** USB descriptors can differ per
   host/OS; on the Jetson re-run `v4l2-ctl --list-formats-ext` and
   `v4l2-ctl --list-ctrls` and reconcile with the `capture:` section.

## Making a profile

- **Windows** (operator PC): `python enumerate_dshow.py <index>` prints every
  advertised (fourcc, width, height, fps) via DirectShow `IAMStreamConfig`;
  VID/PID/serial come from `Get-PnpDevice` (see the raw JSON alongside each
  profile). Raw dumps live in `raw/`.
- **Jetson / Linux**: `v4l2-ctl -d /dev/video0 --list-formats-ext`,
  `v4l2-ctl --list-ctrls` (exposure/focus controls), `udevadm info -q path`
  (stable `/dev/v4l2/by-id/` path — the profile's `serial` feeds it).

## Check startup on the Jetson

With the logger stopped, run from the repository root on the Jetson.
Use the capture node for the intended camera. The following example is for
one C960 4K at the live 640×360 setting.

```sh
python3 umwelt/camera.py check-starts --cam /dev/v4l/by-id/*EMEET*-video-index0 --count 10
```

The check uses current controls, opens the actual MJPEG stream repeatedly
and saves no images. Report first-attempt successes separately from recovered
starts, maximum attempts, and time through the first post-settling frame.
Any exhaustion or missing JPEG fails the check. It checks the JPEG header
only. Verify decoded size, controls and sustained delivery separately.
Recheck the 150 ms first-buffer window on new hardware before adopting it.

## What consumes a profile

- capture-config selection (format + resolution + fps),
- the udev rule / `/dev/v4l2/by-id` stable path,
- decode-path choice (MJPG vs YUYV — decode cost lives on the Jetson),
- FOV placeholder until Part 2 calibration lands,
- focus/exposure handling (lock or not) before Part 2.1.
