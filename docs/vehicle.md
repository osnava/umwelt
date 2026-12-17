# Commissioning Umwelt on a car

[GitHub tracker](https://github.com/osnava/umwelt/issues/1) · 2026-12-17

Goal: record forward street scenes in Querétaro and attach measured distances only where justified. Assume the existing EMEET C960 4K and STL-27L until confirmed. The car is unavailable. No vehicle, power supply, adhesive or installation has passed inspection. Start with the camera comparison on normal bench power. Survey and power review can proceed independently.

Read [AGENTS.md](../AGENTS.md), [device rules](../agent/AGENTS.md) and [spec](../umwelt.md) first. The spec's build order and limits apply. Each heading below corresponds to a tracker task. On resumption read the issue comments. Log date, commit, rig revision, changed variable, test conditions, result vs threshold, private run ID and next action. Stop downstream work on failure. Keep machine identifiers, vehicle identifiers, locations, recognizable images and raw logs private. Store recordings under `/ssd/umwelt/`.

## A. Survey the car and choose mounting points

**2005 SEAT Ibiza Sport 2.0 L** (owner identified). These are conceptual
positions for a parked survey. Body style, bumper details, anchors and
cable access still need inspection. The drawings are not to scale.

![Front view showing camera and scanner near the centerline above the plate](ibiza-front.png)

![Side view showing the camera view, level scan plane and cargo-area case](ibiza-side.png)

Measure the actual height available above the plate. If it differs from
45 cm, record the height and check which targets the beam intersects.
Keep the scanner clear of bodywork. For the cargo option, check usable
tie-downs and run both sensors with the proposed cable lengths before
committing to the location. Leave ventilation and seat movement clear.

Editable diagrams: [front](ibiza-front.svg) and [side](ibiza-side.svg).

Owner proposes double-sided tape for all three devices and a plastic box. Prototype parked first. Secure the Jetson board on standoffs inside the vented box and strap the box to a suitable anchor. Use a retained camera mount and a separate removable front bracket for the scanner. A shared box inside the windshield would compromise the low scan plane. Keep plastic out of the optical paths.

**Owner, parked.** When the car is available, check the exact trim's manual, airbag deployment zones, factory sensors, mirror housing, wiper sweep, plate, lamps, cooling openings and available attachment points. Measure cable routes before ordering extensions. Use a level surface and typical payload. Record sensor centers in metres from front bumper center at ground level (+x forward, +y left, +z up), yaw, pitch and roll. Save private reference photos and witness marks.

- Camera candidate: inside, high and near center behind the mirror, in clean swept glass. Avoid tint, dots, glare and driver obstruction. Compare a lower position parked. Aim with targets at 2, 5, 10 and 15 m. Keep the horizon and distant targets visible while minimizing hood and sky. Measure nearest visible ground and left/right coverage. Check reflections with cabin lights off.
- LiDAR candidate: front center near 0.45 m above ground, level with a clear forward arc, outside glass and grille slats. Check for self-returns from bodywork and bracket with a polar plot. Try another height if the plane misses bumper targets or hits pavement. A 2° pitch change shifts the plane about 35 cm at 10 m. Height alone cannot improve intrinsic range. Prefer a common rigid vertical support if feasible. A windshield camera behind the bumper needs the offset tests in E.
- Jetson: secure a ventilated enclosure low in a shaded, dry cabin location clear of pedals, seat rails, passengers and airbag paths. Restrain cables at both ends. Reject pinched door seals, loose leads, hot or moving parts and unprotected pass-throughs.
- Double-sided tape can locate a parked mock-up. For movement use load-rated retention matched to surface, heat and vibration, plus independent short secondary restraint for exterior gear. No tape-only exterior test. Check adhesive preparation and cure against the exact product. Have the attachment inspected if uncertain.

**Pass** with a dimensioned sketch, measured shared view, unobstructed driver and vehicle systems, secure retention and cable route. Otherwise stay parked or remove exterior gear and scope a camera-only run.

## B. Verify accessory power and shutdown

**Blocked for car power.** The owner identified a bare adjustable LTC1871 step-up board marketed as 3.5–36 V, 6 A, with screw terminals, a cigarette-socket input and a separate 5.5 × 2.5 mm barrel lead. Target output is 19 V. Actual output, polarity, continuous capacity and automotive protection are unknown. The [controller specification](https://www.analog.com/en/products/ltc1871.html) cannot establish module performance. Prefer a protected automotive supply if these checks cannot be met. See [TI on automotive transients](https://www.ti.com/tool/TIDA-01167).

NVIDIA Jetson Orin Nano Developer Kit Carrier Board Specification §3.8 (PDF pp. 30–31, printed 26–27) lists J16 at 9–20 V, 5.5 × 2.5 mm, 9.5 mm barrel, center positive, jack maximum 3.5 A. That maximum is a connector limit. See local `agent/hw-docs/md/devkit-carrier-spec.md`.

- Keep Jetson disconnected during adjustment. Verify voltage with an independent meter at the finished plug, red on center and black on sleeve using a suitable breakout. Expect +19 V. Check startup overshoot and load steps with suitable equipment. Secure the board on insulated supports, cover terminals, provide ventilation, strain relief and appropriately fused wiring. Do not rely on the display or assume continuous 6 A at 19 V.

- Obtain the exact label/manual, continuous rating at cabin temperature, input range, fuse and automotive transient protection. Check outlet rating, shared loads and ignition cutoff in the vehicle manual. Compare input demand including conversion losses with available continuous capacity. Do not increase fuse size.
- Verify fit, polarity and regulated output unloaded and under representative dummy load before plugging in the board. Have a qualified technician check transients and protection if undocumented. A multimeter alone cannot establish transient immunity. Reject reverse polarity, unstable output, excess heat or insufficient margin.
- Connect peripherals unpowered. Start the vehicle outdoors before applying logger power. Test parked under full intended load with voltage, thermals, USB resets and storage errors logged. Stop logging, flush, verify files, cleanly shut down the OS and disconnect before ignition off or restart. Address automatic stop/start or switched outlet interruptions with validated hold-up power if needed.

**Pass** with documented margins, no resets, intact replay after shutdown and a repeatable power sequence. Use the original bench supply until verified.

## C. Measure camera coverage and select a capture mode

**Can start without car.** Follow device discovery and read-only verification first. Use [camera profiles](../cameras/README.md). December 13 baseline: MJPEG 640×360 matched 1080p framing, approximately 59.3° horizontal. Default YUYV 640×480 gave no frames. The live loop hardcodes 640×360 on open and recovery. The detector takes 640×384 letterboxed. These are separate choices.

- Re-enumerate formats and controls. Confirm negotiated format, actual decoded shape and timestamps. Start at widest zoom 100, autofocus off, focus 500 for this unit. Verify distant sharpness, exposure behavior and control readback after reopen. Repeat through final glass.
- Fix camera and marked scene. Compare MJPEG 360p, 720p, 1080p and available 4K one at a time. Record visible edge markers on all sides, detail on identical far targets, blur, glare, sustained FPS, gaps, startup failures, decode cost, memory, latency and bytes/minute. Compare identical detector inputs and review native frames separately.
- Prefer the lowest-cost mode preserving useful coverage and target detail. Increase resolution only for demonstrated benefit within timing and storage limits. If changed, update open/recovery, metadata, replay, calibration selection and coordinate mapping together. Test aspect ratio, no crop, edge boxes and mismatch rejection.

**Pass** with a mode comparison table, selected controls, measured field of view and a reproducible restart. A larger frame alone does not demonstrate a wider view.

## D. Validate LiDAR distance and scan plane independently

**Bench first, repeat after A and B on the parked car.** Use Part 1 raw capture and polar replay. Check packet CRC, gaps, spin rate, left/right sign, invalid returns and obstructions. Use a wide upright matte board intersecting the beam, perpendicular to the measured ray. Measure from scanner center to the face, separately record offset to bumper.

- Proposed matrix: 1, 2, 5, 10 and 15 m where space allows, center and both sides, light and dark targets, shade then daylight. Collect at least 100 sweeps per condition. Use a controlled area away from traffic. Check beam height at near and far targets using a limited-height panel moved vertically.
- Report signed median bias, p95 absolute error, spread, valid fraction, beam count and longest dropout per cell. Proposed initial useful band requires ≥95% valid sweeps and p95 error ≤max(0.10 m, 2% of distance) per cell. Freeze criteria before capture. These are project targets, not vendor guarantees. Report failed cells and restrict claims accordingly.

**Pass** with a repeatable usable band and blind-sector map. Investigate tilt, reflections, sunlight, timing and origin before considering any correction. Preserve raw ranges. No factory adjustment. Dry conditions only, IP5X gives no water rating. See [STL-27L §4.1](https://resources.ampheo.com/static/datasheets/morpheus-tek/stl-27l.pdf#page=5).

## E. Calibrate the installed camera and verify cross-sensor alignment

**After A–D.** Use Part 2 and `umwelt/calib.py`. Keep indoor calibration separate. The December indoor visual check was accepted despite automatic p95 21.3 px vs about 10 px target. Do not transfer that exception or the old +7.86° yaw.

1. With final glass, mode, zoom and focus fixed, measure a flat checkerboard's square size and verify inner corner count. Collect 30–50 sharp views spanning corners, center, distances and tilts. Reserve independent views. Save full camera matrix, distortion, dimensions, controls, coverage, per-view error and undistorted straight-line checks. Proposed holdout RMS ≤1 px with no systematic edge bias. Review [OpenCV calibration guidance](https://docs.opencv.org/4.4.0/d7/d21/tutorial_interactive_calibration.html).
2. Move a vertical pole left to right. Image-right must give decreasing bearing. Use left, center, right and intermediate positions across several distances within D. Fit yaw on a subset. Withhold separate near/far placements including both edges. Mark pole centers independently and inspect projected ticks.
3. Report median, p95 and maximum absolute residual in pixels and radians by distance and side. Require p95 ≤1° per accepted band. For systematic near-field errors, measure lateral and fore-aft displacement. Transform scan points to camera coordinates before projection or restrict the validated band. A common centerline does not eliminate fore-aft parallax. Repeat on fresh holdouts.

**Pass** with versioned calibration, mount dimensions and validated overlap. Recheck pole after vibration or removal. Refit extrinsics after movement and intrinsics after optical, glass or mode changes. Reject mismatched calibration at startup.

## F. Verify pairing, replay and object distances

**Software tests can start now. Installed acceptance needs E.** Separate recordings suffice for scene review. Use existing Part 4 fusion for per-object metres. Keep raw streams independently replayable. No VLM required for distance.

- Audit `umwelt/live.py`, `lidar.py`, `camera.py` and `fusion.py`. Check the default ±36.5° trigger covers calibrated asymmetric edge rays plus yaw and near-range offsets. Verify live/replay agree on sector timing, bearing sign, undistortion and inverse letterbox mapping. Test a target at each edge.
- Log nearest frame receipt minus sector midpoint, median/p95/max, rejection fraction, drops and stalls. Reject absolute skew >50 ms. Receipt is a proxy for exposure. Move a target across the parked rig in both directions to check lag. Verify deliberately stale frames cannot produce a fresh range.
- Test isolated and adjacent vehicles, gaps, background behind a target, dark surfaces, objects above the plane and missing returns. Compare with measured distances in D and manually score wrong assignments. Require no false ranges on off-plane or ambiguous negative controls. Record beam counts, MIN_BEAMS rejects, None rate by class, track switches, false closing events and latency per §4.6.

**Pass** when replay reproduces decisions and accepted associations meet D/E limits. Retain unknowns. Never substitute model estimates for missing returns.

## G. Rehearse parked and release a short street logging run

Confirmed crew: dedicated driver and owner monitoring from the front passenger seat. Rehearse the Part 8 passenger link parked, with a secured screen outside airbag zones and invisible to the driver. Measure viewer on/off overhead, test disconnect and ensure local recording continues. If monitoring fails, arrange a safe stop. Opening ports requires approval.

**After A–F for a fused run.** Verify the actual municipality, road jurisdiction, current mounting, visibility, plate and recording requirements before street use. [Querétaro state traffic regulation](https://municipiodequeretaro.gob.mx/municipio/repositorios/transparencia/a66/2T25/sspm/ReglamentodelaLeydeTransitoparaelEstadodeQueretaro.pdf#page=43) is a starting point. Keep the plate clear. Resolve uncertainty before driving. No public-road experiments with staged targets.

1. Parked, verify SSD mount and capacity from measured write rate, raw UART, original frames, timestamps, settings and rig ID. Confirm a short run replays after clean stop. Check Part 7's 30-minute screen and ≥2-hour soak under intended load in supervised, representative conditions. Record temperatures, memory, drops and resets. Keep viewer off unless separately tested and authorized.
2. Inspect mounts, tether, cable clearance, driver view, weather, power and witness marks. Recheck a known target. First movement at walking pace in a permitted controlled area, then park and repeat checks. If no suitable place is available, defer moving tests. Do not debug in traffic.
3. First street sample: proposed 5–10 minutes on a quiet, dry daylight route suitable for ≤30 km/h within local limits, sun behind. Start parked. Driver ignores the logger. Passenger monitors recording health, temperature, dropped frames and skew. No actuation, driver display or alerts. If visibility, equipment or conditions change, pull over safely before handling anything.
4. Park, flush, shut down, inspect retention and repeat alignment. Compare before/after, replay and score §4.6 on naturally observed scenes. Record missing cases as pending. Evaluate async VLM separately per §6.5. Redact faces and plates before sharing and set retention/deletion dates.

**Pass** with a sanitized run report and explicit usable conditions. Failure means return to the affected issue before another drive.
