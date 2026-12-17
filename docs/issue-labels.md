# GitHub issues and labels

Use [Umwelt issues](https://github.com/osnava/umwelt/issues) for the current handoff.
The [spec](../umwelt.md#build-order) defines the build sequence and acceptance gates.
The [Jetson rules](../agent/AGENTS.md) govern device access. No label grants permission
or certifies that a gate passed.

## Choose labels

1. Pick **one work type**. Reuse GitHub's `bug`, `enhancement`, `documentation`
   or `question` when they fit. Otherwise use a `type:` label below.
2. Add **one to three areas** for the components being changed or measured.
   Trackers spanning several areas may omit them. For example, label a camera
   resolution comparison with both `area:camera` and `area:detector` when
   YOLO performance affects the decision.
3. Set **one status** on each open issue. Use the next actionable step to
   choose it. A failed test with a concrete debugging step can stay in progress.
   A tracker stays in progress while any child can advance. On closure remove
   the status, retain the other labels and record evidence or the closure reason.
   Reassess status on reopening.
4. Add all applicable `needs:` labels for eventual completion. An issue may be
   ready for bench work while its final check still needs a vehicle. Add
   `project:vehicle` only for work contributing to [commissioning](vehicle.md).
   Independent camera, LiDAR or VLM work can use the same areas without it.

Keep unrelated labels, including GitHub's triage and contributor labels.
Reuse existing names. When a new category is necessary, update this catalog
and GitHub together. Avoid separate labels for individual devices, model
versions, priorities without an owner decision, or each numbered spec step.

## Resume and hand off

- Search open and closed issues by area before creating one. Read the issue,
  recent comments, dependencies and parent tracker. Check current labels with
  `gh label list --limit 100`.
- At creation, include the goal, relevant spec section, prerequisites, test
  conditions, acceptance criteria and next step. Link the parent and children.
  Apply labels at creation. Use the subject of the work to classify it.
- When starting or resuming, replace stale status in one edit. When blocked,
  name the dependency and what will unblock it. On a failed gate, stop
  downstream work and identify the next diagnostic. Update the parent when
  child progress changes its checklist or next step.
- Leave a dated, sanitized comment with commit, conditions, measurements vs
  threshold, remaining uncertainty and next action. Keep private frames,
  locations, machine identifiers and recordings out of public issues.
  Verify labels after editing. If GitHub is unavailable, report pending edits.

Useful GitHub filters

- [Ready work](https://github.com/osnava/umwelt/issues?q=is%3Aissue+is%3Aopen+label%3Astatus%3Aready)
- [Blocked work](https://github.com/osnava/umwelt/issues?q=is%3Aissue+is%3Aopen+label%3Astatus%3Ablocked)
- [Vehicle commissioning](https://github.com/osnava/umwelt/issues?q=is%3Aissue+is%3Aopen+label%3Aproject%3Avehicle)

Example transition for an issue currently marked ready, replacing NUMBER
with its issue number after checking its current state.

```sh
gh issue view NUMBER --comments
gh issue edit NUMBER --remove-label status:ready --add-label status:in-progress
gh issue view NUMBER --json state,labels
```

## Umwelt label catalog

| Label | Use | Color |
|---|---|---|
| `area:jetson` | JetPack, OS, storage, USB, cooling and board operation | `#1D668C` |
| `area:power` | Power conversion, electrical protection and clean shutdown | `#1D668C` |
| `area:mounting` | Physical placement, enclosures, retention and cable routing | `#1D668C` |
| `area:camera` | Camera profiles, V4L2, capture controls and field of view | `#1D668C` |
| `area:lidar` | STL-27L, UART, scan geometry and distance measurements | `#1D668C` |
| `area:calibration` | Intrinsics, distortion, sensor transforms and alignment checks | `#1D668C` |
| `area:detector` | YOLO, TensorRT, preprocessing, boxes and detection quality | `#1D668C` |
| `area:fusion` | Time pairing, association, tracking and closing time | `#1D668C` |
| `area:depth` | Optional metric depth experiments and validation | `#1D668C` |
| `area:vlm` | Cosmos, vLLM, prompts, asynchronous annotation and model evaluation | `#1D668C` |
| `area:logging` | Recording, timestamps, data formats, retention and replay | `#1D668C` |
| `area:runtime` | Pipeline orchestration, latency, co-residency, memory and soak tests | `#1D668C` |
| `area:viewer` | Passenger display, MJPEG stream and monitoring link | `#1D668C` |
| `area:tooling` | Agent workflows, repository maintenance, test tooling and CI | `#1D668C` |
| `type:tracker` | Coordinates related issues and records overall acceptance | `#7250A3` |
| `type:validation` | Measure behavior or verify a gate against stated criteria | `#7250A3` |
| `type:research` | Investigate an open design choice or compare alternatives | `#7250A3` |
| `type:maintenance` | Routine upkeep, refactoring or dependency work | `#7250A3` |
| `status:ready` | A concrete next step can start with the stated resources | `#188038` |
| `status:in-progress` | Work has started and there is an actionable next step | `#1769D2` |
| `status:blocked` | No next step until the named dependency or decision is resolved | `#B42318` |
| `needs:jetson` | Requires the powered Jetson for at least one check | `#F6C85F` |
| `needs:vehicle` | Requires access to the actual vehicle for at least one check | `#F6C85F` |
| `needs:operator` | Requires physical work, observation or a decision by a person | `#F6C85F` |
| `project:vehicle` | Vehicle commissioning, from bench preparation to street validation | `#075B50` |
