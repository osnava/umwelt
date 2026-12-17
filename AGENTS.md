# AGENTS.md — Umwelt

Umwelt is a road-scene logger on a Jetson Orin Nano 8GB: STL-27L planar
LiDAR over raw UART, a USB camera, yolo11n on bare TensorRT, and
Cosmos-Reason2-2B as an async annotator. [`umwelt.md`](umwelt.md) is the
spec and the build order.

## Routes

- **Creating, resuming, updating or closing GitHub issues** → follow
  [the label catalog and handoff procedure](docs/issue-labels.md).
  Check existing issues before opening another. Apply a work type, relevant
  areas, one current status on open issues and applicable requirements.
  Keep labels and parent trackers current, verify edits and record the next
  action. Labels never override the device rulebook or a failed gate.
- **Vehicle installation, calibration or street tests** → read
  [the commissioning plan](docs/vehicle.md) and
  [tracking issue #1](https://github.com/osnava/umwelt/issues/1).
  Follow the Jetson rulebook first for hardware. Resume from the last
  measured gate and update the relevant issue with sanitized evidence.

- **Touching the Jetson, the `agent/` kit, or hardware** → read
  [`agent/AGENTS.md`](agent/AGENTS.md) first and follow it: the safety
  rulebook (allowed / ask-first / forbidden, discovery, sudo scope) and the
  kit's reading order.
- **Building** → `umwelt.md`: its AGENT EXECUTION PROTOCOL before any
  command, then its Build order. Settled decisions hold.
- **VLM alternatives** → [`vlm-candidates-2026-09.md`](vlm-candidates-2026-09.md),
  addenda bottom-up.
- **Camera attach or capture format** → [`cameras/README.md`](cameras/README.md).
- **PDFs** → convert with Docling (`docling <file> --to md`), then read the
  markdown.

## Borrowed from learnJetson

`agent/`, `docs/` and `src/` are copies of the learnJetson repo taken
2026-12-13, at the same paths so the plan's and the kit's relative links
resolve; its README is `docs/learnjetson-readme.md`. Edits here stay here.
`src/` is reference code: read `src/detection_server.py` for the SOURCE and
single-inference-owner conventions the plan cites, and write Umwelt code in
new files.

## Standing facts

- Machine facts in the plan date from 2026-09-10: re-verify the box
  read-only, per the rulebook, before building on them.
- Machine identity (IPs, MAC) belongs only in the gitignored
  `agent/inventory.md` and `agent/inventory.sh`.
- Umwelt code lives in `umwelt/` in this repo (owner, 2026-12-13). The
  repo is cloned on the Jetson at `~/umwelt` with
  `receive.denyCurrentBranch=updateInstead`: commit here, then
  `git push jetson <branch>` updates the Jetson's working tree. The
  `jetson` remote is local git config only; its address is in
  `agent/inventory.md`. Recordings go under `/ssd/umwelt/`, never into
  the repo.
