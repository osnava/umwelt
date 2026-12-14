"""§4 fusion and tracking, in the §4.1 order:

    decode → filter_classes → nms → merge_riders → cluster → associate → range → track → unmatched

The first three are detector.py. Bearings are CCW radians (left positive), the
LiDAR's convention; image columns map to them through the Part 2 calibration
(undistort, then bearing = -atan(x) + YAW_OFFSET).

    python3 fusion.py run <rec> [<rec> ...] --out DIR [--overlay-every 10] [--rig /ssd/umwelt/rig]
    python3 fusion.py selfcal <rec> [<rec> ...] --out RIGDIR [--rig /ssd/umwelt/rig]

Replays camera.py recordings through the shipping detector and this module:
fusion.jsonl (one line per paired sweep), summary.json (§4.6 numbers), overlays.
"""
import argparse
import json
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np

import camera
import lidar
from detector import DRIVE_CLASSES, OFF_PLANE, ON_PLANE

RIG_DIR = '/ssd/umwelt/rig'
ENGINE = '/ssd/umwelt/det/yolo11n-fp16-384x640.engine'

# Calibration knobs: initial values, to be tuned against recordings (§4.4, §4.6).
MIN_BEAMS = 5                       # inside the accepted cluster only (§4.3)
RANGE_PCT = 20                      # not min (strays), not mean (gaps)
BEAM_RAD = math.radians(0.167)
GAP_RAD = math.radians(1.0)         # an angular hole wider than ~6 beams splits a cluster
JUMP_M, JUMP_REL = 0.3, 0.05        # a range step over 0.3 m + 5 % of range splits a cluster
CONTAIN_MIN = 0.5                   # a candidate cluster lies at least half inside the box's span ...
COVER_MIN = 0.8                     # ... or covers the box: then only its returns inside the span count
AMBIG_RATIO = 0.7                   # runner-up scoring >= 70 % of the best: ambiguous unless a track decides
TRACK_GATE_RAD = math.radians(4.0)  # detection-to-track gate: centres this close ...
TRACK_IOU_MIN = 0.3                 # ... or bearing spans overlapping this much (wide, close objects)
RANGE_GATE_M, RANGE_GATE_REL = 1.0, 0.1   # innovation beyond this is a discontinuity, not motion
ALPHA = 0.3
BETA = ALPHA ** 2 / (2 - ALPHA)
MAX_MISSES = 5                      # sweeps without a detection before a track is dropped
MAX_GAP_S = 0.35                    # longer without a range: the rate is reset, not extrapolated
MIN_RATE_UPDATES = 3
DEADBAND = -0.5                     # m/s: rates above this are not_closing (initial value, §4.4)
VRU = {0, 1, 3}                     # person, bicycle, motorcycle: one group, riders flicker between them

# Self-calibration (deviation from §2.2, 2026-12-14): the camera is not rigidly fixed to the LiDAR,
# so YAW_OFFSET is refit per session from the scene: the yaw that best lines up on-plane boxes with
# LiDAR clusters. Intrinsics stay the Part 2 ones.
SELFCAL_GRID = np.radians(np.arange(-45.0, 45.01, 0.1))
SELFCAL_HALF_FOV_DEG = 60.0         # replay sector wider than the camera at any yaw on the grid
SELFCAL_PAIR_IOU = 0.3             # a box and a cluster this aligned at the coarse yaw are one object
SELFCAL_MIN_PAIRS = 200             # ~30-60 s of someone walking in view; 63 pairs once gave -30 deg


@dataclass
class Cluster:
    lo: float                       # bearing span, CCW radians, lo < hi
    hi: float
    bearings: list
    ranges: list
    owner: object = None
    parent: object = None           # a box-sized segment of a longer cluster (parked cars in a row)

    @property
    def n(self):
        return len(self.ranges)

    @property
    def r20(self):
        return float(np.percentile(self.ranges, RANGE_PCT))

    @property
    def rmed(self):
        return float(np.median(self.ranges))


@dataclass
class Track:
    id: int
    cls: int
    span: tuple
    gen: int = 0                    # +1 at every discontinuity: rate history before it is void
    range: float = None
    rate: float = 0.0
    t_range: float = None
    n_rate: int = 0
    misses: int = 0

    def predict(self, t):
        return self.range + self.rate * (t - self.t_range)


@dataclass
class Det:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls: int
    label: str = ''
    parts: list = field(default_factory=list)   # rider: the original person and vehicle rows
    span: tuple = None                          # (lo, hi) bearing, CCW radians
    status: str = ''
    range_m: float = None
    cluster: Cluster = None
    track: Track = None
    candidates: int = 0


class Rig:
    """Part 2 calibration: image column -> CCW bearing."""

    def __init__(self, rig_dir=RIG_DIR):
        intr = json.load(open(os.path.join(rig_dir, 'intrinsics.json')))
        ext = json.load(open(os.path.join(rig_dir, 'extrinsic.json')))
        self.K = np.array([[intr['fx'], 0, intr['cx']], [0, intr['fy'], intr['cy']], [0, 0, 1]])
        self.dist = np.array(intr['dist_k1_k2_p1_p2_k3'])
        self.fx, self.cx = intr['fx'], intr['cx']
        self.yaw = math.radians(ext['yaw_offset_deg'])
        self.width = intr['image_size'][0]

    def bearings(self, us, v):
        import cv2
        x = cv2.undistortPoints(np.array([[[u, v] for u in us]], np.float32), self.K, self.dist).reshape(-1, 2)[:, 0]
        return [-math.atan(float(xi)) + self.yaw for xi in x]

    def span(self, d):
        """A box cut by the image edge extends to the sector edge on that side:
        the object continues where the camera cannot see, the LiDAR can."""
        left, right = self.bearings([d.x1, d.x2], (d.y1 + d.y2) / 2)
        edge = math.radians(lidar.HALF_FOV_DEG)
        if d.x1 <= 1:
            left = edge
        if d.x2 >= self.width - 1:
            right = -edge
        return right, left

    def column(self, bearing):
        """Inverse, in undistorted pixels (overlays only)."""
        return self.cx - self.fx * math.tan(bearing - self.yaw)


def merge_riders(dets):
    """§4.2: a person over a bicycle/motorcycle is one object. One-to-one,
    best-first, deterministic tiebreak; the vehicle box grows to the union and
    keeps both originals in `parts`."""
    pairs = []
    for i, p in enumerate(dets):
        if p.cls != 0:
            continue
        for j, v in enumerate(dets):
            if v.cls not in (1, 3):
                continue
            ox = min(p.x2, v.x2) - max(p.x1, v.x1)
            if ox <= 0:
                continue
            s = ox / min(p.x2 - p.x1, v.x2 - v.x1)           # horizontal overlap of the narrower box
            pc = (p.x1 + p.x2) / 2
            if s >= 0.5 and v.x1 <= pc <= v.x2 and p.y1 < v.y1 < p.y2:   # person above, reaching into it
                pairs.append((-s, i, j))
    used_p, used_v = set(), set()
    for _, i, j in sorted(pairs):
        if i in used_p or j in used_v:
            continue
        used_p.add(i)
        used_v.add(j)
        p, v = dets[i], dets[j]
        v.parts = [[p.x1, p.y1, p.x2, p.y2, p.conf, p.cls], [v.x1, v.y1, v.x2, v.y2, v.conf, v.cls]]
        v.x1, v.y1, v.x2, v.y2 = min(p.x1, v.x1), min(p.y1, v.y1), max(p.x2, v.x2), max(p.y2, v.y2)
        v.label = 'rider'
    return [d for k, d in enumerate(dets) if k not in used_p]


def cluster_sector(points):
    """1D gap clustering in bearing order: a new cluster at an angular hole or a range step."""
    pts = sorted((b, r) for b, r, *_ in points)
    out, cur = [], []
    for b, r in pts:
        if cur and (b - cur[-1][0] > GAP_RAD or abs(r - cur[-1][1]) > JUMP_M + JUMP_REL * min(r, cur[-1][1])):
            out.append(Cluster(cur[0][0], cur[-1][0], [b for b, _ in cur], [q for _, q in cur]))
            cur = []
        cur.append((b, r))
    if cur:
        out.append(Cluster(cur[0][0], cur[-1][0], [b for b, _ in cur], [q for _, q in cur]))
    return out


def associate(dets, clusters, t):
    """§4.3: candidates by angular containment and coverage, the track's predicted
    range breaks near-ties, then 1:1 ownership best-first; range only from the
    owned cluster."""
    claims = []
    for d in dets:
        if d.cls in OFF_PLANE:
            d.status = 'off_plane_expected'
            continue
        lo, hi = d.span
        cands = []
        for c in clusters:
            clo, chi = c.lo - BEAM_RAD / 2, c.hi + BEAM_RAD / 2
            inter = min(hi, chi) - max(lo, clo)
            if inter <= 0:
                continue
            contain, cover = inter / (chi - clo), min(1.0, inter / (hi - lo))
            if contain >= CONTAIN_MIN:
                cands.append((contain * cover, c))
            elif cover >= COVER_MIN:
                inside = [(b, r) for b, r in zip(c.bearings, c.ranges) if lo <= b <= hi]
                if inside:
                    cands.append((cover, Cluster(inside[0][0], inside[-1][0], [b for b, _ in inside],
                                                 [r for _, r in inside], parent=c)))
        cands.sort(key=lambda sc: (-sc[0], sc[1].lo))
        d.candidates = len(cands)
        if not cands:
            d.status = 'no_return'
            continue
        score, best = cands[0]
        close = [c for s, c in cands if s >= AMBIG_RATIO * score]
        if len(close) > 1:
            tr = d.track
            if tr is None or tr.range is None:
                d.status = 'ambiguous'
                continue
            pred = tr.predict(t)
            best = min(close, key=lambda c: (abs(c.rmed - pred), c.lo))
            if abs(best.rmed - pred) > RANGE_GATE_M + RANGE_GATE_REL * pred:
                d.status = 'ambiguous'
                continue
            score = next(s for s, c in cands if c is best)
        claims.append((score, d, best))
    for _, d, c in sorted(claims, key=lambda x: (-x[0], x[1].x1)):
        if c.owner is not None:                 # a second detection over an owned cluster
            d.status = 'ambiguous'
            continue
        c.owner, d.cluster = d, c
        if c.parent is not None and c.parent.owner is None:
            c.parent.owner = d                  # explained, at least in part: not unmatched
        if c.n < MIN_BEAMS:
            d.status = 'insufficient'
        else:
            d.status, d.range_m = 'ok', c.r20


class Tracker:
    """§4.4: gated 1:1 detection-to-track assignment by bearing, an α-β filter
    on range with measured Δt, discontinuities reset the rate and bump the
    generation."""

    def __init__(self):
        self.tracks, self.next_id = [], 1
        self.created = self.reinits = 0

    @staticmethod
    def _group(c):
        return 'vru' if c in VRU else c

    def match(self, dets):
        cand = []
        for i, d in enumerate(dets):
            if d.cls in OFF_PLANE:
                continue
            for k, tr in enumerate(self.tracks):
                if self._group(d.cls) != self._group(tr.cls):
                    continue
                inter = min(d.span[1], tr.span[1]) - max(d.span[0], tr.span[0])
                iou = max(0.0, inter) / (max(d.span[1], tr.span[1]) - min(d.span[0], tr.span[0]))
                dc = abs(sum(d.span) - sum(tr.span)) / 2
                if iou >= TRACK_IOU_MIN or dc <= TRACK_GATE_RAD:
                    cand.append((-iou, dc, i, k))
        used_d, used_t = set(), set()
        for _, _, i, k in sorted(cand):
            if i not in used_d and k not in used_t:
                used_d.add(i)
                used_t.add(k)
                dets[i].track = self.tracks[k]
        for k, tr in enumerate(self.tracks):
            if k not in used_t:
                tr.misses += 1
        for d in dets:
            if d.cls not in OFF_PLANE and d.track is None:
                d.track = Track(self.next_id, d.cls, d.span)
                self.tracks.append(d.track)
                self.next_id += 1
                self.created += 1

    def update(self, dets, t):
        for d in dets:
            tr = d.track
            if tr is None:
                continue
            tr.span, tr.cls, tr.misses = d.span, d.cls, 0
            if d.range_m is None:
                continue
            z = d.range_m
            if tr.range is None or t - tr.t_range > MAX_GAP_S or \
                    abs(z - tr.predict(t)) > RANGE_GATE_M + RANGE_GATE_REL * z:
                if tr.range is not None:
                    tr.gen += 1
                    self.reinits += 1
                tr.range, tr.rate, tr.t_range, tr.n_rate = z, 0.0, t, 0
                continue
            dt = t - tr.t_range
            if dt <= 0:
                continue
            e = z - (tr.range + tr.rate * dt)
            tr.range += tr.rate * dt + ALPHA * e
            tr.rate += BETA / dt * e
            tr.t_range = t
            tr.n_rate += 1
        self.tracks = [tr for tr in self.tracks if tr.misses <= MAX_MISSES]


def closing(tr, t):
    """Constant-range-rate extrapolation, not a collision prediction (§4.4)."""
    if tr is None or tr.range is None or tr.t_range != t or tr.n_rate < MIN_RATE_UPDATES:
        return 'unknown', None
    if tr.rate < DEADBAND:
        return 'closing', tr.range / -tr.rate
    return 'not_closing', None


def fuse(sector, rows, rig, tracker):
    """One paired sweep through §4.1 after NMS. Returns (t, dets, clusters)."""
    t = (sector.t_start_ns + sector.t_end_ns) / 2e9      # measured, never 1/10 Hz
    dets = merge_riders([Det(*map(float, r[:5]), int(r[5])) for r in rows])
    for d in dets:
        d.span = rig.span(d)
    clusters = cluster_sector(sector.points)
    tracker.match(dets)
    associate(dets, clusters, t)
    tracker.update(dets, t)
    return t, dets, clusters


def _record(rec, t, skew_ns, lat, dets, clusters):
    out = []
    for d in dets:
        state, ttc = closing(d.track, t)
        tr = d.track
        out.append({'box': [round(v, 1) for v in (d.x1, d.y1, d.x2, d.y2)], 'conf': round(d.conf, 3), 'cls': d.cls,
                    'label': d.label or DRIVE_CLASSES[d.cls], 'parts': d.parts,
                    'span_deg': [round(math.degrees(v), 2) for v in d.span], 'status': d.status,
                    'range_m': None if d.range_m is None else round(d.range_m, 3),
                    'n_beams': d.cluster.n if d.cluster else 0, 'candidates': d.candidates,
                    'track': None if tr is None else [tr.id, tr.gen],
                    'rate_mps': None if tr is None or tr.range is None else round(tr.rate, 3),
                    'closing': state, 'closing_s': None if ttc is None else round(ttc, 2)})
    un = [{'span_deg': [round(math.degrees(c.lo), 2), round(math.degrees(c.hi), 2)], 'n': c.n, 'range_m': round(c.r20, 3)}
          for c in clusters if c.owner is None and c.n >= MIN_BEAMS]
    return {'rec': os.path.basename(rec.rstrip('/')), 't': round(t, 4), 'skew_ms': round(skew_ns / 1e6, 1),
            'lat_ms': lat, 'clusters': len(clusters), 'dets': out, 'unmatched': un}


def _span_iou(lo, hi, c, y):
    """Bearing-span IoU of box (lo, hi) shifted by yaw y (scalar or column) against clusters c (m, 2)."""
    l, h = lo + y, hi + y
    inter = np.clip(np.minimum(h, c[:, 1]) - np.maximum(l, c[:, 0]), 0, None)
    return inter / ((h - l) + (c[:, 1] - c[:, 0]) - inter)


def fit_yaw(samples, grid=SELFCAL_GRID):
    """samples: [(box spans at yaw 0, cluster spans)], spans (lo, hi) in radians. A box's span at yaw y
    is its yaw-0 span + y. Coarse: every y on the grid at once, mean best span IoU per box; the
    peak is broad (close boxes span 40 deg), so take the middle of its plateau. Fine: pair each box
    with its best cluster at that yaw (IoU >= SELFCAL_PAIR_IOU) and take the median centre offset,
    three times. Returns (yaw, pairs, (q25, q75) of the offsets) or None."""
    boxes = [(lo, hi, np.array(cl)) for spans, cl in samples if cl for lo, hi in spans]
    if not boxes:
        return None
    curve = np.mean([_span_iou(lo, hi, c, grid[:, None]).max(1) for lo, hi, c in boxes], 0)
    i = int(curve.argmax())
    lo = hi = i
    while lo > 0 and curve[lo - 1] >= 0.99 * curve[i]:
        lo -= 1
    while hi < len(curve) - 1 and curve[hi + 1] >= 0.99 * curve[i]:
        hi += 1
    y = float(grid[(lo + hi) // 2])
    for _ in range(3):
        off = []
        for blo, bhi, c in boxes:
            iou = _span_iou(blo, bhi, c, y)
            k = int(iou.argmax())
            if iou[k] >= SELFCAL_PAIR_IOU:
                off.append((c[k, 0] + c[k, 1]) / 2 - (blo + bhi) / 2)
        if not off:
            return None
        y = float(np.median(off))
    return y, len(off), tuple(float(q) for q in np.percentile(off, [25, 75]))


def selfcal_samples(recs, rig_dir=RIG_DIR, engine=ENGINE):
    """fit_yaw's input: per paired sweep, on-plane box spans at yaw 0 and foreground cluster spans.
    Needs something on-plane that moves (a person walking, traffic): the static scene is background."""
    import cv2
    from detector import Detector
    import calib
    rig, det = Rig(rig_dir), Detector(engine)
    rig.yaw = 0.0
    bg = calib._background(recs)      # foreground only: walls split into many clusters match any span
    samples = []
    for rec in recs:
        frames = _frames(rec)
        sectors = list(lidar.replay_sectors(rec, SELFCAL_HALF_FOV_DEG))
        pairs = camera.pair([(s.t_start_ns + s.t_end_ns) // 2 for s in sectors], [t for t, _ in frames])
        for s, (j, _) in zip(sectors, pairs):
            if j is None:
                continue
            dets = merge_riders([Det(*map(float, r[:5]), int(r[5])) for r in det(cv2.imread(frames[j][1]))])
            spans = [rig.span(d) for d in dets
                     if d.cls in ON_PLANE and d.x1 > 1 and d.x2 < rig.width - 1]   # edge-cut boxes: true width unknown
            if spans:
                samples.append((spans, [(c[0][1], c[-1][1]) for c in calib._clusters(s.points, bg)]))
    return samples


def selfcal(recs, out_dir, rig_dir=RIG_DIR, engine=ENGINE):
    """Fit YAW_OFFSET from the recordings themselves; write out_dir/{intrinsics,extrinsic}.json."""
    import shutil
    samples = selfcal_samples(recs, rig_dir, engine)
    fit = fit_yaw(samples)
    if fit is None:
        raise SystemExit('selfcal: no on-plane boxes with LiDAR clusters')
    yaw, n, (q1, q3) = fit
    report = {'yaw_offset_deg': round(math.degrees(yaw), 2), 'pairs': n,
              'offset_iqr_deg': [round(math.degrees(q1), 2), round(math.degrees(q3), 2)], 'sweeps': len(samples),
              'previous_yaw_deg': round(json.load(open(os.path.join(rig_dir, 'extrinsic.json')))['yaw_offset_deg'], 2),
              'recs': [os.path.abspath(r) for r in recs], 'method': 'selfcal: median box/foreground-cluster centre offset'}
    print(json.dumps(report))
    if n < SELFCAL_MIN_PAIRS:
        raise SystemExit(f'selfcal: REFUSED ({n} box/cluster pairs < {SELFCAL_MIN_PAIRS}: '
                         'walk in front of the rig for longer); nothing written')
    os.makedirs(out_dir, exist_ok=True)
    shutil.copy(os.path.join(rig_dir, 'intrinsics.json'), out_dir)
    json.dump(report, open(os.path.join(out_dir, 'extrinsic.json'), 'w'), indent=1)


def _frames(rec):
    with open(os.path.join(rec, 'frames.csv')) as f:
        next(f)
        rows = [line.split(',') for line in f]
    return [(int(r[1]), os.path.join(rec, 'frames', f'{int(r[0]):06d}.jpg')) for r in rows]


def _overlay(img, rig, dets, clusters, path=None):
    """Draws in place (§2.3 tick strip, unmatched clusters, boxes); writes to path if given."""
    import cv2
    jet = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], cv2.COLORMAP_JET)[:, 0]   # once, not per beam
    for c in clusters:
        for b, r in zip(np.linspace(c.lo, c.hi, c.n), c.ranges):
            u = int(round(rig.column(b)))
            if 0 <= u < img.shape[1]:
                img[img.shape[0] - 18:img.shape[0] - 3, u] = jet[min(255, int(r / 8 * 255))]
        if c.owner is None and c.n >= MIN_BEAMS:
            a, b = sorted(int(round(rig.column(x))) for x in (c.lo, c.hi))
            cv2.rectangle(img, (a, img.shape[0] - 24), (b, img.shape[0] - 20), (255, 0, 255), -1)
    for d in dets:
        ok = d.status == 'ok'
        col = (0, 200, 0) if ok else (0, 160, 255) if d.status == 'off_plane_expected' else (0, 0, 255)
        cv2.rectangle(img, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), col, 1)
        txt = f'{d.label or DRIVE_CLASSES[d.cls]} ' + (f'{d.range_m:.2f}m n{d.cluster.n}' if ok else d.status)
        if d.track:
            txt += f' #{d.track.id}.{d.track.gen}'
            if ok and d.track.n_rate >= MIN_RATE_UPDATES:
                txt += f' {d.track.rate:+.2f}m/s'
        ty = int(d.y1) - 3 if d.y1 >= 14 else int(d.y1) + 12          # a box at the top edge: label inside it
        cv2.putText(img, txt, (int(d.x1) + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)
    if path:
        cv2.imwrite(path, img)
    return img


def run(recs, out_dir, overlay_every=0, rig_dir=RIG_DIR, engine=ENGINE):
    import cv2
    from detector import Detector
    rig, det = Rig(rig_dir), Detector(engine)
    os.makedirs(out_dir, exist_ok=True)
    if overlay_every:
        os.makedirs(os.path.join(out_dir, 'overlay'), exist_ok=True)
    per, lat, sweeps, unsync, closing_n, unmatched_n = {}, [], 0, 0, 0, 0
    created = reinits = 0
    with open(os.path.join(out_dir, 'fusion.jsonl'), 'w') as log:
        for rec in recs:
            tracker = Tracker()                         # tracks never span recordings
            frames = _frames(rec)
            sectors = list(lidar.replay_sectors(rec))
            pairs = camera.pair([(s.t_start_ns + s.t_end_ns) // 2 for s in sectors], [t for t, _ in frames])
            for n, (s, (j, skew)) in enumerate(zip(sectors, pairs)):
                if j is None:                           # inside the camera's span: unsynchronized, not skipped
                    unsync += bool(frames) and frames[0][0] <= (s.t_start_ns + s.t_end_ns) // 2 <= frames[-1][0]
                    continue
                t0 = time.perf_counter()
                img = cv2.imread(frames[j][1])
                t1 = time.perf_counter()
                rows = det(img)
                t2 = time.perf_counter()
                t, dets, clusters = fuse(s, rows, rig, tracker)
                t3 = time.perf_counter()
                ms = {'decode': round((t1 - t0) * 1e3, 2), 'detect': round((t2 - t1) * 1e3, 2), 'fuse': round((t3 - t2) * 1e3, 2)}
                lat.append(ms)
                r = _record(rec, t, skew, ms, dets, clusters)
                log.write(json.dumps(r) + '\n')
                sweeps += 1
                unmatched_n += len(r['unmatched'])
                for d in r['dets']:
                    p = per.setdefault(d['label'], {'n': 0, 'status': {}, 'beams': []})
                    p['n'] += 1
                    p['status'][d['status']] = p['status'].get(d['status'], 0) + 1
                    if d['n_beams']:
                        p['beams'].append(d['n_beams'])
                    closing_n += d['closing'] == 'closing'
                if overlay_every and n % overlay_every == 0:
                    _overlay(img, rig, dets, clusters,
                             os.path.join(out_dir, 'overlay', f'{os.path.basename(rec.rstrip("/"))}_{n:05d}.jpg'))
            created += tracker.created
            reinits += tracker.reinits
    pct = lambda k, p: float(np.percentile([x[k] for x in lat], p)) if lat else float('nan')
    tot = [x['detect'] + x['fuse'] for x in lat]
    summary = {
        'recs': [os.path.abspath(r) for r in recs], 'paired_sweeps': sweeps, 'unsynchronized_sweeps': int(unsync),
        'by_class': {k: {'detections': v['n'], 'status': v['status'],
                         'none_rate': round(1 - v['status'].get('ok', 0) / v['n'], 4),
                         'mean_beams': round(float(np.mean(v['beams'])), 1) if v['beams'] else None}
                     for k, v in sorted(per.items())},
        'tracks_created': created, 'track_reinits': reinits, 'closing_reports': closing_n,
        'unmatched_clusters_per_sweep': round(unmatched_n / max(1, sweeps), 2),
        'latency_ms': {k: {'p50': pct(k, 50), 'p95': pct(k, 95)} for k in ('decode', 'detect', 'fuse')}
        | {'detect+fuse': {'p50': float(np.percentile(tot, 50)) if tot else None,
                           'p95': float(np.percentile(tot, 95)) if tot else None}},
    }
    json.dump(summary, open(os.path.join(out_dir, 'summary.json'), 'w'), indent=1)
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('run')
    p.add_argument('recs', nargs='+')
    p.add_argument('--out', required=True)
    p.add_argument('--overlay-every', type=int, default=0)
    p.add_argument('--rig', default=RIG_DIR, help='dir with intrinsics.json + extrinsic.json')
    p = sub.add_parser('selfcal', help='refit YAW_OFFSET from the scene; writes a rig dir for run --rig')
    p.add_argument('recs', nargs='+')
    p.add_argument('--out', required=True)
    p.add_argument('--rig', default=RIG_DIR, help='source of intrinsics.json (and the previous yaw, reported)')
    a = ap.parse_args()
    if a.cmd == 'selfcal':
        selfcal(a.recs, a.out, a.rig)
    else:
        run(a.recs, a.out, a.overlay_every, a.rig)


if __name__ == '__main__':
    main()
