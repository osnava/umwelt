"""§2.1 intrinsics from a recorded checkerboard, and §2.2 YAW_OFFSET from a
thin vertical object placed at several spots across the FOV. Inputs are
camera.py recordings.

    python3 calib.py intrinsics <run> [<run> ...] --square-mm 19.33 --out /ssd/umwelt/rig/intrinsics.json
    python3 calib.py verify --intrinsics ... --extrinsic /ssd/umwelt/rig/extrinsic.json --out <dir> <run> ...
    python3 calib.py yaw --intrinsics /ssd/umwelt/rig/intrinsics.json <run> [<run> ...] [--background <empty-scene-run>]
"""
import argparse
import glob
import json
import math
import os

import cv2
import numpy as np

import lidar


def intrinsics(log_dirs, out, square_mm, cols=9, rows=6, step=2, max_views=60):
    files = [f for d in log_dirs for f in sorted(glob.glob(os.path.join(d, 'frames', '*.jpg')))[::step]]
    obj = np.zeros((cols * rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
    found, size = [], None
    for f in files:
        g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        size = g.shape[::-1]
        ok, c = cv2.findChessboardCornersSB(g, (cols, rows), flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
        if ok:
            found.append((f, c.reshape(-1, 2)))
    if len(found) < 10:
        raise SystemExit(f'only {len(found)} board views found in {len(files)} frames')

    # Spread views over the image: bin each board's centroid into a 4x3 grid and
    # its size into near/far, then take views round-robin across the bins.
    # ponytail: greedy bin round-robin, not an optimal view planner.
    bins = {}
    for f, c in found:
        cx, cy = c.mean(0)
        span = np.ptp(c[:, 0])
        key = (int(4 * cx / size[0]), int(3 * cy / size[1]), span > size[0] / 3)
        bins.setdefault(key, []).append((f, c))
    picked = []
    while len(picked) < max_views and any(bins.values()):
        for k in list(bins):
            if bins[k]:
                lst = bins[k]
                picked.append(lst.pop(len(lst) // 2))
    picked = picked[:max_views]

    def solve(views):
        # k3 fixed at 0 (2026-12-13): the free 5-term fit paid k2 +0.70 against
        # k3 -1.20 for 0.015 px less RMS; that pair bends hard outside the corners'
        # coverage. After YAW_OFFSET, the two models' bearings agree within ~0.15 deg.
        rms, K, dist, rv, tv = cv2.calibrateCamera([obj] * len(views), [c for _, c in views], size, None, None,
                                                   flags=cv2.CALIB_FIX_K3)
        errs = [float(np.sqrt(np.mean(np.sum(
            (cv2.projectPoints(obj, r, t, K, dist)[0].reshape(-1, 2) - c) ** 2, 1))))
            for (_, c), r, t in zip(views, rv, tv)]
        return rms, K, dist.ravel(), errs

    rms, K, dist, errs = solve(picked)
    keep = [v for v, e in zip(picked, errs) if e <= 2 * np.median(errs)]   # one outlier pass
    if len(keep) < len(picked):
        rms, K, dist, errs = solve(keep)
        picked = keep

    # Image coverage by detected corners: 8x6 cells; edges matter for distortion.
    cells = {(int(8 * x / size[0]), int(6 * y / size[1])) for _, c in picked for x, y in c}
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    res = {
        'source': [os.path.abspath(d) for d in log_dirs], 'image_size': list(size), 'board': [cols, rows],
        'square_mm': square_mm, 'frames_scanned': len(files), 'views_found': len(found),
        'views_used': len(picked), 'rms_px': rms,
        'view_err_px_median_max': [float(np.median(errs)), float(max(errs))],
        'coverage_cells_of_48': len(cells),
        'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy, 'dist_k1_k2_p1_p2_k3': dist.tolist(),
        'hfov_deg': math.degrees(2 * math.atan(size[0] / 2 / fx)),
        'vfov_deg': math.degrees(2 * math.atan(size[1] / 2 / fy)),
        'dfov_deg': math.degrees(2 * math.atan(math.hypot(*size) / 2 / math.sqrt(fx * fy))),
        'views': [f for f, _ in picked],
    }
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'w') as f:
        json.dump(res, f, indent=1)
    # Undistorted check image: straight edges must come out straight.
    img = cv2.imread(picked[0][0])
    und = cv2.undistort(img, K, dist)
    cv2.imwrite(os.path.splitext(out)[0] + '_undistort_check.jpg', np.vstack([img, und]))
    print(json.dumps({k: v for k, v in res.items() if k != 'views'}, indent=1))


def _frames(log_dir):
    """[(host_monotonic_ns, path)] from frames.csv."""
    with open(os.path.join(log_dir, 'frames.csv')) as f:
        next(f)
        return [(int(r.split(',')[1]), os.path.join(log_dir, 'frames', f'{int(r.split(",")[0]):06d}.jpg')) for r in f]


def _median_image(paths, n=31):
    step = max(1, len(paths) // n)
    return np.median([cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in paths[::step][:n]], axis=0).astype(np.uint8)


BIN_DEG = 0.5
CAL_HALF_FOV_DEG = 60.0     # wider than the camera so the sector edge never clips the object


def _bin(bearing_rad):
    return round(math.degrees(bearing_rad) / BIN_DEG)


def _background(log_dirs, pct=80):
    """bearing bin -> far-edge range (m): the 80th percentile, so an object that
    visits a bearing only briefly (one placement) drops out of the background."""
    bins = {}
    for d in log_dirs:
        for s in lidar.replay_sectors(d, CAL_HALF_FOV_DEG):
            for b, r, _ in s.points:
                bins.setdefault(_bin(b), []).append(r)
    return {k: float(np.percentile(v, pct)) for k, v in bins.items()}


def _clusters(points, bg, margin_m=0.15):
    """Returns nearer than the background, grouped by contiguous bins (1-bin gaps allowed)."""
    near = sorted((_bin(b), b, r) for b, r, _ in points if r < bg.get(_bin(b), 99.0) - margin_m)
    out, cur = [], []
    for k, b, r in near:
        if cur and k > cur[-1][0] + 2:
            out.append(cur)
            cur = []
        cur.append((k, b, r))
    return [c for c in out + ([cur] if cur else []) if len(c) >= 5]   # fewer: edge flicker (a 9 cm bottle at 3 m gives ~10)


def placements(bg, log_dir, max_width_deg=10.0, min_sectors=30, still_deg=0.5, gate_deg=45.0):
    """Stretches of >= min_sectors where the LiDAR sees exactly one small new object,
    holding still: [(t0_ns, t1_ns, bearing_rad, range_m, left_rad, right_rad)]. Wide clusters (the
    operator standing beside the rig) are ignored, not disqualifying."""
    clean = []
    for s in lidar.replay_sectors(log_dir, CAL_HALF_FOV_DEG):
        # The camera spans roughly +-30 deg around a yaw of a few degrees: clusters
        # beyond gate_deg are the operator or clutter, never a usable placement.
        small = [c for c in _clusters(s.points, bg) if math.degrees(c[-1][1] - c[0][1]) <= max_width_deg
                 and abs(math.degrees(np.median([b for _, b, _ in c]))) <= gate_deg]
        ok = len(small) == 1
        c = small[0] if ok else None
        clean.append((s.t_start_ns, s.t_end_ns,
                      float(np.median([b for _, b, _ in c])) if ok else None,
                      float(np.median([r for _, _, r in c])) if ok else None,
                      max(b for _, b, _ in c) if ok else None, min(b for _, b, _ in c) if ok else None))
    out, seg = [], []

    def close():
        if len(seg) >= min_sectors:
            out.append((seg[0][0], seg[-1][1]) + tuple(float(np.median([x[k] for x in seg])) for k in (2, 3, 4, 5)))

    for c in clean:
        if c[2] is not None and (not seg or abs(math.degrees(c[2] - seg[0][2])) <= still_deg):
            seg.append(c)
        else:
            close()
            seg = [c] if c[2] is not None else []
    close()
    merged = []                     # one spot interrupted by the operator = one placement
    for p in out:
        q = merged[-1] if merged else None
        if q and abs(math.degrees(p[2] - q[2])) <= still_deg and abs(p[3] - q[3]) <= 0.05:
            merged[-1] = (q[0], p[1]) + q[2:]
        else:
            merged.append(p)
    return merged


def _object_column(bg_img, img, thresh=30, top_frac=0.3, min_area=100):
    """(u, v, width, u_left, u_right) of the object: centroid of its upper end, and
    its side edges (median per-row extremes over the blob's lower half, the
    bottle body the LiDAR plane crosses). The changed pixels of a placement
    are a vertical stack (stand, box, object) that a dark box can split into
    blobs: take the topmost blob overlapping the largest one's columns, then the
    centroid of its top part."""
    mask = (cv2.absdiff(img, bg_img) > thresh).astype(np.uint8)
    # 7x7 opening: removes the 1-5 px edge streaks that the camera's uncontrollable
    # gain leaves along door frames; the object is >= 25 px wide at 3 m.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x0, x1 = st[big, cv2.CC_STAT_LEFT], st[big, cv2.CC_STAT_LEFT] + st[big, cv2.CC_STAT_WIDTH]
    stack = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= min_area
             and st[k, cv2.CC_STAT_LEFT] < x1 and st[k, cv2.CC_STAT_LEFT] + st[k, cv2.CC_STAT_WIDTH] > x0]
    ys, xs = np.nonzero(lab == min(stack, key=lambda k: st[k, cv2.CC_STAT_TOP]))
    sel = ys <= ys.min() + max(8, int(top_frac * (ys.max() - ys.min())))
    body = [(xs[ys == y].min(), xs[ys == y].max()) for y in np.unique(ys[ys >= (ys.min() + ys.max()) / 2])]
    return (float(xs[sel].mean()), float(ys[sel].mean()), int(np.ptp(xs[sel]) + 1),
            float(np.median([a for a, _ in body])) - 0.5, float(np.median([b for _, b in body])) + 0.5)


def yaw(intr_path, bg_run, runs, out=None, check_yaw=None):
    """Fit bearing_ccw = -atan(x_undistorted) + YAW_OFFSET on alternate placements,
    validate on the rest. Sign gate: LiDAR-vs-camera slope ~ +1 (mirrored = -1).
    bg_run None: the placements run is its own background (far-edge ranges,
    per-pixel median), as the object stays only briefly at each spot.
    runs: one continuous recording, or one short recording per spot."""
    intr = json.load(open(intr_path))
    K = np.array([[intr['fx'], 0, intr['cx']], [0, intr['fy'], intr['cy']], [0, 0, 1]])
    dist = np.array(intr['dist_k1_k2_p1_p2_k3'])
    bg = _background([bg_run] if bg_run else runs)
    spots, held = [], []
    for run in runs:
        frames = _frames(run)
        for t0, t1, b, r, el, er in placements(bg, run):
            spots.append((t0, t1, b, r, el, er, run, frames[0][0]))
            held.append([q for t, q in frames if t0 <= t <= t1])
    bg_img = _median_image([q for _, q in _frames(bg_run)]) if bg_run else None
    rows = []
    for (t0, t1, b, r, el, er, run, tr0), paths in zip(spots, held):
        # Self-background: the median of the OTHER spots' frames, where this spot is empty.
        others = [q for h in held if h is not paths for q in h[::max(1, len(h) // 5)][:5]]
        if bg_img is None and not others:
            print(f'placement at {math.degrees(b):.1f} deg: no other spot to use as image background')
            continue
        ref = bg_img if bg_img is not None else _median_image(others)
        im = _object_column(ref, _median_image(paths)) if paths else None
        if im is None:
            print(f'placement at {math.degrees(b):.1f} deg: not found in the image')
            continue
        x, xl, xr = cv2.undistortPoints(np.array([[[im[0], im[1]], [im[3], im[1]], [im[4], im[1]]]], np.float32),
                                        K, dist).reshape(-1, 2)[:, 0]
        rows.append({'run': os.path.basename(run), 't_s': (t0 - tr0) / 1e9, 'hold_s': (t1 - t0) / 1e9, 'lidar_deg': math.degrees(b),
                     'range_m': r, 'u': im[0], 'v': im[1], 'u_width': im[2], 'cam_deg': math.degrees(-math.atan(x)),
                     'lidar_left_deg': math.degrees(el), 'lidar_right_deg': math.degrees(er),
                     'cam_left_deg': math.degrees(-math.atan(xl)), 'cam_right_deg': math.degrees(-math.atan(xr)),
                     'frame': os.path.basename(paths[len(paths) // 2])})
    if len(rows) < 3:
        for r in rows:
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}))
        raise SystemExit(f'only {len(rows)} placements found; need 3+')
    cam = np.array([r['cam_deg'] for r in rows])
    lid = np.array([r['lidar_deg'] for r in rows])
    slope = float(np.polyfit(cam, lid, 1)[0])
    fit, val = rows[0::2], rows[1::2]
    off = float(np.mean([r['lidar_deg'] - r['cam_deg'] for r in fit]))
    for r in rows:
        r['set'] = 'fit' if any(r is f for f in fit) else 'validate'
        r['residual_deg'] = r['lidar_deg'] - (r['cam_deg'] + off)
        r['residual_px'] = math.radians(r['residual_deg']) * intr['fx']
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}))
    vres = sorted(abs(r['residual_deg']) for r in val)
    # Validation done on the withheld half; the final value uses every placement.
    off_all = float(np.mean(lid - cam))
    loo = sorted(abs((lid[i] - cam[i]) - np.mean(np.delete(lid - cam, i))) for i in range(len(rows)))
    # §2.3: both side edges of each placement, projected with a yaw fitted WITHOUT it
    # (check_yaw: a yaw from other recordings, for a fully independent check).
    for i, r in enumerate(rows):
        o = check_yaw if check_yaw is not None else float(np.mean(np.delete(lid - cam, i)))
        r['edge_residual_deg'] = [r['lidar_left_deg'] - r['cam_left_deg'] - o, r['lidar_right_deg'] - r['cam_right_deg'] - o]
    ed = np.array([e for r in rows for e in r['edge_residual_deg']])
    ea = np.abs(ed)
    edges = {'n': len(ed), 'abs_deg_median_p95_max': [float(np.median(ea)), float(np.percentile(ea, 95)), float(ea.max())],
             'abs_px_median_p95_max': [float(np.radians(v) * intr['fx']) for v in (np.median(ea), np.percentile(ea, 95), ea.max())],
             'abs_rad_median_p95_max': [float(np.radians(v)) for v in (np.median(ea), np.percentile(ea, 95), ea.max())],
             'signed_deg_mean_left_right': [float(np.mean(ed[0::2])), float(np.mean(ed[1::2]))],
             'tolerance_p95_deg': 1.0}
    edges['gate'] = 'pass' if edges['abs_deg_median_p95_max'][1] <= 1.0 else 'FAIL'
    res = {'model': 'bearing_ccw = -atan(x_undistorted) + yaw_offset', 'intrinsics': os.path.abspath(intr_path),
           'runs': [os.path.abspath(r) for r in runs], 'placements': len(rows),
           'sign_gate_slope': slope, 'sign_gate': 'pass' if 0.8 < slope < 1.2 else 'FAIL',
           'yaw_offset_fit_half_deg': off,
           'validate_abs_residual_deg_median_max': [float(np.median(vres)), vres[-1]],
           'yaw_offset_deg': off_all, 'loo_abs_residual_deg_median_max': [float(np.median(loo)), loo[-1]],
           'verify_2_3_heldout_edges': edges,
           'rows': rows}
    print(json.dumps({k: v for k, v in res.items() if k not in ('rows', 'runs')}))
    if out:
        with open(out, 'w') as f:
            json.dump(res, f, indent=1)


def verify(intr_path, ext_path, runs, out_dir, tol_deg=1.0, jump_m=0.5, win_px=30, band=(60, 300)):
    """§2.3: LiDAR depth edges (adjacent returns whose range jumps > jump_m)
    projected into the paired, undistorted frame must land on an image edge.
    Residual = strongest vertical image edge within +-win_px minus the projection.
    Also writes tick-strip overlays."""
    import camera
    intr, ext = json.load(open(intr_path)), json.load(open(ext_path))
    K = np.array([[intr['fx'], 0, intr['cx']], [0, intr['fy'], intr['cy']], [0, 0, 1]])
    dist = np.array(intr['dist_k1_k2_p1_p2_k3'])
    fx, cx, yaw_rad = intr['fx'], intr['cx'], math.radians(ext['yaw_offset_deg'])
    os.makedirs(out_dir, exist_ok=True)
    res, missed, sweeps = [], 0, 0

    def col(bearing):             # inverse of bearing_ccw = -atan((u - cx) / fx) + yaw, undistorted
        return cx - fx * math.tan(bearing - yaw_rad)

    for run in runs:
        frames = _frames(run)
        sectors = list(lidar.replay_sectors(run, CAL_HALF_FOV_DEG))
        pairs = camera.pair([(s.t_start_ns + s.t_end_ns) // 2 for s in sectors], [t for t, _ in frames])
        for n, (s, (j, _)) in enumerate(zip(sectors, pairs)):
            if j is None:
                continue
            sweeps += 1
            img = cv2.undistort(cv2.imread(frames[j][1]), K, dist)
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
            prof = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))[band[0]:band[1]].mean(0)
            pts = sorted((b, r) for b, r, _ in s.points)
            edges = [((a[0] + b[0]) / 2, min(a[1], b[1])) for a, b in zip(pts, pts[1:])
                     if b[0] - a[0] < math.radians(0.5) and abs(b[1] - a[1]) > jump_m]
            for e, er in edges:
                u = col(e)
                if not win_px <= u < img.shape[1] - win_px:
                    continue
                lo = int(round(u)) - win_px
                w = prof[lo:lo + 2 * win_px + 1]
                if w.max() < 2 * np.median(prof):
                    missed += 1
                    continue
                d = lo + int(np.argmax(w)) - u
                res.append((d, math.degrees(math.atan2(d, fx)), er))
            if n % 50 == 0:          # tick strip: every return at its projected column, colour = range
                for b, r in pts:
                    u = int(round(col(b)))
                    if 0 <= u < img.shape[1]:
                        c = cv2.applyColorMap(np.uint8([[min(255, int(r / 4 * 255))]]), cv2.COLORMAP_JET)[0, 0]
                        cv2.line(img, (u, 330), (u, 350), tuple(int(x) for x in c), 1)
                for e, _ in edges:
                    u = int(round(col(e)))
                    cv2.line(img, (u, band[0]), (u, band[1]), (0, 0, 255), 1)
                cv2.imwrite(os.path.join(out_dir, f'{os.path.basename(run)}_{n:04d}.jpg'), img)
    px = np.abs([d for d, _, _ in res])
    deg = np.abs([a for _, a, _ in res])
    out = {'tolerance_p95_deg': tol_deg, 'runs': len(runs), 'sweeps': sweeps, 'edges': len(res), 'edges_without_image_edge': missed,
           'residual_px_median_p95_max': [float(np.median(px)), float(np.percentile(px, 95)), float(px.max())],
           'residual_rad_median_p95_max': [float(np.radians(np.median(deg))), float(np.radians(np.percentile(deg, 95))), float(np.radians(deg.max()))],
           'residual_deg_median_p95_max': [float(np.median(deg)), float(np.percentile(deg, 95)), float(deg.max())],
           'signed_px_median': float(np.median([d for d, _, _ in res])),
           # parallax check: a lateral camera offset shows as signed residual changing with range
           'signed_px_median_by_range_m': {f'{lo}-{hi}': [float(np.median(v)), len(v)] for lo, hi in ((0, 1.2), (1.2, 2), (2, 3), (3, 99))
                                           for v in [[d for d, _, r in res if lo <= r < hi]] if v}}
    out['gate'] = 'pass' if out['residual_deg_median_p95_max'][1] <= tol_deg else 'FAIL'
    with open(os.path.join(out_dir, 'verify.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('intrinsics')
    p.add_argument('log_dirs', nargs='+')
    p.add_argument('--square-mm', type=float, required=True)
    p.add_argument('--out', required=True)
    p = sub.add_parser('yaw')
    p.add_argument('--intrinsics', required=True)
    p.add_argument('--background', help='empty-scene run; default: the placements run itself')
    p.add_argument('runs', nargs='+')
    p.add_argument('--out')
    p.add_argument('--check-yaw', type=float, help='score edges with this fixed yaw (deg) instead of leave-one-out')
    p = sub.add_parser('verify')
    p.add_argument('--intrinsics', required=True)
    p.add_argument('--extrinsic', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('runs', nargs='+')
    a = ap.parse_args()
    if a.cmd == 'intrinsics':
        intrinsics(a.log_dirs, a.out, a.square_mm)
    elif a.cmd == 'yaw':
        yaw(a.intrinsics, a.background, a.runs, a.out, a.check_yaw)
    else:
        verify(a.intrinsics, a.extrinsic, a.runs, a.out)


if __name__ == '__main__':
    main()
