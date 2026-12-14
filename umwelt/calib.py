"""§2.1 intrinsics from a recorded checkerboard, and §2.2 YAW_OFFSET from a
thin vertical object placed at several spots across the FOV. Inputs are
camera.py recordings.

    python3 calib.py intrinsics <run> [<run> ...] --square-mm 19.33 --out /ssd/umwelt/rig/intrinsics.json
    python3 calib.py yaw --intrinsics /ssd/umwelt/rig/intrinsics.json --background <run> <placement-run> ...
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


def _median_frame(log_dir, n=15):
    files = sorted(glob.glob(os.path.join(log_dir, 'frames', '*.jpg')))
    files = files[len(files) // 4:][:n]      # skip the first quarter (settling, hands leaving)
    return np.median([cv2.imread(f, cv2.IMREAD_GRAYSCALE) for f in files], axis=0).astype(np.uint8)


def _lidar_bins(log_dir, bin_deg=0.5):
    """bearing bin -> list of ranges (m), over every sector in the recording."""
    bins = {}
    for s in lidar.replay_sectors(log_dir):
        for b, r, _ in s.points:
            bins.setdefault(round(math.degrees(b) / bin_deg), []).append(r)
    return bins


def _object_lidar(bg, run, bin_deg=0.5, margin_m=0.15):
    """Median bearing/range of returns nearer than the background, largest contiguous cluster."""
    near = {}
    for k, rs in _lidar_bins(run, bin_deg).items():
        r = float(np.median(rs))
        if k not in bg or r < np.median(bg[k]) - margin_m:
            near[k] = r
    runs, cur = [], []
    for k in sorted(near):
        if cur and k != cur[-1] + 1:
            runs.append(cur)
            cur = []
        cur.append(k)
    if cur:
        runs.append(cur)
    if not runs:
        return None
    best = max(runs, key=len)
    return (math.radians(float(np.median(best)) * bin_deg), float(np.median([near[k] for k in best])), len(best))


def _object_column(bg_img, img, thresh=30):
    """Centroid (u, v) of the changed pixels in the widest-mass column band."""
    mask = cv2.absdiff(img, bg_img) > thresh
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    col = mask.sum(0)
    if col.max() == 0:
        return None
    on = col > 0.3 * col.max()
    runs, start = [], None
    for u, v in enumerate(np.append(on, False)):
        if v and start is None:
            start = u
        elif not v and start is not None:
            runs.append((start, u))
            start = None
    a, b = max(runs, key=lambda r: col[r[0]:r[1]].sum())
    ys, xs = np.nonzero(mask[:, a:b])
    return float(xs.mean() + a), float(ys.mean()), b - a


def yaw(intr_path, bg_run, runs):
    """Fit bearing_ccw = -atan(x_undistorted) + YAW_OFFSET; sign gate = slope ~ +1."""
    intr = json.load(open(intr_path))
    K = np.array([[intr['fx'], 0, intr['cx']], [0, intr['fy'], intr['cy']], [0, 0, 1]])
    dist = np.array(intr['dist_k1_k2_p1_p2_k3'])
    bg_l, bg_i = _lidar_bins(bg_run), _median_frame(bg_run)
    rows = []
    for run in runs:
        lo, im = _object_lidar(bg_l, run), _object_column(bg_i, _median_frame(run))
        if lo is None or im is None:
            print(f'{run}: object not found (lidar={lo}, image={im})')
            continue
        x = cv2.undistortPoints(np.array([[[im[0], im[1]]]], np.float32), K, dist).ravel()[0]
        rows.append({'run': os.path.basename(run), 'lidar_deg': math.degrees(lo[0]), 'range_m': lo[1],
                     'lidar_bins': lo[2], 'u': im[0], 'v': im[1], 'u_width': im[2],
                     'cam_deg': math.degrees(-math.atan(x))})
    cam = np.array([r['cam_deg'] for r in rows])
    lid = np.array([r['lidar_deg'] for r in rows])
    slope = float(np.polyfit(cam, lid, 1)[0]) if len(rows) > 1 else float('nan')
    fit, val = rows[0::2], rows[1::2]                 # alternate placements: fit / withheld
    off = float(np.mean([r['lidar_deg'] - r['cam_deg'] for r in fit]))
    for r in rows:
        r['residual_deg'] = r['lidar_deg'] - (r['cam_deg'] + off)
        r['residual_px'] = r['residual_deg'] * math.pi / 180 * intr['fx']
        r['set'] = 'fit' if r in fit else 'validate'
    for r in rows:
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}))
    vres = [abs(r['residual_deg']) for r in val]
    print(json.dumps({'placements': len(rows), 'sign_gate_slope': slope, 'sign_gate': 'pass' if 0.8 < slope < 1.2 else 'FAIL',
                      'yaw_offset_deg': off,
                      'validate_abs_residual_deg_median_max': [float(np.median(vres)), max(vres)] if vres else None}))
    return rows, off, slope


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('intrinsics')
    p.add_argument('log_dirs', nargs='+')
    p.add_argument('--square-mm', type=float, required=True)
    p.add_argument('--out', required=True)
    p = sub.add_parser('yaw')
    p.add_argument('--intrinsics', required=True)
    p.add_argument('--background', required=True)
    p.add_argument('runs', nargs='+')
    a = ap.parse_args()
    if a.cmd == 'intrinsics':
        intrinsics(a.log_dirs, a.out, a.square_mm)
    else:
        yaw(a.intrinsics, a.background, a.runs)


if __name__ == '__main__':
    main()
