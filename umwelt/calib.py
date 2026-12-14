"""§2.1 intrinsics from a recorded checkerboard: frames/*.jpg of a camera.py recording.

    python3 calib.py intrinsics <run> [<run> ...] --square-mm 19.33 --out /ssd/umwelt/rig/intrinsics.json
"""
import argparse
import glob
import json
import math
import os

import cv2
import numpy as np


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
        rms, K, dist, rv, tv = cv2.calibrateCamera([obj] * len(views), [c for _, c in views], size, None, None)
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('intrinsics')
    p.add_argument('log_dirs', nargs='+')
    p.add_argument('--square-mm', type=float, required=True)
    p.add_argument('--out', required=True)
    a = ap.parse_args()
    intrinsics(a.log_dirs, a.out, a.square_mm)


if __name__ == '__main__':
    main()
