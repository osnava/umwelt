"""§3 detector: yolo11n on bare TensorRT (ctypes libcudart; no torch, no
ultralytics in the perception process), the §3.3 class filter, and the tools
for the §3.2 / §3.4 gates.

    python3 detector.py coco  --engine E --out preds.json      # val2017, val settings, all 80 classes
    python3 detector.py score preds.json                       # pycocotools: throwaway container only
    python3 detector.py video --engine E --src /ssd/ny_streets.mp4 --out DIR   # latency, memory, dets
    python3 detector.py loop  --engine E --src V --seconds S --log L.jsonl     # paced load, co-residency
    python3 detector.py reference --onnx O --out DIR           # ultralytics on DIR/src: container only
    python3 detector.py parity DIR                             # dets.json vs ref.json

Boxes are rows [x1, y1, x2, y2, conf, cls] in the source frame's pixels, top-left
origin, x to the right — still distorted: undistort u before the bearing
lookup (§2.1).
"""
import argparse
import ctypes
import glob
import json
import os
import struct
import time

import cv2
import numpy as np

DRIVE_CLASSES = {
    0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus',
    6: 'train', 7: 'truck', 9: 'traffic light', 10: 'fire hydrant',
    11: 'stop sign', 12: 'parking meter',
    16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow',
}
ON_PLANE = {0, 1, 2, 3, 5, 6, 7, 16, 17, 18, 19}    # expect a lidar return
OFF_PLANE = {9, 11, 12}                              # expect None — that is correct
CONF = {9: 0.20, 11: 0.25}                           # traffic light, stop sign
CONF_DEFAULT = 0.35
IOU = 0.7                   # ultralytics predict/val default
MAX_DET = 300
MAX_NMS = 30000             # ultralytics: candidates into NMS, highest scores first
PAD = 114

COCO_DIR = '/ssd/datasets/coco'
# ultralytics' 80 -> COCO's 91 category ids
COCO91 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28,
          31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
          56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
          85, 86, 87, 88, 89, 90]


def letterbox(img, shape):
    """Ultralytics LetterBox(auto=False): scale to fit, centre, pad 114; BGR->RGB,
    NCHW float32 /255. Returns the blob, the gain and the (left, top) padding."""
    h0, w0 = img.shape[:2]
    H, W = shape
    r = min(H / h0, W / w0)
    w, h = int(round(w0 * r)), int(round(h0 * r))
    if (w, h) != (w0, h0):
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
    top, left = int(round((H - h) / 2 - 0.1)), int(round((W - w) / 2 - 0.1))
    canvas = np.full((H, W, 3), PAD, np.uint8)
    canvas[top:top + h, left:left + w] = img
    return np.ascontiguousarray(canvas[None, :, :, ::-1].transpose(0, 3, 1, 2)).astype(np.float32) / 255, r, (left, top)


def decode(out, gain, pad, shape0, conf=CONF, default=CONF_DEFAULT, classes=DRIVE_CLASSES,
           iou=IOU, max_det=MAX_DET, multi_label=False):
    """(1, 4+nc, N) raw head -> rows [x1 y1 x2 y2 conf cls] in source pixels.
    Per-class thresholds and the class filter apply before class-aware NMS."""
    p = out[0].T
    scores = p[:, 4:]
    if multi_label:                                   # val only: one candidate per (anchor, class)
        i, c = np.nonzero(scores > default)
    else:
        i, c = np.arange(len(p)), scores.argmax(1)
    s = scores[i, c]
    thr = np.array([conf.get(k, default) for k in range(scores.shape[1])], np.float32)
    keep = s > thr[c]
    if classes is not None:
        keep &= np.isin(c, list(classes))
    i, c, s = i[keep], c[keep], s[keep]
    if len(s) > MAX_NMS:
        top = np.argsort(-s)[:MAX_NMS]
        i, c, s = i[top], c[top], s[top]
    xywh = p[i, :4].copy()
    xywh[:, :2] -= xywh[:, 2:] / 2                    # centre -> top-left, still letterbox space
    k = cv2.dnn.NMSBoxesBatched(xywh.tolist(), s.tolist(), c.tolist(), 0.0, iou, top_k=max_det)
    k = np.asarray(k, int).reshape(-1)
    h0, w0 = shape0
    x1 = np.clip((xywh[k, 0] - pad[0]) / gain, 0, w0)
    y1 = np.clip((xywh[k, 1] - pad[1]) / gain, 0, h0)
    x2 = np.clip((xywh[k, 0] + xywh[k, 2] - pad[0]) / gain, 0, w0)
    y2 = np.clip((xywh[k, 1] + xywh[k, 3] - pad[1]) / gain, 0, h0)
    return np.column_stack([x1, y1, x2, y2, s[k], c[k]]).astype(np.float32)


def _cudart():
    try:
        return ctypes.CDLL('libcudart.so.12')
    except OSError:
        return ctypes.CDLL('/usr/local/cuda/lib64/libcudart.so.12')


class Detector:
    """One engine, one execution context: call it from one thread only — the
    single inference owner (FIELD_NOTES #15)."""

    def __init__(self, path):
        import tensorrt as trt
        data = open(path, 'rb').read()
        n = struct.unpack('<I', data[:4])[0]
        if data[4:5] == b'{' and n < len(data):      # ultralytics metadata header (§3.4): strip it
            data = data[4 + n:]
        self.runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = self.runtime.deserialize_cuda_engine(data)
        self.ctx = self.engine.create_execution_context()
        self.cuda = _cudart()
        self.io = {}
        for t in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(t)
            host = np.zeros(tuple(self.engine.get_tensor_shape(name)), trt.nptype(self.engine.get_tensor_dtype(name)))
            ptr = ctypes.c_void_p()
            self._check(self.cuda.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(host.nbytes)), 'cudaMalloc')
            self.ctx.set_tensor_address(name, ptr.value)
            is_input = self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
            self.io[name] = (ptr, host, is_input)
            if is_input:
                self.shape = host.shape[2:]          # (H, W)

    @staticmethod
    def _check(rc, what):
        if rc != 0:
            raise RuntimeError(f'{what} -> cudaError {rc}')

    def infer(self, blob):
        for ptr, host, is_input in self.io.values():
            if is_input:
                self._check(self.cuda.cudaMemcpy(ptr, blob.ctypes.data_as(ctypes.c_void_p),
                                                 ctypes.c_size_t(host.nbytes), 1), 'H2D')
        if not self.ctx.execute_async_v3(0):
            raise RuntimeError('execute_async_v3 failed')
        outs = []
        for ptr, host, is_input in self.io.values():
            if not is_input:                          # legacy default stream: waits for the kernels
                self._check(self.cuda.cudaMemcpy(host.ctypes.data_as(ctypes.c_void_p), ptr,
                                                 ctypes.c_size_t(host.nbytes), 2), 'D2H')
                outs.append(host)
        return outs[0]

    def __call__(self, bgr, **kw):
        blob, gain, pad = letterbox(bgr, self.shape)
        return decode(self.infer(blob), gain, pad, bgr.shape[:2], **kw)


def _meminfo(key, path='/proc/meminfo'):
    with open(path) as f:
        for line in f:
            if line.startswith(key):
                return int(line.split()[1]) // 1024


def _pct(xs, p):
    return float(np.percentile(xs, p)) if len(xs) else float('nan')


def coco(engine, out):
    det = Detector(engine)
    res, t = [], time.perf_counter()
    files = sorted(glob.glob(f'{COCO_DIR}/images/val2017/*.jpg'))
    for f in files:
        img = cv2.imread(f)
        iid = int(os.path.basename(f)[:-4])
        for x1, y1, x2, y2, s, c in det(img, conf={}, default=0.001, classes=None, multi_label=True):
            res.append({'image_id': iid, 'category_id': COCO91[int(c)], 'score': round(float(s), 5),
                        'bbox': [round(float(x1), 2), round(float(y1), 2), round(float(x2 - x1), 2), round(float(y2 - y1), 2)]})
    json.dump(res, open(out, 'w'))
    print(f'{len(files)} images, {len(res)} detections, {time.perf_counter() - t:.0f} s -> {out}')


def score(preds, ann=f'{COCO_DIR}/annotations/instances_val2017.json'):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt = COCO(ann)
    e = COCOeval(gt, gt.loadRes(preds), 'bbox')
    e.evaluate()
    e.accumulate()
    e.summarize()
    print(f'RESULT {preds}: mAP50-95 {e.stats[0]:.4f}  mAP50 {e.stats[1]:.4f}')


def video(engine, src, out_dir, n=200, annotate=16):
    """Sample n frames across src, save them losslessly (the parity reference
    reads the same pixels), then time pre / infer / post per frame and the
    process's system memory cost (MemAvailable delta, §3.4)."""
    os.makedirs(f'{out_dir}/src', exist_ok=True)
    os.makedirs(f'{out_dir}/ann', exist_ok=True)
    cap = cv2.VideoCapture(src)
    step = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // n)
    frames = {}
    for k in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, k * step)
        ok, f = cap.read()
        if ok:
            name = f'{k * step:06d}'
            cv2.imwrite(f'{out_dir}/src/{name}.png', f)
            frames[name] = f
    a0 = _meminfo('MemAvailable:')
    det = Detector(engine)
    a1 = _meminfo('MemAvailable:')
    first = next(iter(frames.values()))
    for _ in range(20):                               # warm-up
        det(first)
    pre, inf, post, dets = [], [], [], {}
    for name, f in frames.items():
        t0 = time.perf_counter()
        blob, gain, pad = letterbox(f, det.shape)
        t1 = time.perf_counter()
        out = det.infer(blob)
        t2 = time.perf_counter()
        d = decode(out, gain, pad, f.shape[:2])
        t3 = time.perf_counter()
        pre.append(t1 - t0); inf.append(t2 - t1); post.append(t3 - t2)
        dets[name] = d.round(2).tolist()
    a2 = _meminfo('MemAvailable:')
    tot = [a + b + c for a, b, c in zip(pre, inf, post)]
    lat = {k: {'p50': _pct(v, 50) * 1e3, 'p95': _pct(v, 95) * 1e3, 'max': max(v) * 1e3}
           for k, v in (('pre', pre), ('infer', inf), ('post', post), ('total', tot))}
    mem = {'avail_before_mb': a0, 'system_cost_after_load_mb': a0 - a1, 'system_cost_after_run_mb': a0 - a2,
           'rss_mb': _meminfo('VmRSS:', '/proc/self/status'), 'hwm_mb': _meminfo('VmHWM:', '/proc/self/status')}
    counts = {}
    for d in dets.values():
        for row in d:
            counts[DRIVE_CLASSES[int(row[5])]] = counts.get(DRIVE_CLASSES[int(row[5])], 0) + 1
    json.dump({'engine': engine, 'src': src, 'shape': list(det.shape), 'latency_ms': lat, 'memory': mem,
               'counts': counts, 'frames': dets}, open(f'{out_dir}/dets.json', 'w'))
    for name in list(frames)[::max(1, len(frames) // annotate)]:
        img = frames[name].copy()
        for x1, y1, x2, y2, s, c in dets[name]:
            col = (0, 200, 0) if int(c) in ON_PLANE else (0, 160, 255)
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), col, 1)
            cv2.putText(img, f'{DRIVE_CLASSES[int(c)]} {s:.2f}', (int(x1), max(10, int(y1) - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)
        cv2.imwrite(f'{out_dir}/ann/{name}.jpg', img)
    print(json.dumps({'frames': len(dets), 'latency_ms': lat, 'memory': mem, 'counts': counts}, indent=1))


def loop(engine, src, seconds, log_path, hz=10.0, every=10.0):
    """Co-residency load (§3.5 / Part 7): decode src and detect at the sector
    cadence for `seconds`, one JSON line per `every` s with latency and memory."""
    det = Detector(engine)
    cap = cv2.VideoCapture(src)
    t_end = time.monotonic() + seconds
    t_win, lat, late = time.monotonic(), [], 0
    with open(log_path, 'a') as log:
        nxt = time.monotonic()
        while nxt < t_end:
            ok, f = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            t0 = time.perf_counter()
            det(f)
            lat.append(time.perf_counter() - t0)
            nxt += 1 / hz
            pause = nxt - time.monotonic()
            if pause > 0:
                time.sleep(pause)
            else:
                late += 1                             # a sweep that would have waited
            if time.monotonic() - t_win >= every:
                log.write(json.dumps({'t': time.time(), 'n': len(lat), 'late': late,
                                      'p50_ms': _pct(lat, 50) * 1e3, 'p95_ms': _pct(lat, 95) * 1e3,
                                      'max_ms': max(lat) * 1e3, 'avail_mb': _meminfo('MemAvailable:'),
                                      'rss_mb': _meminfo('VmRSS:', '/proc/self/status')}) + '\n')
                log.flush()
                t_win, lat, late = time.monotonic(), [], 0


def reference(onnx, out_dir, imgsz=(384, 640)):
    """The container reference for the parity gate: ultralytics' own pre/post
    on the FP32 ONNX, same frames. Thresholds below every per-class CONF; parity
    applies CONF to both sides."""
    from ultralytics import YOLO
    m = YOLO(onnx, task='detect')
    ref = {}
    for f in sorted(glob.glob(f'{out_dir}/src/*.png')):
        b = m.predict(cv2.imread(f), imgsz=list(imgsz), conf=min(CONF.values()), iou=IOU,
                      classes=sorted(DRIVE_CLASSES), max_det=MAX_DET, verbose=False)[0].boxes
        rows = np.column_stack([b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()])
        ref[os.path.basename(f)[:-4]] = rows.round(2).tolist()
    json.dump({'onnx': onnx, 'frames': ref}, open(f'{out_dir}/ref.json', 'w'))
    print(f'{len(ref)} frames -> {out_dir}/ref.json')


def _iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def parity(out_dir, near=0.05):
    """Per-class recall of the reference's detections (at CONF) by ours, and
    box-corner / confidence deltas of the matched pairs."""
    ref = json.load(open(f'{out_dir}/ref.json'))['frames']
    ours = json.load(open(f'{out_dir}/dets.json'))['frames']
    thr = lambda c: CONF.get(int(c), CONF_DEFAULT)
    per, box_d, conf_d, misses, extra = {}, [], [], [], 0
    for name, rrows in ref.items():
        R = sorted((r for r in rrows if r[4] > thr(r[5])), key=lambda r: -r[4])
        M, used = ours[name], set()
        for r in R:
            cand = [(_iou(r, m), j) for j, m in enumerate(M) if j not in used and m[5] == r[5]]
            best = max(cand, default=(0, None))
            st = per.setdefault(DRIVE_CLASSES[int(r[5])], [0, 0])
            st[0] += 1
            if best[0] >= 0.5:
                used.add(best[1])
                st[1] += 1
                m = M[best[1]]
                box_d.append(max(abs(r[k] - m[k]) for k in range(4)))
                conf_d.append(abs(r[4] - m[4]))
            else:
                misses.append({'frame': name, 'cls': DRIVE_CLASSES[int(r[5])], 'conf': r[4],
                               'near_threshold': r[4] - thr(r[5]) < near})
        extra += len(M) - len(used)
    n_ref = sum(v[0] for v in per.values())
    n_hit = sum(v[1] for v in per.values())
    res = {'recall': n_hit / max(1, n_ref), 'ref': n_ref, 'matched': n_hit, 'ours_unmatched': extra,
           'per_class': {k: {'ref': v[0], 'matched': v[1], 'recall': round(v[1] / v[0], 4)} for k, v in sorted(per.items())},
           'box_delta_px': {'median': _pct(box_d, 50), 'p95': _pct(box_d, 95), 'max': max(box_d, default=0)},
           'conf_delta': {'median': _pct(conf_d, 50), 'p95': _pct(conf_d, 95), 'max': max(conf_d, default=0)},
           'misses': misses}
    json.dump(res, open(f'{out_dir}/parity.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'misses'}, indent=1))
    print(f'misses {len(misses)}, near threshold {sum(m["near_threshold"] for m in misses)}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('coco')
    p.add_argument('--engine', required=True)
    p.add_argument('--out', required=True)
    p = sub.add_parser('score')
    p.add_argument('preds')
    p = sub.add_parser('video')
    p.add_argument('--engine', required=True)
    p.add_argument('--src', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--n', type=int, default=200)
    p = sub.add_parser('loop')
    p.add_argument('--engine', required=True)
    p.add_argument('--src', required=True)
    p.add_argument('--seconds', type=float, required=True)
    p.add_argument('--log', required=True)
    p = sub.add_parser('reference')
    p.add_argument('--onnx', required=True)
    p.add_argument('--out', required=True)
    p = sub.add_parser('parity')
    p.add_argument('out')
    a = ap.parse_args()
    if a.cmd == 'coco':
        coco(a.engine, a.out)
    elif a.cmd == 'score':
        score(a.preds)
    elif a.cmd == 'video':
        video(a.engine, a.src, a.out, a.n)
    elif a.cmd == 'loop':
        loop(a.engine, a.src, a.seconds, a.log)
    elif a.cmd == 'reference':
        reference(a.onnx, a.out)
    else:
        parity(a.out)


if __name__ == '__main__':
    main()
