"""The whole Umwelt on the rig, live: LiDAR + camera -> detector -> fusion and tracks (§4) at the
sector cadence, the asynchronous VLM annotator (§6), and the view (§8.1): one annotated frame per
sweep, written for a video (--video) and/or served as MJPEG on :5000 (VIEWER=1, §8.2: off by
default). Logs a replayable recording as it goes (lidar_raw.bin, frames/, frames.csv), plus
fusion.jsonl, vlm.jsonl and summary.json.

    python3 live.py --out DIR [--rig DIR] [--seconds 0] [--video] [--vlm-periodic]

live.sh starts vLLM first. Without vLLM on :8010 the loop runs and the VLM stays off.
--vlm-periodic is the §8.2 demo mode: skip the §6.1 events, ask every cooldown about the
nearest person: what they are doing, why, and what comes next (NOW / WHY / NEXT, not the
bounded format), given one image plus their last HIST_S seconds of LiDAR track as text (one
image per prompt is a deployment setting, §6). --vlm-cooldown shortens the cooldown. Never on
a measurement drive.
"""
import argparse
import base64
import collections
import glob
import http.server
import json
import math
import os
import signal
import subprocess
import textwrap
import threading
import time
import urllib.request

import cv2
import numpy as np

import camera
import fusion
import lidar
from detector import DRIVE_CLASSES, OFF_PLANE, ON_PLANE, Detector

VLM_URL = 'http://localhost:8010'
VLM_MODEL = 'cosmos-reason2-2b'
VLM_COOLDOWN = 15.0        # s from DISPATCH, failures included (§6.1)
VLM_TIMEOUT = 40.0
VLM_MAX_TOKENS = 150       # §6.5 primary mode: direct answer, no reasoning instruction
VLM_PIXELS = 50176         # §6.3: the preprocessor's budget; resize client-side
VLM_ROWS = 8               # §6.2 nearest-first cap
VLM_UNMATCHED_ROWS = 4
VLM_EXPIRE_S = 30.0
HIST_S = 4                 # s of measured track history in the demo prompt, one sample per second
PERSIST_DEG, PERSIST_M = 2.0, 0.3   # an unmatched cluster seen in 2 consecutive sweeps (§6.1)
MEM_ABORT_MB = 100         # Part 7 limit: stop the run, keep what was logged
CTRLS = 'focus_automatic_continuous=0,focus_absolute=500,zoom_absolute=100'
MAP_RANGE_M = 5.0          # top-down map scale (room demo; a road run wants ~20)
PANEL_W = 320


def avail_mb():
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) // 1024
    return -1


class Sources:
    """Camera and LiDAR readers on their own threads, both logged raw (§1.4 format). The LiDAR
    drives the loop through the §1.5 trigger; the camera keeps the last few frames for pairing."""

    def __init__(self, cam_dev, lidar_port, out, half_fov_deg=lidar.HALF_FOV_DEG):
        import serial
        self.stop = threading.Event()
        self.slot = lidar.PendingSlot()
        self.trig = lidar.SectorTrigger(self.slot, half_fov_deg)
        self.framer = lidar.Framer()
        self.lw = lidar.RawWriter(os.path.join(out, 'lidar_raw.bin'))
        self.fw = camera.FrameWriter(out)
        self.lw.start()
        self.fw.start()
        self.ser = serial.Serial(lidar_port, lidar.BAUD, timeout=0.05)
        self.cam_dev = cam_dev
        self.frames = collections.deque(maxlen=8)          # (recv_ns, idx, jpeg)
        self.lock = threading.Lock()
        self.nframes = self.stalls = self.start_attempts = 0
        self.error = None
        self.threads = [threading.Thread(target=f, daemon=True) for f in (self._lidar, self._camera)]
        for t in self.threads:
            t.start()

    def _lidar(self):
        while not self.stop.is_set():
            chunk = self.ser.read(max(1, self.ser.in_waiting))
            if chunk:
                t = time.monotonic_ns()
                self.lw.put(t, chunk)
                for pkt, resync in self.framer.feed(chunk):
                    self.trig.feed(pkt, t, resync)

    def _camera(self):
        cam = None
        try:
            cam, a = camera.open_camera(self.cam_dev, 640, 360, stop=self.stop)
            self.start_attempts += a
            discard = camera.DISCARD_FRAMES
            while not self.stop.is_set():
                f = cam.read(1.0)
                if f is None:                               # stall: restart, count it
                    self.stalls += 1
                    cam.close()
                    cam, a = camera.open_camera(self.cam_dev, 640, 360, stop=self.stop)
                    self.start_attempts += a
                    discard = camera.DISCARD_FRAMES
                    continue
                recv = time.monotonic_ns()
                kts, seq, jpeg, _ = f
                if discard:
                    discard -= 1
                    continue
                idx = self.nframes
                self.nframes += 1
                self.fw.put(idx, recv, kts, seq, jpeg)
                with self.lock:
                    self.frames.append((recv, idx, jpeg))
        except Exception as e:                              # no camera: the loop stops, not hangs
            if self.stop.is_set() and isinstance(e, InterruptedError):
                return
            self.error = repr(e)
            self.stop.set()
        finally:
            if cam is not None:
                cam.close()

    def frame_for(self, mid_ns):
        """The frame nearest the sweep's mid-time, within §2.0's skew limit; waits at most that
        long for a frame after mid_ns to arrive. None = unsynchronized."""
        deadline = time.monotonic_ns() + camera.SKEW_LIMIT_NS
        while True:
            with self.lock:
                fr = list(self.frames)
            if (fr and fr[-1][0] >= mid_ns) or time.monotonic_ns() > deadline or self.stop.is_set():
                break
            time.sleep(0.003)
        if not fr:
            return None
        best = min(fr, key=lambda f: abs(f[0] - mid_ns))
        return best if abs(best[0] - mid_ns) <= camera.SKEW_LIMIT_NS else None

    def close(self):
        self.stop.set()
        for t in self.threads:
            t.join(3)
        self.ser.close()
        self.fw.close()
        self.lw.close()


def _norm_box(d, w, h):
    x1, y1, x2, y2 = d['box']
    return f'[{x1 / w:.2f},{y1 / h:.2f},{x2 / w:.2f},{y2 / h:.2f}]'


def _centre_deg(span):
    return (span[0] + span[1]) / 2


def _xy_m(r, bearing_deg):
    b = math.radians(bearing_deg)
    return r * math.cos(b), r * math.sin(b)


def history_lines(samples, t, n=HIST_S):
    """Measured (t, range_m, bearing_deg) samples -> the track's path as text: one sample per
    second back from t, oldest first (gaps skipped), plus the net motion in words, so the model
    reasons over what the LiDAR saw instead of doing arithmetic. [] if under 2 samples."""
    picked = []
    for k in range(n, -1, -1):
        s = min(samples, key=lambda s: abs(s[0] - (t - k)), default=None)
        if s and abs(s[0] - (t - k)) <= 0.5 and s not in picked:
            picked.append(s)
    if len(picked) < 2:
        return []
    xy = [_xy_m(r, b) for _, r, b in picked]
    path = ' | '.join(f"{'now' if abs(s[0] - t) <= 0.5 else f'{s[0] - t:.0f}s'} x={x:.1f} y={y:+.1f}"
                      for s, (x, y) in zip(picked, xy))
    dr, dy = picked[-1][1] - picked[0][1], xy[-1][1] - xy[0][1]
    radial = f'{-dr:.1f}m toward the rig' if dr < -0.2 else f'{dr:.1f}m away from the rig' if dr > 0.2 else 'same distance'
    lateral = f", {abs(dy):.1f}m to the rig's {'left' if dy > 0 else 'right'}" if abs(dy) > 0.2 else ''
    return [f'  path (LiDAR, x forward y left, metres): {path}',
            f'  net over {picked[-1][0] - picked[0][0]:.0f}s: {radial}{lateral}']


def build_prompt(rec, persistent, reason, hfov_deg, w=640, h=360, history=None):
    """§6.4: the coordinate contract, geometry rows nearest-first (capped), one bounded question.
    history: {(track id, gen): [(t, range_m, bearing_deg), ...]}, used by the demo question.
    Returns (text, track the question is about or None)."""
    ranged = sorted((d for d in rec['dets'] if d['range_m'] is not None), key=lambda d: d['range_m'])[:VLM_ROWS]
    unresolved = [d for d in rec['dets'] if d['range_m'] is None and d['cls'] in ON_PLANE]
    off = [d for d in rec['dets'] if d['cls'] in OFF_PLANE]
    un = sorted(rec['unmatched'], key=lambda c: c['range_m'])[:VLM_UNMATCHED_ROWS]
    tid = lambda d: f"id{d['track'][0]}" if d['track'] else 'id-'
    L = [f'IMAGE {w}x{h}, HFOV {hfov_deg:.0f}°, bearing CCW-positive (image-right negative), '
         f"capture t={rec['t']:.1f}s.", '']
    for d in ranged:
        cl = f"closing {d['closing_s']:.1f}s" if d['closing'] == 'closing' else d['closing'].replace('_', ' ')
        b = math.radians(_centre_deg(d['span_deg']))
        pos = f" x={d['range_m'] * math.cos(b):.1f}m forward y={d['range_m'] * math.sin(b):+.1f}m left" \
            if reason == 'periodic' else ''                  # demo: the model is not asked to do trigonometry
        L.append(f"  {d['label']} {tid(d)} bbox{_norm_box(d, w, h)} norm {d['range_m']:.1f}m "
                 f"{_centre_deg(d['span_deg']):+.0f}°{pos} {d['n_beams']} beams {cl}")
    for d in unresolved:
        L.append(f"  {d['label']} {tid(d)} bbox{_norm_box(d, w, h)} norm range {d['status']}")
    if off:
        L += ['', 'OFF-PLANE (detected, no return expected — above scan plane):']
        L += [f"  {d['label']} {tid(d)} bbox{_norm_box(d, w, h)} norm conf {d['conf']:.2f}" for d in off]
    if un:
        L += [''] + [f"UNMATCHED LIDAR (return, no detection): cluster {_centre_deg(c['span_deg']):+.0f}°"
                     f"±{(c['span_deg'][1] - c['span_deg'][0]) / 2:.1f}°, {c['range_m']:.1f}m, {c['n']} beams" for c in un]
    tail = 'Answer with visible / uncertain / unreadable plus one sentence.'
    people = [d for d in ranged if d['cls'] == 0 and d['track']]
    about = None
    if reason == 'unresolved' and unresolved:
        d = unresolved[0]
        about = d['track']
        q = f"what is {tid(d)} ({d['label']}, range {d['status']}), and what stands at its bearing?"
    elif reason == 'unmatched' and un:
        c = un[0]
        q = f"what object is at the unmatched cluster {_centre_deg(c['span_deg']):+.0f}°, {c['range_m']:.1f}m?"
    elif people and reason == 'periodic':                   # demo: now / why / next over the measured path
        d = people[0]
        about = d['track']
        hist = history_lines((history or {}).get(tuple(d['track']), []), rec['t'])
        if hist:
            L += ['', f'TRACK {tid(d)} (measured):'] + hist
        q = f'what is person {tid(d)} doing, why, and what will they do next?'
        tail = ('Reply with exactly these three lines and nothing else:\n'   # free form ran past 150 tokens
                'NOW: <what they are doing, at most 10 words>\n'
                'WHY: <what in the scene explains it, at most 10 words>\n'
                'NEXT: <one word for where they will be in 2 s: toward, away, left, right, staying or uncertain>')
    elif people:                                            # reinit: the person in view
        about = people[0]['track']
        q = f'what is person {tid(people[0])} doing, and what object is closest to them?'
    elif un:
        c = un[0]
        q = f"what object is at the unmatched cluster {_centre_deg(c['span_deg']):+.0f}°, {c['range_m']:.1f}m?"
    else:
        q = 'is anything at floor-to-knee height in view that is not listed above?'
    L += ['', f'Q (one, bounded): {q} {tail}']
    return '\n'.join(L), about


class VLM:
    """§6.1: one worker, no backlog, cooldown from dispatch, immutable snapshot, never blocks the loop."""

    def __init__(self, log_path, hfov_deg, periodic=False, cooldown=VLM_COOLDOWN):
        self.log = open(log_path, 'a')
        self.hfov, self.periodic, self.cooldown = hfov_deg, periodic, cooldown
        self.last = -1e9
        self.inflight = False
        self.answer = None
        self.asked = set()
        self.prev_unmatched = []
        self.hist = {}                                      # (track id, gen) -> deque of (t, range_m, bearing_deg)
        self.n = self.errors = 0
        self.lat = []
        try:
            urllib.request.urlopen(VLM_URL + '/v1/models', timeout=3).read()
            self.up = True
        except Exception:
            self.up = False

    def _persistent(self, unmatched):
        out = [c for c in unmatched if any(abs(_centre_deg(c['span_deg']) - _centre_deg(p['span_deg'])) <= PERSIST_DEG
                                           and abs(c['range_m'] - p['range_m']) <= PERSIST_M for p in self.prev_unmatched)]
        self.prev_unmatched = unmatched
        return out

    def worth_asking(self, rec, persistent):
        """§6.1 events, deduplicated by event and generation; 'periodic' only in demo mode."""
        on = [d for d in rec['dets'] if d['cls'] in ON_PLANE and d['track']]
        events = [('unresolved', *d['track']) for d in on if d['status'] in ('insufficient', 'ambiguous')]
        events += [('reinit', *d['track']) for d in on if d['track'][1] > 0]
        events += [('unmatched', round(_centre_deg(c['span_deg']) / PERSIST_DEG), round(c['range_m'] / PERSIST_M))
                   for c in persistent]
        new = [e for e in events if e not in self.asked]
        if new:
            self.asked.update(new)
            return new[0][0]
        return None

    def _remember(self, rec):
        """Every sweep: each ranged track's measured position, kept HIST_S + 1 s, for history_lines."""
        t = rec['t']
        for d in rec['dets']:
            if d['track'] and d['range_m'] is not None:
                self.hist.setdefault(tuple(d['track']), collections.deque(maxlen=20 * (HIST_S + 1))).append(
                    (t, d['range_m'], _centre_deg(d['span_deg'])))
        for k in [k for k, q in self.hist.items() if q[-1][0] < t - HIST_S - 1]:
            del self.hist[k]

    def tick(self, rec, img):
        self._remember(rec)
        persistent = self._persistent(rec['unmatched'])
        now = time.monotonic()
        if not self.up or self.inflight or now - self.last < self.cooldown:
            return
        reason = 'periodic' if self.periodic else self.worth_asking(rec, persistent)
        if not reason:
            return
        self.last = now                                     # reserve BEFORE spawning
        self.inflight = True
        self.n += 1
        prompt, about = build_prompt(rec, persistent, reason, self.hfov, img.shape[1], img.shape[0], self.hist)
        snap = {'n': self.n, 'frame': rec['frame'], 't': rec['t'], 'reason': reason, 'about': about, 'prompt': prompt}
        k = math.sqrt(VLM_PIXELS / (img.shape[0] * img.shape[1]))
        small = cv2.resize(img, (int(img.shape[1] * k), int(img.shape[0] * k)), interpolation=cv2.INTER_AREA)
        jpg = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        threading.Thread(target=self._work, args=(snap, jpg), daemon=True).start()

    def _work(self, snap, jpg):
        t0 = time.monotonic()
        rec, timed_out = dict(snap), False
        try:
            body = {'model': VLM_MODEL, 'max_tokens': VLM_MAX_TOKENS, 'messages': [{'role': 'user', 'content': [
                {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(jpg).decode()}},
                {'type': 'text', 'text': snap['prompt']}]}]}
            r = json.load(urllib.request.urlopen(urllib.request.Request(
                VLM_URL + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'}),
                timeout=VLM_TIMEOUT))
            ch = r['choices'][0]
            text = (ch['message'].get('content') or '').strip()
            rec.update(s=round(time.monotonic() - t0, 2), usage=r.get('usage'), finish=ch.get('finish_reason'), text=text)
            if text and ch.get('finish_reason') == 'stop':
                self.answer = {'text': text, 'about': snap['about'], 'reason': snap['reason'],
                               'latency': rec['s'], 'done': time.monotonic()}
            else:
                self.errors += 1                            # §6.5: empty / truncated counts as a failure
            self.lat.append(rec['s'])
        except Exception as e:
            timed_out = 'timed out' in repr(e).lower()
            rec.update(s=round(time.monotonic() - t0, 2), error=repr(e))
            self.errors += 1
        finally:
            if timed_out:
                self._drain()
            self.log.write(json.dumps(rec) + '\n')
            self.log.flush()
            self.inflight = False

    def _drain(self, max_s=60):
        """§6.1: after a timeout, admit the next request only once the server is idle."""
        t_end = time.monotonic() + max_s
        while time.monotonic() < t_end:
            try:
                m = urllib.request.urlopen(VLM_URL + '/metrics', timeout=3).read().decode()
                running = [float(x.split()[-1]) for x in m.splitlines() if x.startswith('vllm:num_requests_running')]
                if running and sum(running) == 0:
                    return
            except Exception:
                pass
            time.sleep(1)


def _xy(b, r, ox, oy, s):
    return int(ox - r * math.sin(b) * s), int(oy - r * math.cos(b) * s)


def render(img, rig, dets, clusters, points, t, vlm, tele):
    """§8.1: camera with boxes/ranges/tracks, a closing banner, and a side panel: top-down map,
    the VLM's current answer with its age, telemetry."""
    h = img.shape[0]
    view = fusion._overlay(img, rig, dets, clusters)
    closing = [(d, ttc) for d in dets for st, ttc in [fusion.closing(d.track, t)] if st == 'closing']
    if closing:
        d, ttc = min(closing, key=lambda x: x[1])
        cv2.rectangle(view, (0, 0), (view.shape[1], 26), (0, 0, 200), -1)
        cv2.putText(view, f'CLOSING  #{d.track.id}  {d.range_m:.1f} m  {ttc:.1f} s', (10, 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    p = np.full((h, PANEL_W, 3), 24, np.uint8)
    mh = 200                                                # top-down map, rig at the bottom centre
    ox, oy, s = PANEL_W // 2, mh - 8, (mh - 16) / MAP_RANGE_M
    for r in range(1, int(MAP_RANGE_M) + 1):
        cv2.ellipse(p, (ox, oy), (int(r * s), int(r * s)), 0, 180 + 90 - lidar.HALF_FOV_DEG - 30,
                    270 + lidar.HALF_FOV_DEG + 30, (55, 55, 55), 1)
        cv2.putText(p, f'{r}m', (ox + 3, oy - int(r * s) + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (90, 90, 90), 1)
    for e in (-1, 1):
        cv2.line(p, (ox, oy), _xy(math.radians(e * lidar.HALF_FOV_DEG), MAP_RANGE_M, ox, oy, s), (60, 60, 60), 1)
    for b, r, _ in points:
        if r <= MAP_RANGE_M:
            cv2.circle(p, _xy(b, r, ox, oy, s), 1, (140, 140, 140), -1)
    for d in dets:
        if d.cluster is None or d.status != 'ok':
            continue
        st, _ = fusion.closing(d.track, t)
        col = (0, 0, 255) if st == 'closing' else (0, 200, 0)
        for b, r in zip(d.cluster.bearings, d.cluster.ranges):
            if r <= MAP_RANGE_M:
                cv2.circle(p, _xy(b, r, ox, oy, s), 2, col, -1)
        bc = (d.cluster.lo + d.cluster.hi) / 2
        x, y = _xy(bc, min(d.range_m, MAP_RANGE_M), ox, oy, s)
        cv2.putText(p, f'#{d.track.id} {d.range_m:.1f}m' if d.track else f'{d.range_m:.1f}m', (x + 5, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)
    cv2.drawMarker(p, (ox, oy), (255, 200, 0), cv2.MARKER_TRIANGLE_UP, 10, 2)
    y = mh + 16
    a = vlm.answer
    if a and time.monotonic() - a['done'] <= VLM_EXPIRE_S:
        live = a['about'] and any(d.track and [d.track.id, d.track.gen] == a['about'] for d in dets)
        about = f" about #{a['about'][0]}" + ('' if live else ' (gone)') if a['about'] else ''
        head = f"VLM {a['latency']:.1f}s, {time.monotonic() - a['done']:.0f}s ago{about}"
        lines = [w for para in a['text'].splitlines() for w in textwrap.wrap(para, 46)][:7]
    else:
        head, lines = ('VLM asking...' if vlm.inflight else 'VLM idle' if vlm.up else 'VLM off'), []
    cv2.putText(p, head, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 200, 0), 1)
    for k, line in enumerate(lines):
        cv2.putText(p, line, (8, y + 16 + 14 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (230, 230, 230), 1)
    cv2.putText(p, tele, (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (150, 150, 150), 1)
    return np.hstack([view, p])


class Tap:
    """§8.1 viewer tap: latest JPEG behind a condition variable, stdlib MJPEG server."""

    def __init__(self, port=5000):
        self.cond, self.jpg = threading.Condition(), None
        tap = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.end_headers()
                last = None
                try:
                    while True:
                        with tap.cond:
                            tap.cond.wait_for(lambda: tap.jpg is not last, timeout=5)
                            jpg = tap.jpg
                        if jpg is None or jpg is last:
                            continue
                        last = jpg
                        self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n'
                                         % len(jpg) + jpg + b'\r\n')
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *a):
                pass

        self.srv = http.server.ThreadingHTTPServer(('0.0.0.0', port), H)
        self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def publish(self, jpg):
        with self.cond:
            self.jpg = jpg
            self.cond.notify_all()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--rig', default=fusion.RIG_DIR)
    ap.add_argument('--seconds', type=float, default=0, help='0 = until Ctrl-C / SIGTERM')
    ap.add_argument('--video', action='store_true', help='write view/ frames and view.mp4')
    ap.add_argument('--vlm-periodic', action='store_true', help='demo mode (§8.2): ask every cooldown')
    ap.add_argument('--vlm-cooldown', type=float, default=VLM_COOLDOWN, help='demo only; §6.1 says 15 s')
    ap.add_argument('--cam', default=(glob.glob('/dev/v4l/by-id/*EMEET*-video-index0') or [None])[0])
    ap.add_argument('--lidar', default=(glob.glob('/dev/serial/by-id/*CP2102*') or [None])[0])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    subprocess.run(['v4l2-ctl', '-d', a.cam, '-c', CTRLS], check=True)
    rig, det, tracker = fusion.Rig(a.rig), Detector(fusion.ENGINE), fusion.Tracker()
    hfov = 2 * math.degrees(math.atan(rig.width / 2 / rig.fx))
    vlm = VLM(os.path.join(a.out, 'vlm.jsonl'), hfov, a.vlm_periodic, a.vlm_cooldown)
    tap = Tap() if os.environ.get('VIEWER') == '1' else None
    if a.video:
        os.makedirs(os.path.join(a.out, 'view'), exist_ok=True)
    print(json.dumps({'rig': os.path.realpath(a.rig), 'yaw_deg': round(math.degrees(rig.yaw), 2), 'vlm_up': vlm.up,
                      'viewer': tap is not None, 'video': a.video, 'avail_mb': avail_mb()}), flush=True)
    src = Sources(a.cam, a.lidar, a.out)
    t_wait = time.monotonic() + camera.START_BUDGET_S + 6  # include settling frames
    while src.nframes == 0 and not src.stop.is_set() and not stop.is_set() and time.monotonic() < t_wait:
        time.sleep(0.05)
    if not src.nframes and not stop.is_set() and not src.stop.is_set():
        src.error = 'camera startup timed out before the first usable frame'
        src.stop.set()
    src.slot.take()                                         # sweeps from before the first frame never pair
    replaced0 = src.slot.replaced
    log = open(os.path.join(a.out, 'fusion.jsonl'), 'w')
    t0 = time.monotonic()
    sweeps = unsync = nview = 0
    lat, mids = [], collections.deque(maxlen=20)
    min_avail, mem_t, avail, abort = avail_mb(), 0.0, avail_mb(), None
    try:
        while not stop.is_set() and not src.stop.is_set() and (not a.seconds or time.monotonic() - t0 < a.seconds):
            s = src.slot.take()
            if s is None:
                time.sleep(0.002)
                continue
            mid = (s.t_start_ns + s.t_end_ns) // 2
            mids.append(mid)
            fr = src.frame_for(mid)
            if fr is None:
                unsync += 1
                continue
            recv, idx, jpeg = fr
            t1 = time.perf_counter()
            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            t2 = time.perf_counter()
            rows = det(img)
            t3 = time.perf_counter()
            t, dets, clusters = fusion.fuse(s, rows, rig, tracker)
            t4 = time.perf_counter()
            ms = {'decode': round((t2 - t1) * 1e3, 2), 'detect': round((t3 - t2) * 1e3, 2), 'fuse': round((t4 - t3) * 1e3, 2)}
            lat.append(ms)
            r = fusion._record(a.out, t, recv - mid, ms, dets, clusters)
            r['frame'] = idx
            if time.monotonic() - mem_t >= 1.0:
                mem_t, avail = time.monotonic(), avail_mb()
                min_avail = min(min_avail, avail)
                r['avail_mb'] = avail
                if avail < MEM_ABORT_MB:
                    abort = f'MemAvailable {avail} MB < {MEM_ABORT_MB}'
                    print('ABORT: ' + abort, flush=True)
                    stop.set()
            vlm.tick(r, img)                                # before drawing: the VLM gets the clean frame
            log.write(json.dumps(r) + '\n')
            sweeps += 1
            if tap or a.video:
                hz = (len(mids) - 1) / ((mids[-1] - mids[0]) / 1e9) if len(mids) > 1 else 0.0
                tele = f"{hz:.1f} Hz  det+fuse {ms['detect'] + ms['fuse']:.1f} ms  avail {avail} MB  VLM {vlm.n}/{vlm.errors}err"
                jpg = cv2.imencode('.jpg', render(img, rig, dets, clusters, s.points, t, vlm, tele),
                                   [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
                if a.video:
                    with open(os.path.join(a.out, 'view', f'{nview:06d}.jpg'), 'wb') as f:
                        f.write(jpg)
                    nview += 1
                if tap:
                    tap.publish(jpg)
    finally:
        src.close()
        log.close()
        t_end = time.monotonic() + VLM_TIMEOUT + 5          # let an in-flight answer land in the log
        while vlm.inflight and time.monotonic() < t_end:
            time.sleep(0.2)
        pct = lambda xs, q: round(float(np.percentile(xs, q)), 2) if xs else None
        tot = [x['detect'] + x['fuse'] for x in lat]
        summary = {
            'duration_s': round(time.monotonic() - t0, 1), 'sweeps': sweeps, 'unsynchronized_sweeps': unsync,
            'replaced_sectors': src.slot.replaced - replaced0, 'frames': src.nframes, 'camera_stalls': src.stalls,
            'camera_start_attempts': src.start_attempts, 'camera_error': src.error,
            'crc_failures': src.framer.crc_failures, 'watchdog_trips': src.trig.watchdog_trips,
            'writer_drops': [src.fw.drops, src.lw.drops], 'min_avail_mb': min_avail, 'abort': abort,
            'detect+fuse_ms_p50_p95': [pct(tot, 50), pct(tot, 95)],
            'vlm': {'up': vlm.up, 'requests': vlm.n, 'failures': vlm.errors,
                    'latency_s_p50_p95_max': [pct(vlm.lat, 50), pct(vlm.lat, 95), max(vlm.lat) if vlm.lat else None]},
            'tracks_created': tracker.created, 'track_reinits': tracker.reinits,
            'rig': os.path.realpath(a.rig), 'yaw_deg': round(math.degrees(rig.yaw), 2),
            'cam': a.cam, 'lidar': a.lidar, 'width': 640, 'height': 360, 'ctrls_set': CTRLS,
        }
        with open(os.path.join(a.out, 'summary.json'), 'w') as f:
            json.dump(summary, f, indent=1)
        print(json.dumps(summary), flush=True)
        if a.video and nview:
            subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-framerate', '10', '-i',
                            os.path.join(a.out, 'view', '%06d.jpg'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                            '-crf', '23', os.path.join(a.out, 'view.mp4')], check=False)
    if src.error:
        raise SystemExit(f'Camera failed: {src.error}')


if __name__ == '__main__':
    main()
