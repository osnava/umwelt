"""Camera over raw V4L2 (the camera's own MJPG bytes, kernel timestamps and
sequence numbers) and the §2.0 recorder: LiDAR raw chunks + camera frames into
one log directory, then sector-to-frame pairing by replay.

Stdlib only for capture; pyserial for the LiDAR side.

    python3 camera.py record --cam /dev/v4l/by-id/...-video-index0 --lidar /dev/serial/by-id/... \\
        --seconds 60 --out /ssd/umwelt/rec/<run> [--ctrl focus_automatic_continuous=0,...]
    python3 camera.py pairs /ssd/umwelt/rec/<run>
"""
import argparse
import bisect
import json
import mmap
import os
import random
import select
import signal
import struct
import subprocess
import sys
import threading
import time

try:
    import fcntl
except ImportError:                 # Windows: only pair() is used there (tests)
    fcntl = None

import lidar

# V4L2 ABI for 64-bit Linux. The ioctl numbers match OpenCV's debug log on the Jetson.
VIDIOC_S_FMT, VIDIOC_REQBUFS, VIDIOC_QUERYBUF = 0xC0D05605, 0xC0145608, 0xC0585609
VIDIOC_QBUF, VIDIOC_DQBUF = 0xC058560F, 0xC0585611
VIDIOC_STREAMON, VIDIOC_STREAMOFF = 0x40045612, 0x40045613
CAPTURE = MMAP = 1
MJPG = int.from_bytes(b'MJPG', 'little')
TS_MONOTONIC = 0x2000                       # V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC
# struct v4l2_buffer (88 B): index type bytesused flags field | tv_sec tv_usec |
# timecode | sequence memory | m.offset | length reserved2 request_fd
BUF = struct.Struct('<5I4x2q16s2IQ3I4x')
SKEW_LIMIT_NS = 50_000_000                  # §2.0 starting limit
DISCARD_FRAMES = 5                          # flush after each stream start (AE settling)


def _buf(index=0):
    return bytearray(BUF.pack(index, CAPTURE, 0, 0, 0, 0, 0, b'', 0, MMAP, 0, 0, 0, 0))


class Camera:
    """One MJPG stream on an mmap ring. read() never blocks past its timeout."""

    def __init__(self, dev, width, height, nbufs=4):
        self.fd = os.open(dev, os.O_RDWR | os.O_NONBLOCK)
        self.maps = []
        try:
            fmt = bytearray(208)              # struct v4l2_format
            struct.pack_into('<I4x3I', fmt, 0, CAPTURE, width, height, MJPG)
            fcntl.ioctl(self.fd, VIDIOC_S_FMT, fmt)
            self.width, self.height, fourcc = struct.unpack_from('<3I', fmt, 8)
            if fourcc != MJPG:
                raise RuntimeError(f'{dev}: driver refused MJPG')
            req = bytearray(struct.pack('<4IB3x', nbufs, CAPTURE, MMAP, 0, 0))
            fcntl.ioctl(self.fd, VIDIOC_REQBUFS, req)
            for i in range(struct.unpack_from('<I', req)[0]):
                b = _buf(i)
                fcntl.ioctl(self.fd, VIDIOC_QUERYBUF, b)
                f = BUF.unpack(b)
                self.maps.append(mmap.mmap(self.fd, f[11], mmap.MAP_SHARED, mmap.PROT_READ,
                                           offset=f[10] & 0xFFFFFFFF))
                fcntl.ioctl(self.fd, VIDIOC_QBUF, b)
            fcntl.ioctl(self.fd, VIDIOC_STREAMON, struct.pack('<I', CAPTURE))
        except BaseException:
            self.close()
            raise

    def read(self, timeout_s):
        """(kernel_ts_ns, sequence, jpeg, flags), or None if no frame within timeout_s."""
        if not select.select([self.fd], [], [], timeout_s)[0]:
            return None
        b = _buf()
        fcntl.ioctl(self.fd, VIDIOC_DQBUF, b)
        f = BUF.unpack(b)
        jpeg = self.maps[f[0]][:f[2]]
        fcntl.ioctl(self.fd, VIDIOC_QBUF, b)
        return f[5] * 10**9 + f[6] * 1000, f[8], jpeg, f[3]

    def close(self):
        if self.fd is None:
            return
        try:
            fcntl.ioctl(self.fd, VIDIOC_STREAMOFF, struct.pack('<I', CAPTURE))
        except OSError:
            pass
        for m in self.maps:
            m.close()
        os.close(self.fd)
        self.fd = None


START_BUDGET_S = 24.0


def open_camera(dev, width, height, tries=36, first_frame_s=0.15, *, stop=None):
    """Return (stream, attempts). Only retry a silent STREAMON.

    C960 first buffers arrive within milliseconds of STREAMON returning or
    stall for seconds. Fixed retry intervals produced long failure streaks
    (#4). Vary the time between opens and bound both attempts and elapsed
    time. A blocking driver ioctl itself cannot be interrupted here.
    """
    if tries < 1 or first_frame_s <= 0:
        raise ValueError('camera startup requires positive tries and timeout')
    stop = stop if stop is not None else threading.Event()
    start = time.monotonic()
    deadline = start + START_BUDGET_S
    attempts = 0
    for attempt in range(1, tries + 1):
        if stop.is_set():
            raise InterruptedError('camera startup cancelled')
        if time.monotonic() >= deadline:
            break
        attempts = attempt
        cam = Camera(dev, width, height)
        try:
            if (cam.width, cam.height) != (width, height):
                raise RuntimeError(f'camera negotiated {cam.width}x{cam.height}, expected {width}x{height}')
            timeout = min(first_frame_s, deadline - time.monotonic())
            if timeout > 0 and cam.read(timeout) is not None:
                return cam, attempt
        except BaseException:
            cam.close()
            raise
        cam.close()
        remaining = deadline - time.monotonic()
        if attempt == tries or remaining <= 0:
            break
        print(f'camera start {attempt}: no frame, reopening', flush=True)
        stop.wait(min(remaining, random.uniform(0.001, 0.100)))
    raise RuntimeError(f'{dev}: no frame after {attempts} stream starts in {time.monotonic()-start:.2f}s')


class FrameWriter(lidar.RawWriter):
    """frames/NNNNNN.jpg (the camera's MJPG bytes, unmodified) + frames.csv, bounded queue."""

    def __init__(self, out_dir):
        os.makedirs(os.path.join(out_dir, 'frames'), exist_ok=True)
        super().__init__(os.path.join(out_dir, 'frames.csv'), maxsize=64)
        self.dir = out_dir
        self.f.write(b'frame_idx,host_monotonic_ns,kernel_ts_ns,sequence\n')

    def write(self, idx, recv_ns, kernel_ns, seq, jpeg):
        with open(os.path.join(self.dir, 'frames', f'{idx:06d}.jpg'), 'wb') as g:
            g.write(jpeg)
        self.f.write(f'{idx},{recv_ns},{kernel_ns},{seq}\n'.encode())


def record(cam_dev, lidar_port, out_dir, seconds, width=640, height=360, ctrls=''):
    import serial
    os.makedirs(out_dir, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    if ctrls:
        subprocess.run(['v4l2-ctl', '-d', cam_dev, '-c', ctrls], check=True)
    controls = subprocess.run(['v4l2-ctl', '-d', cam_dev, '-l'], capture_output=True, text=True).stdout
    lw = lidar.RawWriter(os.path.join(out_dir, 'lidar_raw.bin'))
    fw = FrameWriter(out_dir)
    lw.start()
    fw.start()
    stop = threading.Event()
    ser = serial.Serial(lidar_port, lidar.BAUD, timeout=0.05)
    lidar_bytes = [0]

    def lidar_loop():
        while not stop.is_set():
            chunk = ser.read(max(1, ser.in_waiting))
            if chunk:
                lw.put(time.monotonic_ns(), chunk)
                lidar_bytes[0] += len(chunk)

    th = threading.Thread(target=lidar_loop, daemon=True)
    th.start()
    cam, attempts = None, 0
    t0 = next_status = time.monotonic_ns()
    idx = seq_gap_frames = stalls = 0
    discard, last_seq, flags = DISCARD_FRAMES, None, None
    try:
        cam, attempts = open_camera(cam_dev, width, height)
        t0 = next_status = time.monotonic_ns()
        while time.monotonic_ns() - t0 < seconds * 1e9:
            f = cam.read(1.0)
            if f is None:                   # mid-stream stall: restart, count it
                stalls += 1
                cam.close()
                cam, a = open_camera(cam_dev, width, height)
                attempts += a
                discard, last_seq = DISCARD_FRAMES, None
                continue
            recv = time.monotonic_ns()
            kts, seq, jpeg, flags = f
            if last_seq is not None and seq != last_seq + 1:
                seq_gap_frames += seq - last_seq - 1
            last_seq = seq
            if discard:
                discard -= 1
                continue
            fw.put(idx, recv, kts, seq, jpeg)
            idx += 1
            if recv >= next_status:
                print(f'{(recv - t0) / 1e9:6.1f}s frames={idx} seq_gaps={seq_gap_frames} '
                      f'lidar_bytes={lidar_bytes[0]} drops={fw.drops}/{lw.drops}', flush=True)
                next_status = recv + 5 * 10**9
    finally:
        stop.set()
        th.join()
        ser.close()
        if cam is not None:
            cam.close()
        fw.close()
        lw.close()
        summary = {
            'cam': cam_dev, 'lidar': lidar_port, 'width': width, 'height': height,
            'requested_s': seconds, 'duration_s': (time.monotonic_ns() - t0) / 1e9,
            'frames': idx, 'seq_gap_frames': seq_gap_frames, 'start_attempts': attempts,
            'stalls': stalls, 'kernel_ts_monotonic': bool(flags and flags & TS_MONOTONIC),
            'frame_writer_drops': fw.drops, 'lidar_bytes': lidar_bytes[0],
            'lidar_writer_drops': lw.drops,
            'complete': sys.exc_info()[0] is None and idx > 0 and fw.drops == 0 and lw.drops == 0,
            'ctrls_set': ctrls, 'controls': controls,
        }
        with open(os.path.join(out_dir, 'summary.json'), 'w') as g:
            json.dump(summary, g, indent=1)
        print(json.dumps({k: v for k, v in summary.items() if k != 'controls'}), flush=True)


def pair(mids_ns, frame_ns, limit_ns=SKEW_LIMIT_NS):
    """§2.0: nearest frame to each sector midpoint. frame_ns sorted.
    Returns [(frame_index or None, skew_ns = frame - mid)]; |skew| > limit -> None
    (unsynchronized), but the skew is still reported."""
    out = []
    for m in mids_ns:
        i = bisect.bisect_left(frame_ns, m)
        near = [j for j in (i - 1, i) if 0 <= j < len(frame_ns)]
        if not near:
            out.append((None, None))
            continue
        j = min(near, key=lambda j: abs(frame_ns[j] - m))
        skew = frame_ns[j] - m
        out.append((j if abs(skew) <= limit_ns else None, skew))
    return out


def pairs(log_dir, half_fov_deg=lidar.HALF_FOV_DEG, limit_ns=SKEW_LIMIT_NS):
    with open(os.path.join(log_dir, 'frames.csv')) as f:
        next(f)
        rows = [tuple(map(int, line.split(','))) for line in f]
    recv = [r[1] for r in rows]
    kern = [r[2] for r in rows]
    mids = [(s.t_start_ns + s.t_end_ns) // 2 for s in lidar.replay_sectors(log_dir, half_fov_deg)]
    n_all = len(mids)
    # The LiDAR runs before the first kept frame (stream start + flush) and may
    # outlast the last one: those sectors have no frame to pair with.
    mids = [m for m in mids if recv and kern[0] <= m <= recv[-1]]
    pct = lidar.pct
    out = {'sectors': len(mids), 'sectors_outside_camera_span': n_all - len(mids), 'frames': len(rows),
           'fps': (len(kern) - 1) / ((kern[-1] - kern[0]) / 1e9) if len(kern) > 1 else float('nan'),
           'seq_gap_frames': sum(b[3] - a[3] - 1 for a, b in zip(rows, rows[1:])),
           'receipt_minus_kernel_ms_p50_p95_max': [
               pct([(r - k) / 1e6 for r, k in zip(recv, kern)], p) for p in (50, 95, 100)]}
    for name, ts in (('receipt', recv), ('kernel', kern)):
        ps = pair(mids, ts, limit_ns)
        sk = [abs(s) / 1e6 for _, s in ps if s is not None]
        out[f'skew_{name}_abs_ms_p50_p95_max'] = [pct(sk, 50), pct(sk, 95), max(sk, default=float('nan'))]
        out[f'unsynchronized_{name}'] = sum(j is None for j, _ in ps)
    return out


def check_starts(dev, width, height, count):
    """Exercise the production reopen path without saving images or changing controls."""
    if count < 1:
        raise ValueError('count must be positive')
    times, attempts = [], []
    for i in range(count):
        start = time.monotonic()
        cam, n = open_camera(dev, width, height)
        try:
            for _ in range(DISCARD_FRAMES + 1):
                frame = cam.read(1.0)
                if frame is None or not frame[2].startswith(b'\xff\xd8'):
                    raise RuntimeError(f'start {i+1}: missing or invalid MJPEG frame')
            times.append(time.monotonic() - start)
            attempts.append(n)
        finally:
            cam.close()
        print(f'start {i+1}/{count}: {n} attempts, usable frame in {times[-1]:.3f}s', flush=True)
    return {'starts': count, 'first_try': attempts.count(1), 'max_attempts': max(attempts),
            'usable_s_p50_p95_max': [lidar.pct(times, p) for p in (50, 95, 100)]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('record')
    p.add_argument('--cam', required=True)
    p.add_argument('--lidar', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--seconds', type=float, default=60)
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=360)
    p.add_argument('--ctrl', default='', help='v4l2-ctl -c list, e.g. focus_automatic_continuous=0')
    p = sub.add_parser('check-starts', help='repeat camera startup without recording')
    p.add_argument('--cam', required=True)
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=360)
    p.add_argument('--count', type=int, default=10)
    p = sub.add_parser('pairs')
    p.add_argument('log_dir')
    a = ap.parse_args()
    if a.cmd == 'record':
        record(a.cam, a.lidar, a.out, a.seconds, a.width, a.height, a.ctrl)
    elif a.cmd == 'check-starts':
        print(json.dumps(check_starts(a.cam, a.width, a.height, a.count)))
    else:
        print(json.dumps(pairs(a.log_dir), indent=1))


if __name__ == '__main__':
    main()
