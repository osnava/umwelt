"""STL-27L over raw UART (umwelt.md Part 1): CRC8 framing, sector trigger,
raw-chunk capture, replay stats and polar plot.

Python 3.10, stdlib + pyserial (capture) + numpy/cv2 (plot only).

    python3 lidar.py capture --port /dev/serial/by-id/... --seconds 60 --out /ssd/umwelt/lidar/<run>
    python3 lidar.py stats <run>
    python3 lidar.py plot <run> --at 10 --out polar.png
"""
import argparse
import json
import math
import os
import queue
import signal
import struct
import sys
import threading
import time
from collections import namedtuple

BAUD = 921600
PKT_LEN = 47
HEADER = b'\x54\x2c'
REC = struct.Struct('<QI')       # lidar_raw.bin record: host monotonic ns, chunk length

# Copied from the vendor SDK (MIT, LDROBOT 2021): github.com/ldrobotSensorTeam/
# ldlidar_stl_ros2 @ master, ldlidar_driver/src/dataprocess/lipkg.cpp, CrcTable.
CRC_TABLE = bytes((
    0x00, 0x4d, 0x9a, 0xd7, 0x79, 0x34, 0xe3, 0xae, 0xf2, 0xbf, 0x68, 0x25,
    0x8b, 0xc6, 0x11, 0x5c, 0xa9, 0xe4, 0x33, 0x7e, 0xd0, 0x9d, 0x4a, 0x07,
    0x5b, 0x16, 0xc1, 0x8c, 0x22, 0x6f, 0xb8, 0xf5, 0x1f, 0x52, 0x85, 0xc8,
    0x66, 0x2b, 0xfc, 0xb1, 0xed, 0xa0, 0x77, 0x3a, 0x94, 0xd9, 0x0e, 0x43,
    0xb6, 0xfb, 0x2c, 0x61, 0xcf, 0x82, 0x55, 0x18, 0x44, 0x09, 0xde, 0x93,
    0x3d, 0x70, 0xa7, 0xea, 0x3e, 0x73, 0xa4, 0xe9, 0x47, 0x0a, 0xdd, 0x90,
    0xcc, 0x81, 0x56, 0x1b, 0xb5, 0xf8, 0x2f, 0x62, 0x97, 0xda, 0x0d, 0x40,
    0xee, 0xa3, 0x74, 0x39, 0x65, 0x28, 0xff, 0xb2, 0x1c, 0x51, 0x86, 0xcb,
    0x21, 0x6c, 0xbb, 0xf6, 0x58, 0x15, 0xc2, 0x8f, 0xd3, 0x9e, 0x49, 0x04,
    0xaa, 0xe7, 0x30, 0x7d, 0x88, 0xc5, 0x12, 0x5f, 0xf1, 0xbc, 0x6b, 0x26,
    0x7a, 0x37, 0xe0, 0xad, 0x03, 0x4e, 0x99, 0xd4, 0x7c, 0x31, 0xe6, 0xab,
    0x05, 0x48, 0x9f, 0xd2, 0x8e, 0xc3, 0x14, 0x59, 0xf7, 0xba, 0x6d, 0x20,
    0xd5, 0x98, 0x4f, 0x02, 0xac, 0xe1, 0x36, 0x7b, 0x27, 0x6a, 0xbd, 0xf0,
    0x5e, 0x13, 0xc4, 0x89, 0x63, 0x2e, 0xf9, 0xb4, 0x1a, 0x57, 0x80, 0xcd,
    0x91, 0xdc, 0x0b, 0x46, 0xe8, 0xa5, 0x72, 0x3f, 0xca, 0x87, 0x50, 0x1d,
    0xb3, 0xfe, 0x29, 0x64, 0x38, 0x75, 0xa2, 0xef, 0x41, 0x0c, 0xdb, 0x96,
    0x42, 0x0f, 0xd8, 0x95, 0x3b, 0x76, 0xa1, 0xec, 0xb0, 0xfd, 0x2a, 0x67,
    0xc9, 0x84, 0x53, 0x1e, 0xeb, 0xa6, 0x71, 0x3c, 0x92, 0xdf, 0x08, 0x45,
    0x19, 0x54, 0x83, 0xce, 0x60, 0x2d, 0xfa, 0xb7, 0x5d, 0x10, 0xc7, 0x8a,
    0x24, 0x69, 0xbe, 0xf3, 0xaf, 0xe2, 0x35, 0x78, 0xd6, 0x9b, 0x4c, 0x01,
    0xf4, 0xb9, 0x6e, 0x23, 0x8d, 0xc0, 0x17, 0x5a, 0x06, 0x4b, 0x9c, 0xd1,
    0x7f, 0x32, 0xe5, 0xa8))

# Placeholder: camera profile's 73 deg vendor FOV, centred on LiDAR 0 deg.
# Part 2 replaces it with the calibrated fx and YAW_OFFSET.
HALF_FOV_DEG = 36.5
CONF_MIN = 0                     # calibration knob: intensity floor for a valid return
WATCHDOG_NS = 200_000_000        # 2 revolutions with no CRC-valid packet -> geometry invalid


def crc8(data):
    crc = 0
    for b in data:
        crc = CRC_TABLE[crc ^ b]
    return crc


class Framer:
    """Chunked byte stream -> (packet, resync) for each CRC-valid 47-byte frame (§1.3).
    resync is True when bytes were skipped since the previous valid packet."""

    def __init__(self):
        self.buf = bytearray()
        self.packets = self.crc_failures = self.discarded = 0
        self._skipped = False

    def _drop(self, n):
        if n:
            self.discarded += n
            self._skipped = True
            del self.buf[:n]

    def feed(self, chunk):
        buf, out = self.buf, []
        buf += chunk
        while True:
            i = buf.find(HEADER)
            if i < 0:
                self._drop(max(len(buf) - 1, 0))   # keep one byte: header may straddle
                return out
            if i + PKT_LEN > len(buf):
                self._drop(i)
                return out
            pkt = bytes(buf[i:i + PKT_LEN])
            if crc8(pkt[:46]) == pkt[46]:
                self._drop(i)
                del buf[:PKT_LEN]
                self.packets += 1
                out.append((pkt, self._skipped))
                self._skipped = False
            else:
                # Resync ONE byte past the false header: advancing 47 could
                # swallow a real frame that starts inside the candidate.
                self.crc_failures += 1
                self._drop(i + 1)


def points(pkt):
    """Yield (bearing_deg, dist_mm, conf) per point. Bearing is CCW-positive in
    [-180, 180), 0 = LiDAR 0 deg; the STL-27L angle field is clockwise."""
    start, = struct.unpack_from('<H', pkt, 4)
    end, = struct.unpack_from('<H', pkt, 42)
    step = ((end - start + 36000) % 36000) / 11.0
    for k in range(12):
        cw = ((start + step * k) % 36000) / 100.0
        dist, conf = struct.unpack_from('<HB', pkt, 6 + 3 * k)
        yield (180.0 - cw) % 360.0 - 180.0, dist, conf


class PendingSlot:
    """Single pending sector. put() never blocks: an unconsumed sector is
    replaced and counted, so a busy consumer never stalls the reader."""

    def __init__(self):
        self._lock = threading.Lock()
        self._item = None
        self.replaced = 0

    def put(self, item):
        with self._lock:
            if self._item is not None:
                self.replaced += 1
            self._item = item

    def take(self):
        with self._lock:
            item, self._item = self._item, None
            return item


# points: [(bearing_rad CCW, range_m, conf)] valid returns only; n_fov counts
# every point the sweep crossed inside the FOV, valid or not.
Sector = namedtuple('Sector', 't_start_ns t_end_ns n_fov points')

UNSYNCED, OUTSIDE, COLLECTING = 0, 1, 2


class SectorTrigger:
    """§1.5: OUTSIDE -> COLLECTING on FOV entry -> emit on FOV exit, one per rev.
    Driven by angle only; validity decides what is stored, never whether it fires."""

    def __init__(self, slot, half_fov_deg=HALF_FOV_DEG, conf_min=CONF_MIN, watchdog_ns=WATCHDOG_NS):
        self.slot, self.half, self.conf_min, self.watchdog_ns = slot, half_fov_deg, conf_min, watchdog_ns
        self.state = UNSYNCED    # the first (possibly partial) sector is discarded
        self.last_t = None
        self.buf, self.n_fov, self.t_start = [], 0, 0
        self.emitted = self.empty = self.watchdog_trips = self.resyncs = 0

    def feed(self, pkt, t_ns, resync=False):
        if self.last_t is not None and t_ns - self.last_t > self.watchdog_ns:
            self.watchdog_trips += 1
            self.slot.take()     # a stale sweep must never look current
            self.state = UNSYNCED
        elif resync and self.state != UNSYNCED:
            self.resyncs += 1
            self.state = UNSYNCED
        self.last_t = t_ns
        for bearing, dist, conf in points(pkt):
            if -self.half <= bearing <= self.half:
                if self.state == OUTSIDE:
                    self.state, self.buf, self.n_fov, self.t_start = COLLECTING, [], 0, t_ns
                if self.state == COLLECTING:
                    self.n_fov += 1
                    if dist and conf >= self.conf_min:
                        self.buf.append((math.radians(bearing), dist / 1000.0, conf))
            else:
                if self.state == COLLECTING:   # FOV exit: emit, even if empty
                    self.slot.put(Sector(self.t_start, t_ns, self.n_fov, self.buf))
                    self.emitted += 1
                    self.empty += not self.buf
                self.state = OUTSIDE


class RawWriter(threading.Thread):
    """Bounded-queue writer for lidar_raw.bin. put() never blocks the reader;
    a full queue drops the chunk and counts it (the recording is then incomplete)."""

    def __init__(self, path, maxsize=4096):
        super().__init__(daemon=True)
        self.q = queue.Queue(maxsize)
        self.f = open(path, 'wb')
        self.drops = self.dropped_bytes = 0

    def put(self, *item):          # last field is the payload
        try:
            self.q.put_nowait(item)
        except queue.Full:
            self.drops += 1
            self.dropped_bytes += len(item[-1])

    def run(self):
        while (item := self.q.get()) is not None:
            self.write(*item)
        self.f.close()

    def write(self, t_ns, chunk):
        self.f.write(REC.pack(t_ns, len(chunk)))
        self.f.write(chunk)

    def close(self):
        self.q.put(None)
        self.join()


def iter_raw(path):
    """Replay lidar_raw.bin as (host_monotonic_ns, chunk); stops at a truncated tail."""
    with open(path, 'rb') as f:
        while len(hdr := f.read(REC.size)) == REC.size:
            t, n = REC.unpack(hdr)
            chunk = f.read(n)
            if len(chunk) < n:
                return
            yield t, chunk


def replay_sectors(log_dir, half_fov_deg=HALF_FOV_DEG):
    """Sectors from a recorded lidar_raw.bin, through the live framer and trigger."""
    framer, slot = Framer(), PendingSlot()
    trig = SectorTrigger(slot, half_fov_deg)
    for t, chunk in iter_raw(os.path.join(log_dir, 'lidar_raw.bin')):
        for pkt, resync in framer.feed(chunk):
            trig.feed(pkt, t, resync)
            if s := slot.take():
                yield s


def capture(port, out_dir, seconds):
    import serial
    os.makedirs(out_dir, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))   # run the finally on kill
    writer = RawWriter(os.path.join(out_dir, 'lidar_raw.bin'))
    writer.start()
    framer = Framer()
    nbytes = chunks = 0
    summary = {'port': port, 'baud': BAUD, 'requested_s': seconds, 'wall_start': time.time()}
    ser = serial.Serial(port, BAUD, timeout=0.05)
    t0 = time.monotonic_ns()
    next_status = t0
    try:
        while (now := time.monotonic_ns()) - t0 < seconds * 1e9:
            chunk = ser.read(max(1, ser.in_waiting))   # chunked, never byte-at-a-time
            if not chunk:
                continue
            t = time.monotonic_ns()
            writer.put(t, chunk)                       # transport stream, before parsing
            framer.feed(chunk)
            nbytes += len(chunk)
            chunks += 1
            if t >= next_status:
                print(f'{(t - t0) / 1e9:6.1f}s bytes={nbytes} packets={framer.packets} '
                      f'crc_fail={framer.crc_failures} discarded={framer.discarded} '
                      f'writer_drops={writer.drops}', flush=True)
                next_status = t + 5 * 10**9
    finally:
        ser.close()
        writer.close()
        summary.update(
            duration_s=(time.monotonic_ns() - t0) / 1e9, bytes=nbytes, chunks=chunks,
            packets=framer.packets, crc_failures=framer.crc_failures,
            discarded_bytes=framer.discarded, writer_drops=writer.drops,
            writer_dropped_bytes=writer.dropped_bytes, complete=writer.drops == 0)
        with open(os.path.join(out_dir, 'summary.json'), 'w') as f:
            json.dump(summary, f, indent=1)
        print(json.dumps(summary), flush=True)


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))] if xs else float('nan')


def stats(log_dir, half_fov_deg=HALF_FOV_DEG):
    """§1.6 numbers by replaying lidar_raw.bin through the same framer and trigger."""
    framer, slot = Framer(), PendingSlot()
    trig = SectorTrigger(slot, half_fov_deg)
    sectors, ts_deltas, speeds, angle_gaps = [], [], [], []
    prev = None
    for t, chunk in iter_raw(os.path.join(log_dir, 'lidar_raw.bin')):
        for pkt, resync in framer.feed(chunk):
            speed, start = struct.unpack_from('<HH', pkt, 2)
            end, ts = struct.unpack_from('<HH', pkt, 42)
            if prev and not resync:
                ts_deltas.append((ts - prev[1]) % 30000)          # sensor ms, rolls at 30000
                angle_gaps.append(((start - prev[0]) % 36000) / 100.0)
            prev = (end, ts)
            speeds.append(speed)
            trig.feed(pkt, t, resync)
            if s := slot.take():
                sectors.append(s)
    iv = [(b.t_end_ns - a.t_end_ns) / 1e6 for a, b in zip(sectors, sectors[1:])]
    span = (sectors[-1].t_end_ns - sectors[0].t_end_ns) / 1e9 if len(sectors) > 1 else float('nan')
    tried = framer.packets + framer.crc_failures
    return {
        'packets': framer.packets,
        'crc_failures': framer.crc_failures,
        'crc_failure_rate_pct': 100.0 * framer.crc_failures / tried if tried else float('nan'),
        'discarded_bytes': framer.discarded,
        'packet_dt_sensor_ms_mean': sum(ts_deltas) / len(ts_deltas) if ts_deltas else float('nan'),
        'packet_dt_sensor_ms_max': max(ts_deltas, default=float('nan')),
        'packet_angle_gap_deg_median': pct(angle_gaps, 50),
        'packet_angle_gaps_over_1deg': sum(g > 1.0 for g in angle_gaps),
        'speed_deg_s_median': pct(speeds, 50),
        'sectors': len(sectors),
        'sector_rate_hz': (len(sectors) - 1) / span if len(sectors) > 1 else float('nan'),
        'sector_interval_ms_p50_p95_p99_max': [pct(iv, 50), pct(iv, 95), pct(iv, 99), max(iv, default=float('nan'))],
        'empty_sectors': trig.empty,
        'fov_points_median': pct([s.n_fov for s in sectors], 50),
        'valid_points_median': pct([len(s.points) for s in sectors], 50),
        'slot_replaced': slot.replaced,
        'watchdog_trips': trig.watchdog_trips,
        'resyncs': trig.resyncs,
    }


def plot(log_dir, at_s, out, range_m=6.0, n_packets=190, half_fov_deg=HALF_FOV_DEG):
    """One revolution (~180 packets) starting at_s into the log, top-down: forward up, left left."""
    import cv2
    import numpy as np
    framer, pts, t0 = Framer(), [], None
    for t, chunk in iter_raw(os.path.join(log_dir, 'lidar_raw.bin')):
        t0 = t if t0 is None else t0
        if t - t0 < at_s * 1e9:
            continue
        for pkt, _ in framer.feed(chunk):
            pts += [(b, d / 1000.0) for b, d, c in points(pkt) if d and c >= CONF_MIN]
            n_packets -= 1
        if n_packets <= 0:
            break
    size, c = 800, 400
    s = c / range_m
    img = np.zeros((size, size, 3), np.uint8)
    for r in range(1, int(range_m) + 1):
        cv2.circle(img, (c, c), int(r * s), (60, 60, 60), 1)
        cv2.putText(img, f'{r}m', (c + 3, c - int(r * s) + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (90, 90, 90), 1)

    def xy(b_deg, r):
        b = math.radians(b_deg)
        return int(c - r * s * math.sin(b)), int(c - r * s * math.cos(b))

    for b in (half_fov_deg, -half_fov_deg):
        cv2.line(img, (c, c), xy(b, range_m * 1.5), (0, 120, 0), 1)
    for b, r in pts:
        cv2.circle(img, xy(b, r), 1, (255, 255, 255), -1)
    for text, pos in (('FWD (LiDAR 0)', (c - 50, 15)), ('LEFT +90', (5, c - 5)), ('RIGHT -90', (size - 80, c - 5))):
        cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)
    cv2.imwrite(out, img)
    near = min(pts, key=lambda p: p[1]) if pts else None
    print(json.dumps({'out': out, 'points': len(pts), 'nearest_bearing_deg_ccw_range_m': near}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('capture')
    p.add_argument('--port', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--seconds', type=float, default=60)
    p = sub.add_parser('stats')
    p.add_argument('log_dir')
    p.add_argument('--half-fov', type=float, default=HALF_FOV_DEG)
    p = sub.add_parser('plot')
    p.add_argument('log_dir')
    p.add_argument('--at', type=float, default=5.0)
    p.add_argument('--out', required=True)
    p.add_argument('--range', type=float, default=6.0)
    a = ap.parse_args()
    if a.cmd == 'capture':
        capture(a.port, a.out, a.seconds)
    elif a.cmd == 'stats':
        print(json.dumps(stats(a.log_dir, a.half_fov), indent=1))
    else:
        plot(a.log_dir, a.at, a.out, a.range)


if __name__ == '__main__':
    main()
