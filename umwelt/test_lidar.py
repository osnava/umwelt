"""Part 1 reader tests on synthesized CRC-valid packets. Run: python -m pytest umwelt"""
import math
import struct

from lidar import CRC_TABLE, Framer, PendingSlot, SectorTrigger, crc8, points

PKT_NS = 555_556  # 1800 packets/s


def make_pkt(start, end, dist=1000, conf=200, ts=0, speed=3600):
    """start/end in 0.01 deg, LiDAR (clockwise) frame."""
    body = struct.pack('<BBHH', 0x54, 0x2C, speed, start % 36000)
    body += b''.join(struct.pack('<HB', dist, conf) for _ in range(12))
    body += struct.pack('<HH', end % 36000, ts)
    return body + bytes([crc8(body)])


def stream(revs, dist=0, step=17):
    """Continuous rotation from LiDAR 0 deg: (pkt, t_ns) pairs, 12 points per packet."""
    a, t = 0, 0
    while a < revs * 36000:
        yield make_pkt(a, a + 11 * step, dist), t
        a += 12 * step
        t += PKT_NS


def test_crc_table_is_vendor_poly_0x4d():
    def entry(i):
        c = i
        for _ in range(8):
            c = ((c << 1) ^ 0x4D) & 0xFF if c & 0x80 else (c << 1) & 0xFF
        return c
    assert CRC_TABLE[:4] == bytes([0x00, 0x4D, 0x9A, 0xD7])
    assert CRC_TABLE == bytes(entry(i) for i in range(256))


def test_header_split_across_chunks():
    pkt = make_pkt(1000, 1187)
    f = Framer()
    assert f.feed(pkt[:1]) == []       # 0x54 alone
    assert f.feed(pkt[1:20]) == []     # 0x2C arrives in the next chunk
    assert f.feed(pkt[20:]) == [(pkt, False)]
    assert (f.packets, f.crc_failures, f.discarded) == (1, 0, 0)


def test_one_byte_resync_after_bad_crc():
    pkt = make_pkt(1000, 1187)
    f = Framer()
    out = f.feed(b'\x54\x2c\x00\x00\x00\x00\x00' + pkt)  # false header 7 bytes before a real one
    assert out == [(pkt, True)]
    assert (f.packets, f.crc_failures, f.discarded) == (1, 1, 7)


def test_angle_wraparound():
    bearings = [b for b, _, _ in points(make_pkt(35900, 100))]  # 359.00 -> 1.00 deg CW
    assert math.isclose(bearings[0], 1.0) and math.isclose(bearings[-1], -1.0)
    assert all(x > y for x, y in zip(bearings, bearings[1:]))


def test_clockwise_to_ccw_bearing():
    b, dist, conf = next(points(make_pkt(1000, 1187, dist=1234, conf=99)))
    assert math.isclose(b, -10.0)      # 10 deg clockwise = 10 deg to the right = -10 CCW
    assert (dist, conf) == (1234, 99)


def run(revs, dist, **kw):
    slot, out = PendingSlot(), []
    trig = SectorTrigger(slot, **kw)
    for pkt, t in stream(revs, dist):
        trig.feed(pkt, t)
        s = slot.take()
        if s:
            out.append(s)
    return trig, out


def test_emits_on_fov_exit_including_empty_sectors():
    # Starts at 0 deg (inside the FOV): that partial sector is discarded.
    # Three revolutions complete two passes through +-36.5 deg.
    trig, empty = run(3, dist=0)
    assert len(empty) == 2 and all(s.points == [] for s in empty)
    assert all(400 < s.n_fov < 450 for s in empty)   # ~73 deg / 0.17 deg
    assert trig.empty == 2
    _, full = run(3, dist=1500)
    assert len(full) == 2 and all(len(s.points) == s.n_fov for s in full)
    assert all(abs(b) <= math.radians(36.5) and r == 1.5 for s in full for b, r, _ in s.points)


def test_watchdog_gap_discards_partial_sector():
    slot = PendingSlot()
    trig = SectorTrigger(slot, watchdog_ns=50_000_000)
    for i, (pkt, t) in enumerate(stream(3, dist=1000)):
        # 1 s silence before packet 175, inside the first full pass (packets ~159-194)
        trig.feed(pkt, t + (10**9 if i >= 175 else 0))
    assert trig.watchdog_trips == 1 and trig.emitted == 1   # only the second pass


def test_pending_slot_replacement():
    slot = PendingSlot()
    slot.put('a')
    slot.put('b')
    assert slot.replaced == 1
    assert slot.take() == 'b' and slot.take() is None
