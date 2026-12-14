"""§2.0 pairing. Run: python -m pytest umwelt"""
from camera import pair

MS = 1_000_000


def test_pair_nearest_frame_and_skew_limit():
    frames = [0, 50 * MS, 100 * MS, 400 * MS]
    mids = [-10 * MS, 30 * MS, 80 * MS, 250 * MS, 900 * MS]
    assert pair(mids, frames) == [
        (0, 10 * MS),                # before the first frame
        (1, 20 * MS),                # nearer the later frame
        (2, 20 * MS),
        (None, -150 * MS),           # beyond 50 ms: unsynchronized, skew still reported
        (None, -500 * MS),           # after the last frame
    ]
    assert pair([5], []) == [(None, None)]
