"""§2.0 pairing. Run: python -m pytest umwelt"""
import threading
from unittest.mock import Mock

import pytest

import camera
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


@pytest.fixture
def streams(monkeypatch):
    devices = [Mock(width=640, height=360) for _ in range(10)]
    for device in devices:
        device.read.return_value = None
    monkeypatch.setattr(camera, 'Camera', Mock(side_effect=devices))
    monkeypatch.setattr(camera.random, 'uniform', lambda *args: 0)
    return devices


def test_recovers_after_silent_streams(streams):
    streams[-1].read.return_value = (1, 0, b'jpeg', 0)
    cam, attempts = camera.open_camera('dev', 640, 360)
    assert attempts == 10 and cam is streams[-1] and not cam.close.called
    assert all(s.close.called for s in streams[:-1])


def test_exhaustion_and_cancellation(streams):
    with pytest.raises(RuntimeError, match='3 stream starts'):
        camera.open_camera('dev', 640, 360, tries=3)
    assert all(s.close.called for s in streams[:3])
    stop = threading.Event()
    streams[3].read.side_effect = lambda timeout: stop.set()
    with pytest.raises(InterruptedError):
        camera.open_camera('dev', 640, 360, stop=stop)
    assert camera.Camera.call_count == 4 and streams[3].close.called


def test_start_budget(streams, monkeypatch):
    clock = [0]
    monkeypatch.setattr(camera.time, 'monotonic', lambda: clock[0])

    def stall(timeout):
        clock[0] += timeout

    for device in streams:
        device.read.side_effect = stall
    with pytest.raises(RuntimeError, match='2 stream starts'):
        camera.open_camera('dev', 640, 360, first_frame_s=20)
    assert clock[0] == camera.START_BUDGET_S


def test_no_retry_on_wrong_geometry_or_read_error(streams):
    streams[0].width = 320
    with pytest.raises(RuntimeError, match='negotiated'):
        camera.open_camera('dev', 640, 360)
    streams[1].read.side_effect = OSError('disconnected')
    with pytest.raises(OSError, match='disconnected'):
        camera.open_camera('dev', 640, 360)
    assert camera.Camera.call_count == 2 and all(s.close.called for s in streams[:2])


def test_check_starts_counts_recoveries_and_releases_invalid_stream(streams):
    for device in streams[1:3]:
        device.read.return_value = (1, 0, b'\xff\xd8data', 0)
    result = camera.check_starts('dev', 640, 360, 2)
    assert result['first_try'] == 1 and result['max_attempts'] == 2
    streams[3].read.return_value = (1, 0, b'invalid', 0)
    with pytest.raises(RuntimeError, match='invalid MJPEG'):
        camera.check_starts('dev', 640, 360, 1)
    assert all(s.close.called for s in streams[:4])
