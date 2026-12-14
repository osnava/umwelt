"""§3.3 decode: coordinate restoration, class filter, per-class thresholds,
class-aware NMS. Needs cv2 (run on the Jetson): python3 -m pytest umwelt/test_detector.py"""
import numpy as np

from detector import letterbox, decode


def head(*boxes, nc=80, n=50):
    """Raw (1, 4+nc, n) output with the given (cx, cy, w, h, cls, score) anchors."""
    out = np.zeros((1, 4 + nc, n), np.float32)
    for j, (cx, cy, w, h, c, s) in enumerate(boxes):
        out[0, :4, j] = cx, cy, w, h
        out[0, 4 + c, j] = s
    return out


def test_letterbox_camera_and_coco_frames():
    blob, r, pad = letterbox(np.zeros((360, 640, 3), np.uint8), (384, 640))
    assert blob.shape == (1, 3, 384, 640) and blob.dtype == np.float32
    assert r == 1 and pad == (0, 12)
    assert blob[0, 0, 0, 0] == np.float32(114 / 255) and blob[0, 0, 12, 0] == 0
    _, r, pad = letterbox(np.zeros((480, 640, 3), np.uint8), (384, 640))
    assert r == 0.8 and pad == (64, 0)


def test_decode_restores_source_pixels_and_filters():
    # 640x480 source into 384x640: gain 0.8, 64 px left pad
    out = head((64 + 0.8 * 150, 0.8 * 200, 0.8 * 100, 0.8 * 80, 2, 0.9),   # car -> (100,160)-(200,240)
               (300, 100, 40, 40, 4, 0.95),                                 # airplane: not a drive class
               (400, 100, 20, 40, 9, 0.25),                                 # traffic light above its 0.20
               (500, 100, 40, 40, 2, 0.30))                                 # car below 0.35
    d = decode(out, 0.8, (64, 0), (480, 640))
    assert d.shape == (2, 6)
    car = d[d[:, 5] == 2][0]
    np.testing.assert_allclose(car[:5], [100, 160, 200, 240, 0.9], atol=1e-3)
    assert set(d[:, 5]) == {2, 9}


def test_nms_is_class_aware():
    out = head((100, 100, 50, 100, 0, 0.9),     # person
               (102, 100, 50, 100, 0, 0.8),     # same person, duplicate
               (101, 100, 50, 100, 1, 0.7))     # bicycle under it
    d = decode(out, 1, (0, 0), (384, 640))
    assert sorted(d[:, 5].tolist()) == [0, 1]
    assert d[d[:, 5] == 0][0, 4] == np.float32(0.9)


def test_multi_label_keeps_every_class_over_threshold():
    out = head((100, 100, 50, 50, 2, 0.6))
    out[0, 4 + 7, 0] = 0.4                       # the same anchor is also a truck
    d = decode(out, 1, (0, 0), (384, 640), conf={}, default=0.001, classes=None, multi_label=True)
    assert sorted(d[:, 5].tolist()) == [2, 7]
