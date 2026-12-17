"""live.py's pure parts: the §6.4 prompt and the §6.1 event dedup. On the Jetson (cv2):
python3 -m pytest umwelt/test_live.py"""
import live


def test_camera_recovers_after_stall(monkeypatch):
    import collections
    import threading
    from unittest.mock import Mock

    src = live.Sources.__new__(live.Sources)
    src.cam_dev = 'dev'
    src.stop = threading.Event()
    src.lock = threading.Lock()
    src.nframes = src.stalls = src.start_attempts = 0
    src.frames = collections.deque()
    src.error = None
    src.fw = Mock()
    src.fw.put.side_effect = lambda *args: src.stop.set()
    first, second = Mock(), Mock()
    first.read.return_value = None
    second.read.side_effect = [(1, i, b'settling', 0) for i in range(live.camera.DISCARD_FRAMES)] + [
        (2, 6, b'fresh', 0)]
    opener = Mock(side_effect=[(first, 2), (second, 3)])
    monkeypatch.setattr(live.camera, 'open_camera', opener)
    src._camera()
    assert src.error is None and src.stalls == 1 and src.start_attempts == 5
    assert src.nframes == 1 and src.frames[0][2] == b'fresh'
    assert first.close.called and second.close.called
    assert all(call.kwargs['stop'] is src.stop for call in opener.call_args_list)


def rec(dets, un=()):
    return {'t': 1.0, 'frame': 0, 'dets': dets, 'unmatched': list(un)}


def det(r, track=(1, 0), status='ok'):
    return {'box': [100, 50, 200, 300], 'conf': 0.9, 'cls': 0, 'label': 'person', 'span_deg': [-5, 5],
            'status': status, 'range_m': r, 'n_beams': 40, 'track': list(track),
            'closing': 'not_closing', 'closing_s': None}


def test_prompt_rows_nearest_first_capped_and_question_about_the_nearest_person():
    text, about = live.build_prompt(rec([det(10.0 - k, (k, 0)) for k in range(10)]), [], 'periodic', 59.3)
    rows = [line for line in text.splitlines() if line.startswith('  person')]
    assert len(rows) == live.VLM_ROWS and ' 1.0m' in rows[0] and about == [9, 0]
    assert 'person id9 doing' in text and text.startswith('IMAGE 640x360, HFOV 59°')
    assert ' 1.0m +0° x=1.0m forward y=+0.0m left' in rows[0]              # demo: LiDAR position supplied
    assert '\nNOW: <' in text and '\nWHY: <' in text and text.endswith('staying or uncertain>')
    assert 'TRACK' not in text                                  # no history given: no path block


def test_history_is_the_measured_path_one_sample_per_second_with_net_motion(tmp_path):
    v = live.VLM(tmp_path / 'vlm.jsonl', 59.3)
    for k in range(51):                                         # 5 s at 10 Hz: 3.0 m -> 2.0 m, straight ahead
        v._remember({'t': 10 + k / 10, 'dets': [det(3.0 - k / 50)]})
    v._remember({'t': 30.0, 'dets': []})                        # long gone: pruned
    assert not v.hist
    for k in range(51):
        v._remember({'t': 40 + k / 10, 'dets': [det(3.0 - k / 50)]})
    text, about = live.build_prompt({**rec([det(2.0)]), 't': 45.0}, [], 'periodic', 59.3, history=v.hist)
    assert about == [1, 0]
    assert 'path (LiDAR, x forward y left, metres): -4s x=2.8 y=+0.0 | -3s' in text
    assert '| now x=2.0 y=+0.0' in text and 'net over 4s: 0.8m toward the rig' in text
    assert live.history_lines([(45.0, 2.0, 0.0)], 45.0) == []  # one sample is no path


def test_worth_asking_dedups_by_event_and_generation(tmp_path):
    v = live.VLM(tmp_path / 'vlm.jsonl', 59.3)
    amb = rec([det(None, (3, 0), 'ambiguous')])
    assert v.worth_asking(amb, []) == 'unresolved'
    assert v.worth_asking(amb, []) is None                      # same event: the slot is not burned twice
    assert v.worth_asking(rec([det(None, (3, 1), 'ambiguous')]), []) == 'unresolved'   # new generation
    assert v.worth_asking(rec([det(2.0)]), []) is None          # an ordinary detection is no event
