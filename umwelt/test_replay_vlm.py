"""replay_vlm.py's scoring. On the Jetson (cv2): python3 -m pytest umwelt/test_replay_vlm.py"""
import replay_vlm as rv


def test_said_reads_the_next_line_only():
    assert rv.said('NOW: walking.\nWHY: next to the door.\nNEXT: towards the rig.') == 'toward'
    assert rv.said('**NOW:** sitting\n**WHY:** ...\n**NEXT:** Staying in place.') == 'staying'
    assert rv.said('NEXT: uncertain') == 'uncertain' and rv.said('They walk away.') is None


def test_truth_is_the_larger_of_radial_and_lateral_change():
    still = [(0.0, 2.0, 0.0), (2.0, 2.1, 0.0)]
    assert rv.truth(still, 0.0, 2.0)[0] == 'staying'
    assert rv.truth([(0.0, 3.0, 0.0), (2.0, 2.0, 0.0)], 0.0, 2.0)[0] == 'toward'
    assert rv.truth([(0.0, 2.0, 0.0), (2.0, 2.0, 30.0)], 0.0, 2.0)[0] == 'left'   # CCW = left
    assert rv.truth(still, 0.0, 5.0) is None                                    # no future sample
