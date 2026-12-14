"""§4 fusion: clustering, association, riders, tracking. Needs cv2 via detector
(run on the Jetson): python3 -m pytest umwelt/test_fusion.py"""
import math

import fusion
from fusion import Det, Track, Tracker, associate, closing, cluster_sector, merge_riders

STEP = 0.167


def beams(deg_lo, deg_hi, r):
    """Points every beam step from deg_lo to deg_hi at range r."""
    n = int(round((deg_hi - deg_lo) / STEP)) + 1
    return [(math.radians(deg_lo + k * STEP), r, 200) for k in range(n)]


def det(lo_deg, hi_deg, cls=0, x1=100.0):
    d = Det(x1, 50, x1 + 50, 200, 0.9, cls)
    d.span = (math.radians(lo_deg), math.radians(hi_deg))
    return d


def test_stray_return_is_its_own_cluster_not_a_percentile_blend():
    # §4.3's example: one stray at 5 m among a car at 20 m must not range the car at 17 m
    pts = [(math.radians(0.0), 5.0, 200)] + beams(0.167, 1.0, 20.0)
    cs = cluster_sector(pts)
    assert [c.n for c in cs] == [1, 6]
    d = det(-0.5, 1.5, cls=2)
    associate([d], cs, 0.0)
    assert d.status == 'ok' and d.range_m == 20.0


def test_person_in_front_of_a_wall_ranges_the_person():
    cs = cluster_sector(beams(-10, -1.2, 6.0) + beams(-1.0, 1.0, 3.0) + beams(1.2, 10, 6.0))
    assert len(cs) == 3
    d = det(-2, 2)
    associate([d], cs, 0.0)
    assert d.status == 'ok' and d.range_m == 3.0 and d.cluster.n == 13
    assert [c.owner is None for c in cs] == [True, False, True]       # the wall stays unmatched


def test_grades_of_none():
    cs = cluster_sector(beams(0, 0.4, 4.0))                            # 3 beams
    thin, light, empty = det(-1, 1, cls=2), det(-1, 1, cls=9), det(20, 22, cls=2)
    associate([thin, light, empty], cs, 0.0)
    assert thin.status == 'insufficient' and thin.range_m is None and thin.cluster.n == 3
    assert light.status == 'off_plane_expected' and light.cluster is None
    assert empty.status == 'no_return'


def test_one_cluster_one_owner():
    cs = cluster_sector(beams(-1, 1, 3.0))
    a, b = det(-1.2, 1.2, x1=100), det(-1.1, 1.1, x1=120)
    associate([a, b], cs, 0.0)
    assert sorted([a.status, b.status]) == ['ambiguous', 'ok']


def test_two_plausible_clusters_need_a_track_to_decide():
    cs = cluster_sector(beams(-2, -0.2, 3.0) + beams(0.2, 2, 5.0))
    d = det(-2.2, 2.2)
    associate([d], cs, 0.0)
    assert d.status == 'ambiguous' and d.candidates == 2
    for c in cs:
        c.owner = None
    d = det(-2.2, 2.2)
    d.track = Track(1, 0, d.span, range=4.9, rate=0.0, t_range=0.0)
    associate([d], cs, 0.1)
    assert d.status == 'ok' and d.range_m == 5.0


def test_rider_merge_is_one_to_one():
    person = Det(100, 20, 140, 150, 0.9, 0)
    bike_a = Det(95, 90, 150, 200, 0.8, 1)          # under the person: the rider's bike
    bike_b = Det(120, 100, 220, 200, 0.7, 1)        # partly under the person, next to it
    out = merge_riders([person, bike_a, bike_b])
    assert person not in out and len(out) == 2
    assert bike_a.label == 'rider' and bike_a.parts[0][5] == 0 and (bike_a.y1, bike_a.y2) == (20, 200)
    assert bike_b.label == '' and not bike_b.parts


def test_pedestrians_side_by_side_stay_separate():
    a, b = Det(100, 20, 140, 200, 0.9, 0), Det(135, 20, 175, 200, 0.9, 0)
    assert merge_riders([a, b]) == [a, b]


def _sweep(tracker, t, z, bearing_deg=0.0):
    d = det(bearing_deg - 1, bearing_deg + 1)
    tracker.match([d])
    d.range_m, d.status = z, 'ok'
    tracker.update([d], t)
    return d.track


def test_alpha_beta_converges_and_reports_closing_time():
    tr = Tracker()
    for k in range(40):
        t = k * 0.1
        track = _sweep(tr, t, 10.0 - 1.0 * t)
    assert abs(track.rate + 1.0) < 0.05
    state, ttc = closing(track, t)
    assert state == 'closing' and abs(ttc - track.range / 1.0) < 0.3
    assert tr.created == 1 and tr.reinits == 0


def test_closing_is_unknown_until_three_rate_updates():
    tr = Tracker()
    for k in range(3):
        track = _sweep(tr, k * 0.1, 10.0 - 0.2 * k)
        assert closing(track, k * 0.1)[0] == 'unknown'
    track = _sweep(tr, 0.3, 9.4)
    assert closing(track, 0.3)[0] != 'unknown'


def test_stationary_noise_does_not_trigger():
    tr = Tracker()
    noise = [0.03, -0.02, 0.025, -0.03, 0.01, -0.015, 0.03, -0.025] * 10
    states = [closing(_sweep(tr, k * 0.1, 5.0 + e), k * 0.1)[0] for k, e in enumerate(noise)]
    assert 'closing' not in states and states[-1] == 'not_closing'


def test_gap_or_jump_resets_the_rate_and_bumps_the_generation():
    tr = Tracker()
    for k in range(5):
        track = _sweep(tr, k * 0.1, 8.0 - 0.1 * k)
    _sweep(tr, 0.4 + fusion.MAX_GAP_S + 0.05, 7.5)               # missed sweeps: no extrapolated rate
    assert track.gen == 1 and track.n_rate == 0 and track.rate == 0.0
    _sweep(tr, 1.0, 3.0)                                         # 4.5 m jump: a different object
    assert track.gen == 2 and tr.reinits == 2


def test_tracks_drop_after_max_misses_and_never_match_across_groups():
    tr = Tracker()
    _sweep(tr, 0.0, 5.0)
    car = det(-1, 1, cls=2)
    tr.match([car])
    assert car.track.id == 2                                     # a car never continues a person track
    for _ in range(fusion.MAX_MISSES + 1):
        tr.match([])
        tr.update([], 0.0)
    assert tr.tracks == []


def test_a_box_inside_a_long_cluster_ranges_its_own_segment():
    # parked cars bumper to bumper at one distance: one cluster, one box per car
    cs = cluster_sector(beams(-10, 10, 8.0))
    a, b = det(-8, -1, cls=2, x1=100), det(1, 8, cls=2, x1=300)
    associate([a, b], cs, 0.0)
    assert a.status == b.status == 'ok' and a.range_m == b.range_m == 8.0
    assert 40 <= a.cluster.n <= 44 and a.cluster.parent is cs[0] and cs[0].owner is not None


def test_a_wide_close_object_keeps_its_track_when_its_centre_wanders():
    tr = Tracker()
    first = det(-6, 30)
    tr.match([first])
    second = det(2, 36)                         # centre moved 7 deg, spans still overlap 78 %
    tr.match([second])
    assert second.track is first.track and tr.created == 1


def test_fit_yaw_recovers_offset_against_a_wall():
    # three people seen over 2 sweeps, true yaw +12 deg, plus a wall cluster that overlaps everything
    r = math.radians
    people = [(-20, -14), (-3, 2), (10, 18)]
    samples = []
    for k in range(2):
        spans = [(r(lo - 12 + k), r(hi - 12 + k)) for lo, hi in people]
        clusters = [(r(lo + k + 1), r(hi + k - 1)) for lo, hi in people] + [(r(-40), r(40))]
        samples.append((spans, clusters))
    yaw, score, runner, n, _ = fusion.fit_yaw(samples * 20)
    assert abs(math.degrees(yaw) - 12) < 0.15 and n == 120 and runner < 0.8 * score
