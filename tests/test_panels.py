import numpy as np
import pytest

from mino.core.errors import LoftError
from mino.core.panels import (PanelParams, _Gap, build_panels, choose_sections, distance_to_faces, face_twist,
                              find_knuckles, mirror_sections, orient_sections)


def arc(y, radius, count=80, end=np.pi / 2, lift=0.0):
    a = np.linspace(0.0, end, count)
    return np.c_[radius * np.cos(a), np.full(count, float(y)), radius * np.sin(a) + lift]


def box_section(y, width, height):
    """Down one side and along the bottom, with one sharp corner."""
    return np.array([[width, y, height], [width, y, 0.0], [0.0, y, 0.0]], dtype=float)


CONE = [arc(0, 1.0), arc(3, 1.1), arc(6, 1.0)]
CONE_FULL = [arc(0, 1.0, end=np.pi), arc(3, 1.1, end=np.pi), arc(6, 1.0, end=np.pi)]


def edges_of(faces):
    count = {}
    for f in faces:
        for a, b in zip(f, f[1:] + f[:1]):
            key = (min(a, b), max(a, b))
            count[key] = count.get(key, 0) + 1
    return count


def test_outline_stays_within_the_tolerance():
    r = build_panels(CONE, PanelParams(tolerance=0.002, knuckle_angle=180))
    assert r.report.max_error <= 0.002
    assert r.report.panels == 2
    assert not r.warnings


def test_dropping_flat_folds_does_not_break_the_tolerance():
    r = build_panels(CONE, PanelParams(tolerance=0.001, knuckle_angle=180, flat_angle=5.0))
    assert r.report.max_error <= 0.001


def test_a_coarser_tolerance_needs_fewer_folds():
    fine = build_panels(CONE, PanelParams(tolerance=0.001, knuckle_angle=180)).report.folds
    coarse = build_panels(CONE, PanelParams(tolerance=0.01, knuckle_angle=180)).report.folds
    assert coarse < fine / 2


def test_neighbouring_panels_share_their_edges():
    r = build_panels(CONE, PanelParams(tolerance=0.002, knuckle_angle=180))
    shared = edges_of(r.faces)
    assert r.seam_edges
    assert all(shared[(min(e), max(e))] == 2 for e in r.seam_edges)
    seam_y = {round(float(r.verts[v][1]), 6) for e in r.seam_edges for v in e}
    assert seam_y == {3.0}


def test_a_warped_surface_gets_narrow_strips_instead_of_split_faces():
    """Two straight sections need no fold for their outline, but one face between them would be warped."""
    level = np.array([[0, 0, 0], [1, 0, 0]], dtype=float)
    turned = np.array([[0, 2, 0], [np.cos(0.12), 2, np.sin(0.12)]], dtype=float)
    p = PanelParams(tolerance=0.004)
    assert face_twist(np.vstack([level, turned[::-1]])) > p.planar_limit
    r = build_panels([level, turned], p)
    assert r.report.split_faces == 0
    assert r.report.folds > 0
    assert max(face_twist(r.verts[list(f)]) for f in r.faces) <= p.planar_limit


def test_sections_already_described_by_their_neighbours_are_left_out():
    straight = [arc(y, 1.0 + 0.1 * y) for y in (0, 1, 2, 3)]
    p = PanelParams(tolerance=0.005, merge_tolerance=0.005, knuckle_angle=180)
    r = build_panels(straight, p)
    assert r.kept == [0, 3]
    assert r.report.max_skipped_error <= 0.005


def test_a_section_that_sticks_out_is_kept():
    bulged = [arc(0, 1.0), arc(1, 1.0), arc(2, 1.2), arc(3, 1.2)]
    r = build_panels(bulged, PanelParams(tolerance=0.005, merge_tolerance=0.02, knuckle_angle=180))
    assert 1 in r.kept and 2 in r.kept


def test_choose_sections_checks_every_section_it_skips():
    bulged = [arc(0, 1.0), arc(1, 1.0), arc(2, 1.2), arc(3, 1.2)]
    p = PanelParams(tolerance=0.005, merge_tolerance=0.02)
    assert choose_sections(bulged, [[]] * 4, p) == [0, 1, 2, 3]
    p.merge_tolerance = 0.2
    assert choose_sections(bulged, [[]] * 4, p) == [0, 3]


def test_keep_forces_a_section():
    straight = [arc(y, 1.0) for y in (0, 1, 2, 3)]
    p = PanelParams(tolerance=0.005, merge_tolerance=0.005, knuckle_angle=180)
    assert build_panels(straight, p).kept == [0, 3]
    assert build_panels(straight, p, keep=[2]).kept == [0, 2, 3]


def test_no_panel_is_longer_than_the_limit():
    straight = [arc(y, 1.0) for y in range(0, 11)]
    p = PanelParams(tolerance=0.005, merge_tolerance=0.005, max_length=4.0, knuckle_angle=180)
    kept = build_panels(straight, p).kept
    assert len(kept) == 4
    assert max(np.diff(kept)) <= 4


def test_every_section_is_kept_without_a_merge_tolerance():
    straight = [arc(y, 1.0) for y in (0, 1, 2, 3)]
    assert choose_sections(straight, [[]] * 4, PanelParams(tolerance=0.01)) == [0, 1, 2, 3]


def test_a_corner_becomes_a_fold_that_runs_through_every_panel():
    r = build_panels([box_section(0, 2, 1), box_section(1, 2.5, 1.2), box_section(2, 2, 1)],
                     PanelParams(tolerance=0.01))
    corners = [v for v in r.verts if abs(v[2]) < 1e-9 and v[0] > 1]
    assert len(corners) == 3
    assert len(r.faces) == 4


def test_a_marked_point_becomes_a_fold():
    p = PanelParams(tolerance=0.05, knuckle_angle=180)
    a, b = arc(0, 1.0, 41), arc(2, 1.0, 41)
    r = build_panels([a, b], p, marks=[[7], [7]])
    assert min(np.linalg.norm(r.verts - a[7], axis=1)) < 1e-9
    assert min(np.linalg.norm(r.verts - b[7], axis=1)) < 1e-9


def test_sections_may_run_in_opposite_directions():
    out = orient_sections([arc(0, 1.0), arc(1, 1.0)[::-1]])
    assert np.allclose(out[1][0], [1.0, 1.0, 0.0])
    r = build_panels([arc(0, 1.0), arc(1, 1.0)[::-1]], PanelParams(tolerance=0.01, knuckle_angle=180))
    assert r.report.max_twist < 1e-6


def test_different_mark_counts_name_the_section():
    with pytest.raises(LoftError, match="section 2 has 0 marked points, section 1 has 1"):
        build_panels(CONE, PanelParams(tolerance=0.01, knuckle_angle=180), marks=[[20], [], [20]])


def test_a_mark_at_the_end_of_a_section_does_not_count():
    r = build_panels(CONE, PanelParams(tolerance=0.01, knuckle_angle=180), marks=[[0, 20], [20], [20, 79]])
    assert r.report.panels == 2


def test_corners_that_not_every_section_has_are_followed_as_curves():
    secs = [box_section(0, 2, 1), arc(3, 1.5, end=np.pi / 2), box_section(6, 2, 1)]
    r = build_panels(secs, PanelParams(tolerance=0.02, planar_limit=1.0))
    assert r.report.max_error <= 0.02
    assert any("corners" in w for w in r.warnings)


def test_too_few_folds_is_reported():
    r = build_panels(CONE, PanelParams(tolerance=1e-5, knuckle_angle=180, max_folds=4))
    assert any("not enough" in w for w in r.warnings)


@pytest.mark.parametrize("sections, tolerance", [([arc(0, 1.0)], 0.01), (CONE, 0.0)])
def test_bad_input_is_refused(sections, tolerance):
    with pytest.raises(LoftError):
        build_panels(sections, PanelParams(tolerance=tolerance))


def test_find_knuckles():
    assert find_knuckles(box_section(0, 2, 1), 30) == [1]
    assert find_knuckles(arc(0, 1.0), 30) == []


def test_distance_to_faces():
    verts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    d = distance_to_faces([[0.5, 0.5, 2.0], [2.0, 0.5, 0.0], [0.2, 0.3, 0.0]], verts, [(0, 1, 2, 3)])
    assert np.allclose(d, [2.0, 1.0, 0.0])


def half_arc(y, start=0.0, end=np.pi / 2, radius=1.0):
    """From the bottom centre (or `start` radians away from it) up one side."""
    a = np.linspace(start, end, 30)
    return np.c_[radius * np.sin(a), np.full(30, float(y)), -radius * np.cos(a)]


def test_mirroring_a_half_section_shares_the_centre_point():
    full, marks = mirror_sections([half_arc(0), half_arc(1)[::-1]], [[10], [19]], (0, 0, 0), (1, 0, 0))
    assert [len(s) for s in full] == [59, 59]
    for s in full:
        assert np.allclose(s[::-1] * [-1, 1, 1], s)      # symmetric
    assert [np.round(full[0][i, 0], 6) for i in marks[0]] == [np.round(x * full[0][-1, 0], 6) for x in
                                                             (-np.sin(10 / 29 * np.pi / 2), np.sin(10 / 29 * np.pi / 2))]
    assert np.allclose(np.sort(full[1][marks[1], 0]), np.sort(full[0][marks[0], 0]))


def test_mirroring_bridges_a_gap_at_the_centre():
    full, _ = mirror_sections([half_arc(0, start=0.2)], [[]], (0, 0, 0), (1, 0, 0))
    assert len(full[0]) == 60


def test_a_half_that_touches_the_mirror_twice_is_refused():
    with pytest.raises(LoftError, match="section 2"):
        mirror_sections([half_arc(0), half_arc(1, end=np.pi)], [[], []], (0, 0, 0), (1, 0, 0))


def test_a_section_on_both_sides_of_the_mirror_is_refused():
    with pytest.raises(LoftError, match="both sides"):
        mirror_sections([half_arc(0, start=-1.0)], [[]], (0, 0, 0), (1, 0, 0))


@pytest.mark.parametrize("flip", [False, True])
def test_faces_point_outward(flip):
    secs = [s[::-1] if flip else s for s in CONE_FULL]
    r = build_panels(secs, PanelParams(tolerance=0.01, knuckle_angle=180))
    for f in r.faces:
        P = r.verts[list(f)]
        n = np.cross(P[1] - P[0], P[2] - P[0])
        assert n @ (P.mean(axis=0) * [1, 0, 1]) > 0


def hollow(y, w, hollow_share, count=80):
    """A hull-like section: straight or hollow at the top, rounded at the bottom."""
    t = np.linspace(0.0, 1.0, count)
    x = w * (1.0 - t ** 4) - hollow_share * np.sin(np.pi * t) ** 2
    return np.c_[x, np.full(count, float(y)), 2.0 * (1.0 - t)]


BOW = [hollow(0, 0.5, 0.15), hollow(1.5, 0.8, 0.22), hollow(3, 1.0, 0.18), hollow(4.5, 1.1, 0.10), hollow(6, 1.15, 0.04),
       hollow(7.5, 1.2, 0.0)]


def sideways_turns(x_rows):
    """How far each fold line turns along the surface at every inner section, in degrees."""
    out = []
    for k in range(1, len(x_rows) - 1):
        for j in range(1, len(x_rows[k]) - 1):
            a, b, c = x_rows[k - 1][j], x_rows[k][j], x_rows[k + 1][j]
            t = x_rows[k][j + 1] - x_rows[k][j - 1]
            u, v = (b - a) / np.linalg.norm(b - a), (c - b) / np.linalg.norm(c - b)
            out.append(np.degrees(abs((v - u) @ t) / np.linalg.norm(t)))
    return np.array(out)


def fold_rows(fairness):
    params = PanelParams(tolerance=0.004, knuckle_angle=180, fairness=fairness)
    gap = _Gap([np.asarray(s, float) for s in BOW], params)
    x, ok = gap.fewest()
    assert ok
    return gap.points(x)


def test_fairness_keeps_fold_lines_from_wandering():
    loose, fair = sideways_turns(fold_rows(0.0)), sideways_turns(fold_rows(1.0))
    assert fair.max() < 0.5 * loose.max()


def test_fairness_does_not_break_the_tolerance():
    r = build_panels(BOW, PanelParams(tolerance=0.004, knuckle_angle=180, fairness=1.0))
    assert r.report.max_error <= 0.004
    assert r.report.max_twist <= 0.01


@pytest.mark.parametrize("fairness", [0.0, 1.0])
def test_the_sparse_jacobian_equals_one_point_at_a_time(fairness):
    gap = _Gap([np.asarray(s, float) for s in BOW], PanelParams(tolerance=0.004, fairness=fairness))
    x = gap.start(7)
    f = gap.residuals(x)[0]
    J = gap.jacobian(x, f)
    m, n = x.shape
    turns = m * (n - 1) + (m - 1) * (n - 1)
    for k in range(m):
        for j in range(1, n - 1):
            y = x.copy()
            y[k, j] += 1e-5
            want = (gap.residuals(y)[0] - f) / 1e-5
            for i in range(turns, len(f)):
                if (i - turns) % (n - 2) != j - 1:
                    want[i] = 0.0       # the direction in which the lines beside it are measured: left out
            assert np.allclose(J[:, k * (n - 2) + j - 1], want, atol=1e-6 * abs(J).max())
