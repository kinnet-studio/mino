import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

import mino  # noqa: E402

Y = [0.0, 2.0, 4.0, 6.0]
N = 25


@pytest.fixture
def scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        mino.register()
    except ValueError:
        pass  # already registered
    yield bpy.context
    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")


def hull_mesh(half=False, sharp=None, seam_row=None, offset=(0.0, 0.0, 0.0)):
    """A straight half-round trough of radius 1, open at the top, as a grid; the sections are selected."""
    a = np.linspace(0.0 if half else -np.pi / 2, np.pi / 2, N)
    verts = [(np.sin(t) + offset[0], y + offset[1], -np.cos(t) + offset[2]) for y in Y for t in a]
    faces = [(r * N + k, r * N + k + 1, (r + 1) * N + k + 1, (r + 1) * N + k)
             for r in range(len(Y) - 1) for k in range(N - 1)]
    me = bpy.data.meshes.new("hull")
    me.from_pydata(verts, [], faces)
    me.update()
    for v in me.vertices:
        v.select = False
    for p in me.polygons:
        p.select = False
    for e in me.edges:
        i, j = sorted(e.vertices)
        e.select = i // N == j // N
        if e.select and seam_row is not None and i // N == seam_row:
            e.use_seam = True
        if not e.select and sharp is not None and i % N == sharp:
            e.use_edge_sharp = True
    ob = bpy.data.objects.new("hull", me)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    return ob


def run_edit(**kw):
    before = set(bpy.data.objects)
    bpy.context.tool_settings.mesh_select_mode = (False, True, False)   # else the whole mesh gets selected
    bpy.ops.object.mode_set(mode="EDIT")
    assert bpy.ops.mino.panels(**kw) == {"FINISHED"}
    bpy.ops.object.mode_set(mode="OBJECT")
    (new,) = set(bpy.data.objects) - before
    return new


def coords(ob):
    return np.array([tuple(ob.matrix_world @ v.co) for v in ob.data.vertices])


def seam_positions(ob):
    co = coords(ob)
    return sorted({round(float(co[i, 1]), 4) for e in ob.data.edges if e.use_seam for i in e.vertices})


def test_edit_mode_sections_become_one_mesh_with_seams(scene):
    hull_mesh()
    ob = run_edit(tolerance=10.0)
    assert seam_positions(ob) == [2.0, 4.0]
    assert set(np.round(coords(ob)[:, 1], 4)) == set(Y)
    panel = [d.value for d in ob.data.attributes["panel"].data]
    assert sorted(set(panel)) == [0, 1, 2]


def test_tolerance_is_measured_on_the_paper(scene):
    hull_mesh()
    fine = run_edit(tolerance=1.0, scale=10.0)
    bpy.context.view_layer.objects.active = bpy.data.objects["hull"]
    coarse = run_edit(tolerance=1.0, scale=50.0)
    assert len(coarse.data.polygons) < len(fine.data.polygons)


def test_unit_scale_counts(scene):
    hull_mesh()
    metres = run_edit(tolerance=1.0, scale=50.0)
    bpy.context.view_layer.objects.active = bpy.data.objects["hull"]
    bpy.context.scene.unit_settings.scale_length = 5.0      # the same numbers now mean a larger ship
    larger = run_edit(tolerance=1.0, scale=250.0)
    assert len(larger.data.polygons) == len(metres.data.polygons)


def test_skipped_sections_and_the_seam_that_keeps_one(scene):
    hull_mesh()
    free = run_edit(tolerance=10.0, merge_tolerance=15.0)
    assert seam_positions(free) == []
    bpy.data.objects.remove(bpy.data.objects["hull"])
    hull_mesh(seam_row=1)
    held = run_edit(tolerance=10.0, merge_tolerance=15.0)
    assert seam_positions(held) == [2.0]


def test_sharp_lines_become_folds(scene):
    hull_mesh(sharp=5)
    ob = run_edit(tolerance=60.0)
    want = np.sin(np.linspace(-np.pi / 2, np.pi / 2, N))[5]
    assert min(abs(coords(ob)[:, 0] - want)) < 1e-5


def test_a_mirror_modifier_turns_half_sections_into_whole_panels(scene):
    ob = hull_mesh(half=True)
    ob.location.x = 7.0
    ob.modifiers.new("Mirror", "MIRROR")
    bpy.context.view_layer.update()
    new = run_edit(tolerance=10.0)
    x = coords(new)[:, 0]
    assert abs(x.min() - 6.0) < 1e-5 and abs(x.max() - 8.0) < 1e-5
    new2 = None
    bpy.context.view_layer.objects.active = ob
    new2 = run_edit(tolerance=10.0, mirror=False)
    assert coords(new2)[:, 0].min() > 7.0 - 1e-5


def test_faces_point_away_from_the_inside(scene):
    hull_mesh(offset=(3.0, 0.0, 5.0))
    ob = run_edit(tolerance=10.0)
    for p in ob.data.polygons:
        c = np.array(p.center) - [3.0, 0.0, 5.0]
        assert np.dot(p.normal, c * [1, 0, 1]) > 0


def test_curves_as_sections(scene):
    for y in (2.0, 0.0, 4.0):
        cu = bpy.data.curves.new("sec", "CURVE")
        cu.dimensions = "3D"
        sp = cu.splines.new("POLY")
        a = np.linspace(-np.pi / 2, np.pi / 2, N)
        sp.points.add(N - 1)
        for p, t in zip(sp.points, a):
            p.co = (np.sin(t), y, -np.cos(t), 1.0)
        o = bpy.data.objects.new("sec", cu)
        bpy.context.scene.collection.objects.link(o)
        o.select_set(True)
        bpy.context.view_layer.objects.active = o       # the first one is in the middle
    bpy.context.view_layer.update()
    before = set(bpy.data.objects)
    assert bpy.ops.mino.panels(tolerance=10.0) == {"FINISHED"}
    (new,) = set(bpy.data.objects) - before
    assert seam_positions(new) == [2.0]
    assert bpy.context.view_layer.objects.active is new


def test_bad_selection_is_reported(scene):
    ob = hull_mesh()
    for e in ob.data.edges:
        e.select = sorted(e.vertices)[0] // N == 0 and e.select
    bpy.context.tool_settings.mesh_select_mode = (False, True, False)
    bpy.ops.object.mode_set(mode="EDIT")
    with pytest.raises(RuntimeError, match=r"at least two sections \(1 selected\)"):
        bpy.ops.mino.panels()


def test_scale_comes_from_paper_model_when_installed(scene):
    from mino.blender.panels import paper_scale

    class Settings:
        scale = 200.0

    class Scene:
        paper_model = Settings()

    assert paper_scale(Scene()) == 200.0
    assert paper_scale(object()) == 1.0
