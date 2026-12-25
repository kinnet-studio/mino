"""Read two rails from the Blender selection as world-space polylines."""
from __future__ import annotations

import math

import numpy as np

from ..core.errors import LoftError


def chains_from_edges(coords, edges):
    """Group edges into ordered open chains of vertex indices.

    Pure Python so it can be unit-tested without bpy. Raises LoftError for
    closed loops or branching selections.
    """
    adj: dict[int, list[int]] = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    for v, nb in adj.items():
        if len(nb) > 2:
            raise LoftError(f"selected edges branch at vertex {v}; select simple edge chains")
    seen = set()
    chains = []
    ends = sorted(v for v, nb in adj.items() if len(nb) == 1)
    for start in ends:
        if start in seen:
            continue
        chain = [start]
        seen.add(start)
        prev, cur = None, start
        while True:
            nxt = [w for w in adj[cur] if w != prev]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            if cur in seen:
                break
            chain.append(cur)
            seen.add(cur)
        chains.append(chain)
    if len(seen) != len(adj):
        raise LoftError("a selected edge loop is closed; rails must be open chains")
    return chains


def _bezier_rail(obj, samples, oversample=4):
    from mathutils.geometry import interpolate_bezier

    spline = obj.data.splines[0]
    if spline.use_cyclic_u:
        raise LoftError(f"'{obj.name}' is a closed curve; rails must be open")
    bps = spline.bezier_points
    nseg = len(bps) - 1
    if nseg < 1:
        raise LoftError(f"'{obj.name}' needs at least 2 control points")
    res = max(2, math.ceil(samples * oversample / nseg) + 1)
    mw = obj.matrix_world
    rot = mw.to_3x3()
    pts, tans = [], []
    for k in range(nseg):
        p0, p1 = bps[k], bps[k + 1]
        seg = interpolate_bezier(p0.co, p0.handle_right, p1.handle_left, p1.co, res)
        for idx, q in enumerate(seg):
            if k > 0 and idx == 0:
                continue
            t = idx / (res - 1)
            d = (3 * (1 - t) ** 2 * (p0.handle_right - p0.co)
                 + 6 * (1 - t) * t * (p1.handle_left - p0.handle_right)
                 + 3 * t ** 2 * (p1.co - p1.handle_left))
            pts.append(mw @ q)
            tans.append(rot @ d)
    return np.array([list(p) for p in pts], float), np.array([list(t) for t in tans], float)


def _poly_rail(obj):
    spline = obj.data.splines[0]
    if spline.use_cyclic_u:
        raise LoftError(f"'{obj.name}' is a closed curve; rails must be open")
    mw = obj.matrix_world
    return np.array([list(mw @ p.co.xyz) for p in spline.points], float), None


def _evaluated_rail(obj, context):
    dg = context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        coords = [tuple(v.co) for v in me.vertices]
        edges = [tuple(e.vertices) for e in me.edges]
    finally:
        ev.to_mesh_clear()
    chains = chains_from_edges(coords, edges)
    if len(chains) != 1:
        raise LoftError(f"'{obj.name}' evaluates to {len(chains)} chains; expected 1")
    from mathutils import Vector

    mw = obj.matrix_world
    return np.array([list(mw @ Vector(coords[i])) for i in chains[0]], float), None


def curve_rail(obj, context, samples, oversample=4):
    cu = obj.data
    if len(cu.splines) != 1:
        raise LoftError(f"'{obj.name}' has {len(cu.splines)} splines; separate them so each rail has one")
    kind = cu.splines[0].type
    if kind == "BEZIER":
        return _bezier_rail(obj, samples, oversample)
    if kind == "POLY":
        return _poly_rail(obj)
    return _evaluated_rail(obj, context)


def edit_mode_rails(obj):
    import bmesh

    bm = bmesh.from_edit_mesh(obj.data)
    bm.verts.index_update()
    bm.verts.ensure_lookup_table()
    edges = [(e.verts[0].index, e.verts[1].index) for e in bm.edges if e.select]
    if not edges:
        raise LoftError("select the edges of two rail chains")
    coords = [tuple(v.co) for v in bm.verts]
    chains = chains_from_edges(coords, edges)
    if len(chains) != 2:
        raise LoftError(f"{len(chains)} edge chains selected; expected 2")
    chains.sort(key=min)
    mw = obj.matrix_world
    rails = []
    for chain in chains:
        rails.append((np.array([list(mw @ bm.verts[i].co) for i in chain], float), None))
    return rails[0], rails[1]


def order_sections(rails_by_name: dict, first: str) -> list[str]:
    """Greedy nearest-centroid chain of section names starting at `first`."""
    centroids = {name: np.asarray(pts, dtype=float).mean(axis=0) for name, (pts, _) in rails_by_name.items()}
    ordered, remaining = [first], [n for n in rails_by_name if n != first]
    while remaining:
        last = centroids[ordered[-1]]
        nxt = min(remaining, key=lambda n: float(np.linalg.norm(centroids[n] - last)))
        ordered.append(nxt)
        remaining.remove(nxt)
    return ordered


def get_sections(context, samples, adaptive=0.0):
    """Two rails from Edit Mode chains, or two or more curves ordered from the active one.

    With adaptive > 0, Bezier rails are evaluated 16x denser than Samples (4x otherwise) so the
    clustered samples land on the curve rather than on chords of the evaluated polyline.
    """
    obj = context.active_object
    if context.mode == "EDIT_MESH" and obj is not None and obj.type == "MESH":
        a, b = edit_mode_rails(obj)
        return [a, b]
    curves = [o for o in context.selected_objects if o.type == "CURVE"]
    if len(curves) < 2:
        raise LoftError(f"select at least two curve objects ({len(curves)} selected), "
                        "or two edge chains in Edit Mode")
    oversample = 16 if adaptive > 0 else 4
    rails_by_name = {o.name: curve_rail(o, context, samples, oversample) for o in curves}
    first = obj.name if obj in curves else curves[0].name
    return [rails_by_name[name] for name in order_sections(rails_by_name, first)]


def order_along(points) -> list[int]:
    """Section indices from one end of the body to the other, whatever is active or selected first."""
    c = np.array([np.asarray(p, dtype=float).mean(axis=0) for p in points])
    axis = np.linalg.svd(c - c.mean(axis=0))[2][0]
    names = {str(k): (p, None) for k, p in enumerate(points)}
    return [int(k) for k in order_sections(names, str(int((c @ axis).argmin())))]


def edit_mode_sections(obj):
    """World-space points, marked points and a keep flag for every selected edge chain.

    A point is marked where a sharp edge that is not selected itself leaves the section; a section is kept
    when all its edges are seams.
    """
    import bmesh

    bm = bmesh.from_edit_mesh(obj.data)
    bm.verts.index_update()
    bm.verts.ensure_lookup_table()
    chosen = [e for e in bm.edges if e.select]
    if not chosen:
        raise LoftError("select the edges of at least two sections")
    chains = chains_from_edges(None, [(e.verts[0].index, e.verts[1].index) for e in chosen])
    seam = {frozenset((e.verts[0].index, e.verts[1].index)): e.seam for e in chosen}
    mw = obj.matrix_world
    points, marks, keep = [], [], []
    for chain in chains:
        points.append(np.array([list(mw @ bm.verts[i].co) for i in chain], float))
        marks.append([k for k, i in enumerate(chain)
                      if any(not e.smooth and not e.select for e in bm.verts[i].link_edges)])
        keep.append(all(seam[frozenset(pair)] for pair in zip(chain, chain[1:])))
    return points, marks, keep


def get_body_sections(context, samples=200):
    """Sections for panels, in order along the body: (points, marks, keep) from edge chains or curves."""
    obj = context.active_object
    if context.mode == "EDIT_MESH" and obj is not None and obj.type == "MESH":
        points, marks, keep = edit_mode_sections(obj)
    else:
        curves = [o for o in context.selected_objects if o.type == "CURVE"]
        points = [curve_rail(o, context, samples)[0] for o in curves]
        marks, keep = [[] for _ in curves], [False] * len(curves)
    if len(points) < 2:
        raise LoftError(f"select at least two sections ({len(points)} selected): "
                        "edge chains in Edit Mode, or curves in Object Mode")
    order = order_along(points)
    return [points[k] for k in order], [marks[k] for k in order], [keep[k] for k in order]


def mirror_plane(obj):
    """Point and normal of the object's Mirror modifier, or of its own X axis when it has none."""
    axis, frame, found = 0, obj.matrix_world, False
    for mod in obj.modifiers:
        if mod.type == "MIRROR" and any(mod.use_axis):
            axis, found = list(mod.use_axis).index(True), True
            if mod.mirror_object is not None:
                frame = mod.mirror_object.matrix_world
            break
    return np.array(frame.translation), np.array(frame.to_3x3().col[axis]), found
