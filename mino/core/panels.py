"""Panels between cross-sections, for papercraft hulls and fuselages.

Given sections of a body (ribs, frames), find fold lines that run the whole length of the body so that
every section is followed within a tolerance with as few folds as possible, every face is flat enough to
unfold, and neighbouring panels share their edge vertex for vertex. Sections that their neighbours already
describe within a tolerance are left out, which makes fewer, longer panels.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .errors import LoftError
from .rails import bend_points, bend_profile, dedupe_indices, resample

SAMPLES = 160          # points per gap at which a section is compared with its folded outline
MIN_STRIP = 0.02       # narrowest strip, as a share of an even one
BEND_SHARE = 0.7       # share of the starting fold lines placed by bending, the rest evenly
LM_STEPS = 60
FAIR_TURN = np.radians(5.0)     # with fairness 1, a turn this large counts as much as an error at the tolerance


@dataclass
class PanelParams:
    tolerance: float                # largest distance between a section and its folded outline
    merge_tolerance: float = 0.0    # a section this close to the panel that skips it is left out; 0 keeps all
    max_length: float = 0.0         # longest panel along the body; 0 = no limit
    knuckle_angle: float = 30.0     # degrees; sharper bends of a section are always folds
    planar_limit: float = 0.008     # largest vertex offset over face radius (Paper Model refuses 0.01)
    min_width: float = 0.0          # strips narrower than this are avoided where possible; 0 = no preference
    max_folds: int = 40             # most strips between two knuckles
    flat_angle: float = 0.5         # degrees; folds flatter than this are dropped
    fairness: float = 0.0           # how much fold lines are kept from wandering along the sections; 0 = not at all


@dataclass
class PanelReport:
    sections: int
    panels: int
    strips: int                     # strips across the widest panel
    folds: int                      # fold lines over all panels
    split_faces: int                # quads that had to be split into two triangles
    max_error: float                # kept sections: largest distance to the mesh outline
    max_skipped_error: float        # left-out sections: largest distance to the mesh
    max_twist: float                # largest vertex offset over face radius of the final faces


@dataclass
class PanelResult:
    verts: np.ndarray
    faces: list
    panel: np.ndarray               # panel index per face
    seam_edges: list                # edges along the inner sections, where panels are glued
    kept: list                      # indices of the sections used
    section_verts: list             # vertex indices along each kept section
    report: PanelReport
    warnings: list = field(default_factory=list)


def face_twist(points) -> float:
    """Largest distance of a corner from the face's plane over the face's radius.

    The same measure as Blender's Paper Model add-on, which refuses faces above 0.01.
    """
    P = np.asarray(points, dtype=float)
    if len(P) < 4:
        return 0.0
    c = P.mean(axis=0)
    Q = P - c
    n = np.cross(Q, np.roll(Q, -1, axis=0)).sum(axis=0)
    ln = np.linalg.norm(n)
    radius = np.linalg.norm(Q, axis=1).max()
    if ln < 1e-15 or radius < 1e-12:
        return 0.0
    return float(np.abs(Q @ (n / ln)).max() / radius)


def _length_param(points):
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    return s


def _at(points, s, x):
    return np.column_stack([np.interp(x, s, points[:, k]) for k in range(3)])


def orient_sections(sections) -> list[np.ndarray]:
    """Clean copies that all start at the same side of the body."""
    out = []
    for k, sec in enumerate(sections):
        P = np.asarray(sec, dtype=float).reshape(-1, 3)
        P = P[dedupe_indices(P)] if len(P) else P
        if len(P) < 2:
            raise LoftError(f"section {k + 1} needs at least 2 distinct points")
        if out:
            Q = out[-1]
            same = np.linalg.norm(P[0] - Q[0]) + np.linalg.norm(P[-1] - Q[-1])
            swapped = np.linalg.norm(P[-1] - Q[0]) + np.linalg.norm(P[0] - Q[-1])
            if swapped < same:
                P = P[::-1].copy()
        out.append(P)
    return out


def find_knuckles(points, angle: float) -> list[int]:
    """Indices of the inner points at which the polyline turns by more than `angle` degrees."""
    d = np.diff(points, axis=0)
    d = d / np.linalg.norm(d, axis=1)[:, None]
    turn = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", d[:-1], d[1:]), -1.0, 1.0)))
    return [int(k) + 1 for k in np.flatnonzero(turn > angle)]


def mirror_sections(sections, marks, point, normal, snap: float = 1e-3):
    """Whole sections and their marks from halves that end at (or near) a mirror plane.

    A half whose end lies within `snap` (a share of its length) of the plane shares that point with its mirror
    image; otherwise a straight piece joins the two, as on a flat keel.
    """
    c, n = np.asarray(point, dtype=float), np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    out, out_marks = [], []
    for k, (sec, own) in enumerate(zip(sections, marks)):
        P = np.asarray(sec, dtype=float).reshape(-1, 3)
        if len(P) < 2:
            raise LoftError(f"section {k + 1} needs at least 2 distinct points")
        near = snap * _length_param(P)[-1]
        d = (P - c) @ n
        if d.min() < -near and d.max() > near:
            raise LoftError(f"section {k + 1} lies on both sides of the mirror plane; "
                            "select one half or turn Mirror off")
        if max(abs(d[0]), abs(d[-1])) <= near:
            raise LoftError(f"section {k + 1} touches the mirror plane at both ends; its mirrored half would close it")
        own = [int(i) for i in own]
        if abs(d[-1]) < abs(d[0]):
            P, d, own = P[::-1].copy(), d[::-1], [len(P) - 1 - i for i in own]
        shared = abs(d[0]) <= near
        if shared:
            P = P.copy()
            P[0] -= d[0] * n
        M = P - 2.0 * ((P - c) @ n)[:, None] * n
        shift = len(P) - 1 if shared else len(P)
        out.append(np.vstack([M[::-1], P[1:] if shared else P]))
        out_marks.append(sorted({len(P) - 1 - i for i in own} | {i + shift for i in own}))
    return out, out_marks


class _Gap:
    """The part of every kept section between two neighbouring knuckles."""

    def __init__(self, parts, params: PanelParams):
        self.params = params
        self.parts = parts
        self.s = [_length_param(p) for p in parts]
        self.s = [s / s[-1] for s in self.s]
        # the section's own points are samples too, so a corner between samples is not missed
        self.t = [np.union1d(np.linspace(0.0, 1.0, SAMPLES), s) for s in self.s]
        self.pts = [_at(p, s, t) for p, s, t in zip(parts, self.s, self.t)]

    def start(self, strips: int) -> np.ndarray:
        """Positions on every section: the same shares of length and bending, summed over the sections."""
        grid = np.linspace(0.0, 1.0, 401)
        bend = np.zeros_like(grid)
        for p in self.parts:
            if len(p) > 2:
                knots, theta = bend_profile(resample(p, bend_points(p, 60)).points)
                bend += np.interp(grid, knots, theta)
        share = BEND_SHARE if bend[-1] > 0.05 else 0.0
        u = (1.0 - share) * grid + (share * bend / bend[-1] if share else 0.0)
        x = np.interp(np.linspace(0.0, 1.0, strips + 1), u, grid)
        x[0], x[-1] = 0.0, 1.0
        return np.tile(x, (len(self.parts), 1))

    def points(self, x) -> np.ndarray:
        return np.stack([_at(p, s, row) for p, s, row in zip(self.parts, self.s, x)])

    def errors(self, x, P) -> np.ndarray:
        """(sections, strips): largest distance of a section from its chord, strip by strip."""
        out = np.zeros((x.shape[0], x.shape[1] - 1))
        for k in range(x.shape[0]):
            t, pts = self.t[k], self.pts[k]
            j = np.clip(np.searchsorted(x[k], t, side="right") - 1, 0, x.shape[1] - 2)
            a, b = P[k][j], P[k][j + 1]
            d = b - a
            f = np.clip(np.einsum("ij,ij->i", pts - a, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-18), 0, 1)
            np.maximum.at(out[k], j, np.linalg.norm(pts - a - f[:, None] * d, axis=1))
        return out

    @staticmethod
    def twists(P) -> np.ndarray:
        """(panels, strips): signed corner offset over face radius of every quad."""
        a, b, c, d = P[:-1, :-1], P[:-1, 1:], P[1:, 1:], P[1:, :-1]
        n = np.cross(c - a, d - b)
        ln = np.maximum(np.linalg.norm(n, axis=-1), 1e-15)
        m = (a + b + c + d) / 4.0
        r = np.max([np.linalg.norm(q - m, axis=-1) for q in (a, b, c, d)], axis=0)
        # a quad's corners lie at +-half the distance between its diagonals from its mean plane
        return 0.5 * np.einsum("...i,...i->...", b - a, n) / ln / np.maximum(r, 1e-15)

    @staticmethod
    def turns(P) -> np.ndarray:
        """(inner sections, inner lines): how far a fold line turns along the section it crosses, in radians."""
        d = np.diff(P, axis=0)
        d = d / np.maximum(np.linalg.norm(d, axis=-1), 1e-15)[..., None]
        t = P[1:-1, 2:] - P[1:-1, :-2]
        t = t / np.maximum(np.linalg.norm(t, axis=-1), 1e-15)[..., None]
        return np.einsum("...i,...i->...", d[1:, 1:-1] - d[:-1, 1:-1], t)

    def residuals(self, x):
        """The terms to minimise, and the worst outline and flatness ratios.

        Per section and strip, per panel and strip, then per inner section and inner line (its turn). The first
        two are squared ratios, so that the worst ones count most. A strip that is too narrow adds to its
        section's term.
        """
        P = self.points(x)
        e = self.errors(x, P) / self.params.tolerance
        w = self.twists(P) / self.params.planar_limit
        section = e * e
        if self.params.min_width > 0 and x.shape[1] > 2:
            width = np.linalg.norm(np.diff(P, axis=1), axis=2)
            section = section + np.maximum(0.0, 1.0 - width / self.params.min_width)
        terms = [section.ravel(), (w * np.abs(w)).ravel()]
        if self.params.fairness > 0:
            terms.append(self.params.fairness * self.turns(P).ravel() / FAIR_TURN)
        return np.concatenate(terms), float(e.max()), float(np.abs(w).max()) if w.size else 0.0

    def jacobian(self, x, f) -> np.ndarray:
        """Change of every term with every inner fold point, section by section.

        A fold point touches only its two strips on its own section, the quads around it and the turns of its own
        line, so few evaluations are enough: every second line and every second section (third with turns) move
        at once. One small effect is left out: a point also tilts the direction in which the turns of the two
        lines beside it are measured.
        """
        m, n = x.shape
        h, fair = 1e-5, self.params.fairness > 0
        apart = 3 if fair else 2
        quads = m * (n - 1)                 # where the terms of the quads and of the turns start in f
        turns = quads + (m - 1) * (n - 1)
        J = np.zeros((len(f), m * (n - 2)))
        for pk in range(min(apart, m)):
            for pj in (0, 1):
                y = x.copy()
                y[pk::apart, 1 + pj:n - 1:2] += h
                d = (self.residuals(y)[0] - f) / h
                for k in range(pk, m, apart):
                    for j in range(1 + pj, n - 1, 2):
                        rows = [k * (n - 1) + j - 1, k * (n - 1) + j]
                        for p in (k - 1, k):
                            if 0 <= p < m - 1:
                                rows += [quads + p * (n - 1) + j - 1, quads + p * (n - 1) + j]
                        if fair:
                            rows += [turns + s * (n - 2) + j - 1 for s in (k - 2, k - 1, k) if 0 <= s < m - 2]
                        J[rows, k * (n - 2) + j - 1] = d[rows]
        return J

    def solve(self, strips: int):
        """Slide the fold lines along the sections until outline and flatness are within limits.

        Levenberg-Marquardt on the terms of `residuals`.
        """
        x = self.start(strips)
        m, n = x.shape
        f, e, w = self.residuals(x)

        def key(e, w, f):
            """Within both limits first, then the smallest sum of squares."""
            return max(e, w, 1.0), float(f @ f)

        best = (key(e, w, f), x)
        if n < 3:
            return x, e, w
        lam = 1e-2
        gap = MIN_STRIP / strips
        for _ in range(LM_STEPS):
            J = self.jacobian(x, f)
            A, g = J.T @ J, J.T @ f
            improved = False
            for _ in range(8):
                step = np.linalg.solve(A + lam * (np.diag(np.diag(A)) + 1e-9 * np.eye(len(A))), -g)
                y = x.copy()
                y[:, 1:n - 1] += np.clip(step, -0.1, 0.1).reshape(m, n - 2)
                y[:, 0], y[:, -1] = 0.0, 1.0
                if (np.diff(y, axis=1) > gap).all():
                    fb, e1, w1 = self.residuals(y)
                    if fb @ fb < f @ f:
                        gain = 1.0 - (fb @ fb) / (f @ f)
                        x, e, w, f = y, e1, w1, fb
                        lam = max(lam * 0.3, 1e-9)
                        improved = True
                        if key(e, w, f) < best[0]:
                            best = (key(e, w, f), x)
                        break
                lam *= 4.0
            if not improved or gain < (1e-3 if max(e, w) <= 1.0 else 1e-5):
                break
        x = best[1]
        _, e, w = self.residuals(x)
        return x, e, w

    def fewest(self):
        """The first strip count that meets outline and flatness, else the first that meets the outline."""
        fallback = None
        for strips in range(1, self.params.max_folds + 1):
            x, e, w = self.solve(strips)
            if e <= 1.0 and w <= 1.0:
                return x, True
            if e <= 1.0 and fallback is None:
                fallback = (strips, x)
            if fallback is not None and strips >= 2 * fallback[0] + 2:
                break
        if fallback is None:
            return x, False
        return fallback[1], True


def _triangles(face):
    return [(face[0], face[k], face[k + 1]) for k in range(1, len(face) - 1)]


def distance_to_faces(points, verts, faces) -> np.ndarray:
    """Distance of every point to the nearest of the faces (each fanned into triangles)."""
    tri = np.array([t for f in faces for t in _triangles(f)], dtype=int)
    a, b, c = (verts[tri[:, k]] for k in range(3))
    P = np.asarray(points, dtype=float)[:, None, :]
    best = np.full((len(P), len(tri)), np.inf)
    for p, q in ((a, b), (b, c), (c, a)):
        d = q - p
        t = np.clip(((P - p) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-18), 0.0, 1.0)
        best = np.minimum(best, np.linalg.norm(P - p - t[..., None] * d, axis=-1))
    n = np.cross(b - a, c - a)
    area = np.linalg.norm(n, axis=-1)
    ok = area > 1e-15
    n = n / np.where(ok, area, 1.0)[:, None]
    h = ((P - a) * n).sum(-1)
    foot = P - h[..., None] * n
    inside = ok & np.ones_like(h, dtype=bool)
    for p, q in ((a, b), (b, c), (c, a)):
        inside &= (np.cross(q - p, foot - p) * n).sum(-1) >= 0.0
    return np.where(inside, np.minimum(best, np.abs(h)), best).min(axis=1)


def _split_at(points, marks):
    cuts = [0, *marks, len(points) - 1]
    return [points[a:b + 1] for a, b in zip(cuts, cuts[1:])]


def _dense(points, marks, count=24):
    """The section as `count` even steps per gap between marks, for comparing sections with each other."""
    rows = []
    for part in _split_at(points, marks):
        s = _length_param(part)
        rows.append(_at(part, s, np.linspace(0.0, s[-1], count + 1)))
    return np.vstack([rows[0]] + [r[1:] for r in rows[1:]])


def choose_sections(sections, marks, params: PanelParams, required=()) -> list[int]:
    """Indices of the sections to keep: fewest panels, then the smallest summed squared error.

    A panel may skip sections that lie within merge_tolerance of the straight-ruled surface between its two
    ends, and only while it is no longer than max_length. `required` sections are always kept.
    """
    m = len(sections)
    if params.merge_tolerance <= 0:
        return list(range(m))
    D = [_dense(p, k) for p, k in zip(sections, marks)]
    n = len(D[0])
    quads = [(k, k + 1, n + k + 1, n + k) for k in range(n - 1)]
    best = [(0, 0.0, [0])] + [None] * (m - 1)
    for j in range(1, m):
        for i in range(j - 1, -1, -1):
            if any(i < r < j for r in required):
                break
            err = 0.0
            if j > i + 1:
                if params.max_length > 0 and np.linalg.norm(D[j] - D[i], axis=1).max() > params.max_length:
                    break
                verts = np.vstack([D[i], D[j]])
                err = max(distance_to_faces(D[k], verts, quads).max() for k in range(i + 1, j))
                if err > params.merge_tolerance:
                    continue
            cand = (best[i][0] + 1, best[i][1] + err * err, best[i][2] + [j])
            if best[j] is None or cand[:2] < best[j][:2]:
                best[j] = cand
    return best[-1][2]


def _strip_normals(A, B):
    """Unit normals of the strips between two rows of fold points."""
    n = np.cross(B[1:] - A[:-1], B[:-1] - A[1:])
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-15)[:, None]


def _fold_table(G, fixed, params: PanelParams, flat_angle: float) -> np.ndarray:
    """(panels, lines): True where a panel folds along a line. Runs of flat strips become one face."""
    m, n = G.shape[:2]
    fold = np.ones((m - 1, n), dtype=bool)
    for p in range(m - 1):
        N = _strip_normals(G[p], G[p + 1])
        start = 0
        for k in range(1, n - 1):
            # compared with the first strip of the run, so many small bends cannot add up unseen
            angle = np.degrees(np.arccos(np.clip(N[start] @ N[k], -1.0, 1.0)))
            merged = np.vstack([G[p, start:k + 2], G[p + 1, start:k + 2][::-1]])
            if k not in fixed and angle < flat_angle and face_twist(merged) <= params.planar_limit:
                fold[p, k] = False
            else:
                start = k
    return fold


def _build(G, fixed, params: PanelParams, flat_angle: float):
    fold = _fold_table(G, fixed, params, flat_angle)
    m, n = G.shape[:2]
    index = np.full((m, n), -1, dtype=int)
    verts = []
    for s in range(m):
        used = np.zeros(n, dtype=bool)
        used[[0, n - 1]] = True
        for p in (s - 1, s):
            if 0 <= p < m - 1:
                used |= fold[p]
        for k in np.flatnonzero(used):
            index[s, k] = len(verts)
            verts.append(G[s, k])
    verts = np.array(verts)
    faces, panel, split = [], [], 0
    for p in range(m - 1):
        lines = np.flatnonzero(fold[p])
        for a, b in zip(lines, lines[1:]):
            lower = [i for i in index[p, a:b + 1] if i >= 0]
            upper = [i for i in index[p + 1, a:b + 1] if i >= 0]
            face = tuple(int(i) for i in lower + upper[::-1])
            if len(face) == 4 and face_twist(verts[list(face)]) > params.planar_limit:
                split += 1
                q = verts[list(face)]
                if np.linalg.norm(q[2] - q[0]) <= np.linalg.norm(q[3] - q[1]):
                    new = [(face[0], face[1], face[2]), (face[0], face[2], face[3])]
                else:
                    new = [(face[0], face[1], face[3]), (face[1], face[2], face[3])]
            else:
                new = [face]
            faces += new
            panel += [p] * len(new)
    rows = [[int(i) for i in index[s] if i >= 0] for s in range(m)]
    seams = [(a, b) for row in rows[1:-1] for a, b in zip(row, row[1:])]
    return verts, faces, np.array(panel, dtype=int), seams, rows, int(fold[:, 1:-1].sum()) + split, split


def _outward(verts, faces, panel) -> bool:
    """Whether the faces look away from the middle of their panel. The add-on prints the outside."""
    total = 0.0
    for p in np.unique(panel):
        own = [verts[list(f)] for f, q in zip(faces, panel) if q == p]
        middle = np.vstack(own).mean(axis=0)
        for P in own:
            Q = P - P.mean(axis=0)
            total += float(np.cross(Q, np.roll(Q, -1, axis=0)).sum(axis=0) @ (P.mean(axis=0) - middle))
    return total >= 0.0


def _outline_error(sections, verts, rows) -> float:
    """Largest distance of the sections from the mesh outline that stands for them."""
    return max(float(distance_to_faces(p, verts, [(a, b, b) for a, b in zip(row, row[1:])]).max())
               for p, row in zip(sections, rows))


def build_panels(sections, params: PanelParams, marks=None, keep=()) -> PanelResult:
    """Panels through `sections`, given in order along the body, each an open polyline.

    marks: per section, the indices of points that must be a fold on every section, such as a waterline; every
    section needs the same number of them. Bends sharper than knuckle_angle are added when all sections have
    equally many.
    keep: indices of sections that are never left out, such as one where the deck changes its slope.
    """
    if len(sections) < 2:
        raise LoftError("need at least two sections")
    if params.tolerance <= 0:
        raise LoftError("the tolerance must be above 0")
    raw = [np.asarray(s, dtype=float).reshape(-1, 3) for s in sections]
    clean = orient_sections(raw)
    inner = [set(range(1, len(c) - 1)) for c in clean]
    given = [set() if marks is None else inner[k] & {int(np.linalg.norm(c - r[i], axis=1).argmin()) for i in marks[k]}
             for k, (r, c) in enumerate(zip(raw, clean))]
    counts = [len(g) for g in given]
    if len(set(counts)) > 1:
        odd = next(k for k, c in enumerate(counts) if c != counts[0])
        raise LoftError(f"section {odd + 1} has {counts[odd]} marked points, section 1 has {counts[0]}; "
                        "mark the same lines on every section")
    warnings = []
    keep_points = [sorted(g | set(find_knuckles(c, params.knuckle_angle))) for g, c in zip(given, clean)]
    counts = [len(k) for k in keep_points]
    if len(set(counts)) > 1:
        warnings.append(f"sections have {min(counts)} to {max(counts)} corners, so corners are followed like curves; "
                        "mark a line Sharp to keep it as a fold")
        keep_points = [sorted(g) for g in given]

    required = sorted(keep)
    while True:
        kept = choose_sections(clean, keep_points, params, required)
        gaps = [_Gap(list(parts), params) for parts in
                zip(*[_split_at(clean[k], keep_points[k]) for k in kept])]
        rows, ok = zip(*[g.fewest() for g in gaps])
        blocks = [g.points(x) for g, x in zip(gaps, rows)]
        G = np.concatenate([blocks[0]] + [b[:, 1:] for b in blocks[1:]], axis=1)
        fixed = set(np.cumsum([b.shape[1] - 1 for b in blocks])[:-1].tolist())
        flat = params.flat_angle
        while True:
            verts, faces, panel, seams, section_verts, folds, split = _build(G, fixed, params, flat)
            max_error = _outline_error([clean[k] for k in kept], verts, section_verts)
            if max_error <= params.tolerance or flat < 0.01 or not all(ok):
                break
            flat /= 2.0         # a dropped fold moves the outline: drop fewer of them
        # the surface was chosen on even steps; check the left-out sections against the real panels
        worst, worst_k = 0.0, None
        for p, (a, b) in enumerate(zip(kept, kept[1:])):
            own = [f for f, q in zip(faces, panel) if q == p]
            for k in range(a + 1, b):
                d = float(distance_to_faces(_dense(clean[k], keep_points[k]), verts, own).max())
                if d > worst:
                    worst, worst_k = d, k
        if worst_k is None or worst <= params.merge_tolerance:
            break
        required.append(worst_k)
    if not _outward(verts, faces, panel):
        faces = [f[::-1] for f in faces]

    if not all(ok):
        warnings.append(f"{params.max_folds} folds are not enough for the tolerance")
    strips = int(np.bincount(panel).max())
    report = PanelReport(sections=len(sections), panels=len(kept) - 1, strips=strips, folds=folds, split_faces=split,
                         max_error=max_error, max_skipped_error=worst,
                         max_twist=max(face_twist(verts[list(f)]) for f in faces))
    return PanelResult(verts=verts, faces=faces, panel=panel, seam_edges=seams, kept=list(kept),
                       section_verts=section_verts, report=report, warnings=warnings)
