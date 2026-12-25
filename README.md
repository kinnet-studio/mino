# Mino

A developable loft (in the spirit of Rhino's DevLoft) for Blender, by Kinnet Studio.

Developable loft between two rail curves, for papercraft. Select two curves
(or two edge chains in Edit Mode), run **Developable Loft (two rails)**, and
get a strip mesh whose faces are planar where the rails allow it. Each face
carries a `twist` attribute and a `twist_color` (green = developable, red =
not) so you can see where a panel must be split.

## Install

    uv run python make_zip.py

Then in Blender 4.2+: Preferences > Get Extensions > drop-down > Install from
Disk, choose `dist/mino-0.1.0.zip`. The operator appears in the 3D
Viewport sidebar under the **Mino** tab and in the Add menu.
After an Edit Mode run, press Tab to return to Object Mode and select the
new Mino object.

To see the twist colors: Solid shading > Color > Attribute.

## Parameters

- Samples: points per rail after resampling.
- Adaptive: share of samples placed where the rails bend (0 = even spacing). 0.5–0.6 smooths curved outlines several times over for the same Samples; higher values thin samples on straight and gently curving parts. Window still counts samples, so it covers less distance where samples are dense. NURBS rails are read at the curve's own Resolution U, which bounds the detail.
- Window: how far a ruling may lean, in samples.
- Twist Tolerance: degrees; rulings above it are flagged and colored.
- Tie Breaker: none, shortest ruling, or plane direction, with a weight.
- Plane Normal: the reference plane's normal, used when Tie Breaker is set to plane direction.
- Quads: give every ruling its own rail points so every face is a quad between two rulings; quads that cannot be made flat are still split into two triangles.
- Planarize: nudge vertices (at most Max Nudge × mean ruling length) so near-planar quads become planar where the rails allow it. Nudges keep each rail smooth (at most about 6° of added bend at any vertex), so no vertex spikes out of the surface.
- Planar Tolerance: quads still above it are split into two triangles.
- Max Nudge: cap on vertex movement during planarize, as a fraction of the mean ruling length.
- Consistent Creases: use one crease direction per run of split quads.
- Diagnose: store ranked suggestions for non-developable regions on the result.
- Export JSON: optional path; open `tools/viewer/index.html` and load the file with the Choose File button.

## When a loft is not developable

Select the Mino result. The sidebar shows a Diagnosis with ranked
suggestions and a button for each:

- Re-loft with a larger Window when leaning rulings alone fix it.
- Subdivide into N strakes: mid-rails on the chosen rulings, one object
  per strip, each developable within tolerance.
- Cut a gusset (or dart): a refined mesh with a seam along the worst
  ruling and the wedge angle you should expect in the flat pattern. A
  ruled surface has non-positive curvature, so this is normally a gusset.
- Relax rail B: move rail B by at most Max Move (a fraction of the mean
  ruling length) along the strip normal so the loft becomes developable.
  The moved rail stays smooth: like planarize, it adds at most about 6° of
  bend at any point. You get the moved rail as a new curve `<name>.railB.relaxed` (a resampled
  polyline of Samples points, not the original control points) to accept
  or reject, plus the re-lofted strip `<name>.relaxed`. Planarize may still
  nudge mesh vertices by up to Max Nudge, so the Max Move bound applies to
  the rail, not the final mesh. If the twist is still over tolerance, raise
  Max Move or subdivide instead.
  Max Seconds (default 10, 0 for no limit) caps the solve; the report says
  when the budget stopped it early.
- Creases: with Consistent Creases on, split diagonals run in one
  direction per run.

Every remedy creates new objects next to the original. Selecting more than
two curves lofts them in order as a chain of strips, leaving all of them
selected with the first strip active.

## Panels from sections (hulls, fuselages)

**Panels from Sections** covers a whole body with foldable panels that follow
its cross-sections, instead of one strip between two rails. The result is one
mesh with seams between the panels, ready for Blender's Export Paper Model.

1. In Edit Mode, select the edges of the sections (ribs, frames): two or more
   open edge chains, in any order. In Object Mode, select section curves.
2. Run **Panels from Sections** (Mino tab, or the right-click menu).
3. Set the tolerance in the Adjust Last Operation panel, then unfold the new
   object with Export Paper Model.

All sizes are millimetres on the paper. The scale comes from the Paper Model
add-on when it is on.

- Tolerance: largest distance between a section and the folded panel. Smaller
  gives more folds.
- Skip Sections Within: leave out sections that their neighbours already
  describe this closely, for fewer and longer panels. 0 keeps every section;
  to have an effect it must be larger than Tolerance. Sections whose edges are
  all marked Seam are never left out.
- Longest Panel: do not skip a section when the panel would get longer than
  this, so that it still fits the page.
- Narrowest Strip: avoid narrower strips between folds where possible.
- Fair Folds: keep fold lines from wandering between sections, so the body
  looks smooth. 0 turns it off.
- Knuckle Angle: corners sharper than this become folds that run the whole
  length, when every section has equally many. Mark an edge line that crosses
  the sections **Sharp** to make any line, such as a waterline, a fold.
- Mirror: the sections are halves; build whole panels across the mirror
  plane. This is on by itself when the object has a Mirror modifier, which
  Export Paper Model ignores.

Every face stays below the flatness limit of Export Paper Model. A strip that
cannot is split into two triangles and reported.

## Develop

    uv sync
    uv run pytest -q
    uv run python tools/viewer/export_cases.py
    open tools/viewer/index.html

Design: `docs/superpowers/specs/2026-09-03-devloft-poc-design.md`; panels:
`docs/superpowers/specs/2026-12-25-mino-panels-from-sections-design.md`.
