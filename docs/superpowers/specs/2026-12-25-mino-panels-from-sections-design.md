# Mino: panels from sections. Design

Date: 2026-12-25
Status: implemented; written with the code.
Builds on: the PoC spec (`2026-09-03-devloft-poc-design.md`). The two-rail loft is unchanged.

## 1. Goal

Turn the cross-sections of a hull or fuselage into panels that can be cut,
folded and glued. The user models such a body as ribs with many points,
bridges them, and unfolds the mesh with Blender's Export Paper Model.

Goals: follow every section within a tolerance in paper millimetres, with few
folds, few tabs, smooth-looking fold lines, and faces that the add-on accepts.
Non-goals: compound curvature (paper cannot do it), tabs, page layout, and
bodies with closed sections (cut them open at the keel first).

## 2. Why not loft pair by pair

The two-rail loft makes one strip per pair of sections. On a hull:

- Neighbouring strips do not share points on their common section, so the
  add-on cannot join them and tabs do not match. Each strip is its own object.
- The rulings follow each pair of rails, not the body: every section carries
  as many points as Samples, and the add-on makes one tab per edge.
- The add-on ignores Mirror modifiers, so half a hull is unfolded as two
  halves.

## 3. Approaches

1. **Join the strips of the existing loft afterwards.** Small change, but
   the points on a shared section differ on both sides and must be merged,
   which breaks the flatness that the loft worked for.
2. **Fold lines through all sections, solved together (chosen).** Every fold
   line crosses every section once. Points are shared by construction, and
   outline, flatness and smoothness are traded in one place.
3. **Fit developable patches to a mesh.** General, but the user would lose
   control over where the joints and frames are.

## 4. The solver (`mino/core/panels.py`)

- A fold point is a position (share of length) on a section. Unknowns: all
  inner fold points. The strip count grows until both limits are met.
- Terms, minimised by Levenberg-Marquardt:
  - outline: largest distance of a section from its chord, per strip;
  - flatness: corner offset over face radius, per quad. This is the measure
    of the add-on, which refuses 0.01; the limit here is 0.008;
  - narrow strips, as a soft wish;
  - fairness: how far a line turns along the section it crosses. Without it
    nothing stops lines from wandering where the outline does not care, and
    the body looks dented although every section is met.
- Outline and flatness count squared, so the worst strip dominates. The best
  state inside both limits is kept, so fairness never costs tolerance.
- Knuckles and marked lines split the sections into independent gaps.
- Sections to leave out are chosen by dynamic programming (fewest panels,
  then smallest error) and checked again against the finished panels.
- Folds flatter than 0.5 degrees are dropped while the outline allows it.

## 5. Blender layer (`mino/blender/panels.py`)

- Input: edge chains in Edit Mode, or curves. Order comes from the main axis
  of the section centres, not from the selection.
- Edge data the user already knows: Sharp = keep as a fold, Seam on a whole
  section = never leave it out.
- Paper millimetres everywhere; the scale is read from
  `scene.paper_model.scale` and the unit scale of the scene.
- Half sections are mirrored before solving, so the keel is a fold or a flat
  strip instead of a joint.
- Faces point outward, because the add-on prints the outside.

## 6. Results

Fairness on a hollow bow (six sections, tolerance 0.004 of about 2):

| fairness | strips | largest turn | median turn |
|---|---|---|---|
| 0 | 16 | 34.0 degrees | 2.1 degrees |
| 1 | 13 | 2.7 degrees | 0.8 degrees |

A hand-made half hull of a ship at 1:200, eleven ribs selected in Edit Mode, default settings:
9 full-width panels, sections within 0.29 mm on paper, 16 of
the strips split in two, 11 s.

## 7. Limits

- Corners that only some sections have are followed like curves, with a
  warning, unless the user marks a line.
- All sections share the same fold lines, so the busiest section sets the
  count; lines fade out where they are flat.
- Nobody has built a paper model from these panels yet.
