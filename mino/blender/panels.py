"""Panels between the cross-sections of a body, ready for Blender's Paper Model add-on."""
from __future__ import annotations

import bpy
from bpy.props import BoolProperty, FloatProperty, IntProperty

from ..core import LoftError
from ..core.panels import PanelParams, build_panels, mirror_sections
from . import inputs
from .output import create_panels_object


def paper_scale(scene) -> float:
    """The scale set in the Paper Model add-on (1:N), or 1 without it."""
    return float(getattr(getattr(scene, "paper_model", None), "scale", 1.0))


class MINO_OT_panels(bpy.types.Operator):
    """Cover a body with foldable panels that follow its cross-sections"""
    bl_idname = "mino.panels"
    bl_label = "Panels from Sections"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        if context.mode not in {"OBJECT", "EDIT_MESH"}:
            cls.poll_message_set("Run in Edit Mode with the edges of the sections selected, "
                                 "or in Object Mode with section curves selected")
            return False
        return True

    scale: FloatProperty(name="Scale 1:", default=1.0, min=0.001, soft_min=1.0, options={"SKIP_SAVE"},
                         description="Scale of the paper model; taken from the Paper Model add-on when it is on")
    tolerance: FloatProperty(name="Tolerance (mm)", default=0.3, min=0.001, max=100.0,
                             description="Largest distance on the paper model between a section and the folded panel")
    merge_tolerance: FloatProperty(name="Skip Sections Within (mm)", default=0.0, min=0.0, max=100.0,
                                   description="Leave out sections that are this close to the panel between their "
                                               "neighbours, for fewer and longer panels; 0 keeps every section. "
                                               "Must be larger than Tolerance to have an effect")
    max_length: FloatProperty(name="Longest Panel (mm)", default=0.0, min=0.0,
                              description="Do not skip a section when the panel would get longer than this; "
                                          "0 = no limit")
    min_width: FloatProperty(name="Narrowest Strip (mm)", default=2.0, min=0.0, max=100.0,
                             description="Avoid narrower strips between folds where the tolerance allows it")
    knuckle_angle: FloatProperty(name="Knuckle Angle", default=30.0, min=1.0, max=180.0, subtype="NONE",
                                 description="Corners of a section sharper than this (degrees) always become folds. "
                                             "Mark an edge line Sharp to keep a softer one")
    fairness: FloatProperty(name="Fair Folds", default=1.0, min=0.0, max=10.0,
                            description="Keep fold lines from wandering between sections, so the body looks "
                                        "smooth; 0 = off")
    max_folds: IntProperty(name="Max Folds", default=40, min=1, max=200,
                           description="Most strips between two knuckles")
    mirror: BoolProperty(name="Mirror", default=False, options={"SKIP_SAVE"},
                         description="The sections are halves: build whole panels across the mirror plane. "
                                     "On by itself when the object has a Mirror modifier, "
                                     "which the Paper Model add-on ignores")

    def execute(self, context):
        obj = context.active_object
        if not self.properties.is_property_set("scale"):
            self.scale = paper_scale(context.scene)
        editing = context.mode == "EDIT_MESH" and obj is not None
        if editing and not self.properties.is_property_set("mirror"):
            self.mirror = inputs.mirror_plane(obj)[2]
        mm = 0.001 * self.scale / context.scene.unit_settings.scale_length      # one paper mm in scene units
        params = PanelParams(
            tolerance=self.tolerance * mm, merge_tolerance=self.merge_tolerance * mm,
            max_length=self.max_length * mm, min_width=self.min_width * mm,
            knuckle_angle=self.knuckle_angle, max_folds=self.max_folds,
            fairness=self.fairness,
        )
        try:
            sections, marks, keep = inputs.get_body_sections(context)
            if self.mirror and obj is not None:
                point, normal, _ = inputs.mirror_plane(obj)
                sections, marks = mirror_sections(sections, marks, point, normal)
            result = build_panels(sections, params, marks, [k for k, on in enumerate(keep) if on])
        except LoftError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        create_panels_object(context, result, "Mino Panels")
        r = result.report
        text = f"Mino: {r.panels} panels, {r.folds} folds, sections within {r.max_error / mm:.2f} mm on paper"
        if len(result.kept) < r.sections:
            text += f", {r.sections - len(result.kept)} skipped within {r.max_skipped_error / mm:.2f} mm"
        self.report({"INFO"}, text)
        if r.split_faces:
            self.report({"WARNING"}, f"{r.split_faces} strips are too twisted to stay flat and were split in two")
        for warning in result.warnings:
            self.report({"WARNING"}, warning)
        return {"FINISHED"}

    def draw(self, context):
        col = self.layout.column()
        for name in ("scale", "tolerance", "merge_tolerance", "max_length", "min_width", "fairness",
                     "knuckle_angle", "max_folds", "mirror"):
            col.prop(self, name)
