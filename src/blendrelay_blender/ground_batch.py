# SPDX-License-Identifier: GPL-3.0-or-later
"""Preview independent grounding for selected models and connected vegetation pieces."""

from dataclasses import dataclass

import bpy
from mathutils import Vector

from . import asset_placement as placement, game_assets as assets, scatter_ground
from .localization import tr


SCATTER_REASONS = {
    'ambiguous_ground': 'Multiple possible ground surfaces',
    'excess_shift': 'Height change too large',
    'no_ground': 'No ground within sampling range',
    'steep': 'Steep terrain',
    'submerged': 'Under water',
    'unmatched_crown': 'Unmatched tree crown',
    'unrecognized_stem': 'Unrecognized tree stem',
}


@dataclass
class Batch:
    plans: tuple
    already: int
    skipped: tuple

    def signature(self, digits=5):
        def shape(pad):
            if pad is None:
                return ()
            points, faces = pad
            return (tuple(tuple(round(value, digits) for value in point) for point in points),
                    tuple(tuple(face) for face in faces))

        return (tuple((item.obj.session_uid, tuple(item.obj.matrix_world.translation),
                       round(item.movement.z, digits), shape(item.pad)) for item in self.plans),
                self.already, self.skipped)


def selected_targets(context):
    targets = dict.fromkeys(
        obj if placement.stair(obj) else assets.asset_root(obj) or obj
        for obj in context.selected_objects if not assets.is_generated_helper(obj))
    independent = []
    for obj in targets:
        parent = obj.parent
        while parent is not None and parent not in targets:
            parent = parent.parent
        if parent is None:
            independent.append(obj)
    return tuple(sorted(independent, key=lambda obj: obj.name))


def build_batch(context, targets):
    excluded = {obj for root in targets for obj in (root, *root.children_recursive)}
    plans, skipped = [], []
    already = 0
    context.view_layer.update()
    for obj in targets:
        if scatter_ground.is_scatter_batch(obj):
            skipped.append((obj.name, 'Select the scatter batch to ground its trees individually.'))
            continue
        try:
            plans.append(placement.ground_plan(context, obj, extra_excluded=excluded, update=False))
        except ValueError as error:
            if str(error) == 'The selected asset is already supported.':
                already += 1
            else:
                skipped.append((obj.name, str(error)))
    return Batch(tuple(plans), already, tuple(skipped))


def apply_batch(context, plans):
    originals, added = [], []
    try:
        for plan in plans:
            if plan.pad:
                added.append(placement.create_footing(context, plan.obj, plan.pad))
            else:
                originals.append((plan.obj, plan.obj.location.copy()))
                placement.apply_ground_movement(plan)
        context.view_layer.update()
    except (ReferenceError, RuntimeError, ValueError):
        for obj, location in reversed(originals):
            obj.location = location
        for pad in reversed(added):
            mesh = pad.data
            bpy.data.objects.remove(pad, do_unlink=True)
            if mesh.users == 0:
                bpy.data.meshes.remove(mesh)
        context.view_layer.update()
        raise
    if any(placement.stair(plan.obj) for plan in plans):
        placement.asset_check.refresh_after_stair_fix(context)
    return len(plans)


def batch_segments(batch):
    for plan in batch.plans:
        if plan.pad:
            yield from placement.mesh_segments(*plan.pad)
        for corners in plan.bounds:
            for a, b in assets.OUTLINE_EDGES:
                yield corners[a] + plan.movement, corners[b] + plan.movement


class BR_OT_GroundSelected(bpy.types.Operator):
    bl_idname = 'blendrelay.ground_selected'
    bl_label = 'Ground Each Selected Item'
    bl_description = 'Preview a separate ground height for each selected model or tree'
    bl_options = {'UNDO'}

    target: bpy.props.StringProperty(options={'SKIP_SAVE', 'HIDDEN'})

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and context.scene is not None

    def invoke(self, context, _event):
        area = assets.asset_viewport(context)
        if area is None:
            self.report({'WARNING'}, tr('A 3D viewport is required for the placement preview.'))
            return {'CANCELLED'}
        self._scene = context.scene
        self._scatter_plan = None
        try:
            active = placement.placement_object(context, self.target)
            if scatter_ground.is_scatter_batch(active):
                result = scatter_ground.plan(context, active)
                self._scatter_plan = result
                count = len(result.items)
                already, skipped = result.already, result.skipped
                self._total = result.total
                radius = .18 / placement.metres_per_unit(context.scene)
                axes = (Vector((radius, 0, 0)), Vector((0, radius, 0)))
                segments = result.segments + tuple(
                    (item.target - axis, item.target + axis) for item in result.items for axis in axes)
                self._issues = ()
                label = tr('Ground Scattered Trees Individually')
            else:
                self._targets = selected_targets(context)
                self._matrices = tuple(obj.matrix_world.copy() for obj in self._targets)
                result = build_batch(context, self._targets)
                count = len(result.plans)
                already, skipped = result.already, len(result.skipped)
                self._total = len(self._targets)
                segments = tuple(batch_segments(result))
                self._signature = result.signature()
                self._issues = result.skipped
                label = tr(self.bl_label)
        except (ValueError, RuntimeError, ReferenceError) as error:
            self.report({'WARNING'}, tr(str(error)))
            return {'CANCELLED'}
        self._counts = count, already, skipped
        if not count and not skipped:
            self.report({'INFO'}, tr('The selected asset is already supported.') if already
                        else tr('Select at least one visible model to ground.'))
            return {'CANCELLED'}
        if segments:
            self._handle = bpy.types.SpaceView3D.draw_handler_add(
                placement.draw_preview, (area.as_pointer(), context.scene.as_pointer(), segments, (), ()),
                'WINDOW', 'POST_VIEW')
            placement._previews.add(self._handle)
            area.tag_redraw()
        return context.window_manager.invoke_props_dialog(
            self, width=420, title=label, confirm_text=tr('Apply Placement' if count else 'Close Review'),
            translate=False)

    def draw(self, _context):
        moved, supported, skipped = self._counts
        self.layout.label(text=tr('{total} checked · {moved} to move · {supported} already supported',
                                  total=self._total, moved=moved, supported=supported), icon='INFO')
        if skipped:
            self.layout.label(text=tr('{count} skipped where ground or ownership was uncertain', count=skipped),
                              icon='ERROR')
        if self._scatter_plan is not None:
            if self._scatter_plan.willow:
                self.layout.label(text=tr('{count} elevated willow branches kept in place',
                                          count=self._scatter_plan.willow))
            for reason, count in sorted(self._scatter_plan.skip_reasons, key=lambda item: -item[1]):
                self.layout.label(text=tr('{count} · {reason}', count=count, reason=tr(SCATTER_REASONS[reason])))
            self.layout.label(text=tr('Each matched tree and its canopy move together.'))
        elif self._issues:
            for name, reason in self._issues[:3]:
                self.layout.label(text=name, icon='OBJECT_DATA')
                self.layout.label(text=tr(reason))
            if len(self._issues) > 3:
                self.layout.label(text=tr('And {count} more objects', count=len(self._issues) - 3))
        if moved:
            self.layout.label(text=tr('The green outline shows the proposed placement.'))

    def cancel(self, context):
        placement.remove_preview(getattr(self, '_handle', None))
        assets.redraw_review(None, context)

    def execute(self, context):
        self.cancel(context)
        if not hasattr(self, '_counts') or context.scene != self._scene or not self._counts[0]:
            return {'CANCELLED'}
        try:
            if self._scatter_plan is not None:
                moved = scatter_ground.apply(context, self._scatter_plan)
            else:
                result = build_batch(context, self._targets)
                if (tuple(obj.matrix_world for obj in self._targets) != self._matrices
                        or result.signature() != self._signature):
                    raise ValueError('The ground changed after preview. Run the tool again.')
                moved = apply_batch(context, result.plans)
        except (ReferenceError, RuntimeError, ValueError) as error:
            self.report({'WARNING'}, tr(str(error)))
            return {'CANCELLED'}
        self.report({'INFO'}, tr('Grounded {count} independently', count=moved))
        return {'FINISHED'}


def register():
    bpy.utils.register_class(BR_OT_GroundSelected)


def unregister():
    bpy.utils.unregister_class(BR_OT_GroundSelected)
