# SPDX-License-Identifier: GPL-3.0-or-later
"""Preview independent grounding for selected models and connected vegetation pieces."""

from array import array
from collections import Counter
from dataclasses import dataclass
from itertools import chain
import re

import bpy
from mathutils import Vector

from . import asset_placement as placement, game_assets as assets, ground_review, scatter_ground, smart_ground
from .localization import tr


SCATTER_REASONS = {
    'ambiguous_ground': 'Multiple possible ground surfaces',
    'overhang': 'Terrain blocks the vertical path',
    'excess_shift': 'Height change too large',
    'no_ground': 'No ground within sampling range',
    'steep': 'Steep terrain',
    'submerged': 'Under water',
    'unmatched_crown': 'Unmatched tree crown',
    'unrecognized_stem': 'Unrecognized tree stem',
    'no_footing': 'No reliable contact point',
    'ambiguous_ownership': 'Part ownership is uncertain',
    'uneven_ground': 'Ground varies across this part',
    'too_many_parts': 'Too many mesh parts for automatic placement',
    'unsupported_mesh': 'Mesh requires a manual review',
}

_PLACED_CONNECTION = re.compile(
    r'道路|村路|土路|路面|接路|山门路|河岸路|小径|通道|栈道|码头|河埠|渡棚|船|桥|楼梯|台阶|踏步|石阶|门阶|门槛|河岸|河床|'
    r'田畦|菜圃|\b(?:road|path|walkway|boardwalk|dock|pier|bridge|stair|stairs|staircase|riverbank|boat|raft)\b',
    re.IGNORECASE,
)
_ATTACHED_PART = re.compile(
    r'木篱|篱笆|横杆|栏杆|垂枝|树冠|枝冠|门廊|墙基|瓦垄|船帆|桅杆|'
    r'\b(?:fence|rail|canopy|branch|porch|sail|mast)\b',
    re.IGNORECASE,
)
_FIXED = 'Fixed scene feature needs a dedicated check.'
_ATTACHED = 'This may be an attached part. Organize the whole asset before grounding.'
_KEEP = {_FIXED, _ATTACHED}


@dataclass
class Batch:
    plans: tuple
    already: int
    skipped: tuple
    parts: tuple = ()
    forests: tuple = ()

    @property
    def to_apply(self):
        return len(self.plans) + sum(len(plan.items) for plan in (*self.parts, *self.forests))

    @property
    def vertical_moves(self):
        offsets = chain(
            (plan.movement.z for plan in self.plans if plan.pad is None),
            (item.delta_z for plan in self.parts for item in plan.items),
            (tree.target.z - tree.base.z for plan in self.forests for tree in plan.items),
        )
        raised = lowered = 0
        for offset in offsets:
            raised += offset > 0
            lowered += offset < 0
        return raised, lowered

    @property
    def protected(self):
        return sum(plan.willow for plan in self.forests)

    @property
    def kept(self):
        return self.protected + sum(reason in _KEEP for _, reason in self.skipped)

    @property
    def reasons(self):
        reasons = Counter(reason for _, reason in self.skipped)
        for item in (*self.parts, *self.forests):
            for reason, count in item.skip_reasons:
                reasons[reason] += count
        return reasons

    def signature(self, digits=5):
        def shape(pad):
            if pad is None:
                return ()
            points, faces = pad
            return (tuple(tuple(round(value, digits) for value in point) for point in points),
                    tuple(tuple(face) for face in faces))

        return (tuple((item.obj.session_uid, tuple(item.obj.matrix_world.translation),
                       round(item.movement.z, digits), shape(item.pad)) for item in self.plans),
                self.already, self.skipped,
                tuple(item.signature for item in self.parts), tuple(item.signature for item in self.forests))


def selected_targets(context, objects=None):
    if objects is None:
        objects = context.selected_objects
    targets = dict.fromkeys(
        obj if placement.stair(obj) else assets.asset_root(obj) or obj
        for obj in objects if obj and not assets.is_generated_helper(obj))
    independent = []
    for obj in targets:
        parent = obj.parent
        while parent is not None and parent not in targets:
            parent = parent.parent
        if parent is None:
            independent.append(obj)
    return tuple(sorted(independent, key=lambda obj: obj.name))


def scene_targets(context):
    from . import asset_scope
    scope = asset_scope.collect(context, 'VISIBLE')
    # Scatter crowns share the same tree stems. The trunk batch describes all
    # visible planting groups and keeps willow branches attached.
    forest_roots = (obj for obj in scope.scatter if scatter_ground._batch_index(obj) == 5)
    return selected_targets(context, [*(asset.root for asset in scope.assets), *forest_roots])


def _scatter_targets(context, targets):
    separate, families, skipped = [], {}, []
    for obj in targets:
        if not scatter_ground.is_scatter_batch(obj):
            separate.append(obj)
            continue
        try:
            trunk = scatter_ground._family(obj, context.view_layer)[5]
        except ValueError as error:
            skipped.append((obj.name, str(error)))
            continue
        families.setdefault(trunk, []).append(obj)
    for trunk, selected in families.items():
        if trunk in selected:
            separate.append(trunk)
        elif len(selected) == 1:
            separate.append(selected[0])
        else:
            skipped.append((trunk.name, 'Select the trunk batch to process multiple linked crown batches.'))
    return separate, skipped


def _scene_exclusion(obj):
    name = obj.name.replace('_', ' ')
    if placement.stair(obj) or _PLACED_CONNECTION.search(name):
        return _FIXED
    if assets.asset_root(obj) is None and (assets.part_name(name)[1] or _ATTACHED_PART.search(name)):
        return _ATTACHED
    return ''


def ground_surface_available(context, obj):
    return bool(obj.type == 'MESH' and obj.data.polygons and not assets.is_generated_helper(obj)
            and not scatter_ground.is_scatter_batch(obj) and not scatter_ground._WATER_NAME.search(obj.name)
            and not scatter_ground._WATER_DECORATION.search(obj.name)
            and (context is None or context.scene is None or context.scene.objects.get(obj.name) == obj))


def build_batch(context, targets, *, protect_connections=False, ground=None):
    plans, parts, forests = [], [], []
    already = 0
    context.view_layer.update()
    if ground is not None:
        viewport = assets.asset_viewport(context)
        if not (ground_surface_available(context, ground) and ground.visible_get(
                view_layer=context.view_layer, viewport=viewport.spaces.active if viewport else None)):
            raise ValueError('Choose a visible mesh surface as ground.')
        targets = tuple(obj for obj in targets if obj != ground)
        if any(ground in root.children_recursive for root in targets):
            raise ValueError('The chosen ground is part of a model being moved.')
        if not targets:
            raise ValueError('Select at least one model besides the ground.')
    targets, skipped = _scatter_targets(context, targets)
    movable = []
    for obj in targets:
        reason = _scene_exclusion(obj) if protect_connections else ''
        if reason:
            skipped.append((obj.name, reason))
        else:
            movable.append(obj)
    excluded = {obj for root in movable for obj in (root, *root.children_recursive)}
    terrain_surfaces = None
    for obj in movable:
        try:
            if scatter_ground.is_scatter_batch(obj):
                forest = scatter_ground.plan(context, obj, ground=ground)
                forests.append(forest)
                already += forest.already
                continue
            if smart_ground.is_candidate(obj):
                parts_plan = smart_ground.plan(context, obj, ground=ground, excluded=excluded, update=False)
                if parts_plan is not None:
                    parts.append(parts_plan)
                    already += parts_plan.already
                    continue
            if terrain_surfaces is None and ground is None and not placement.stair(obj):
                terrain_surfaces = placement.rigid_terrain_surfaces(context, excluded)
            plans.append(placement.ground_plan(context, obj, extra_excluded=excluded, update=False,
                                                dependable_ground_only=protect_connections, ground=ground,
                                                terrain_surfaces=terrain_surfaces))
        except ValueError as error:
            if str(error) == 'The selected asset is already supported.':
                already += 1
            else:
                reason = 'submerged' if str(error) == 'Under water' else str(error)
                skipped.append((obj.name, reason))
    return Batch(tuple(plans), already, tuple(skipped), tuple(parts), tuple(forests))


def _snapshot_meshes(batch):
    objects = {item.source for item in batch.parts if item.items}
    objects.update(move.source for forest in batch.forests
                   for tree in forest.items for move in tree.moves)
    originals = {}
    coordinates = {}
    for obj in objects:
        mesh = obj.data
        originals[obj] = mesh
        if mesh not in coordinates:
            values = array('f', [0]) * (len(mesh.vertices) * 3)
            mesh.vertices.foreach_get('co', values)
            coordinates[mesh] = values
    return originals, coordinates


def _restore_meshes(originals, coordinates):
    releasable = set()
    for obj, mesh in originals.items():
        if obj.data != mesh:
            releasable.add(obj.data)
            obj.data = mesh
    for mesh, values in coordinates.items():
        mesh.vertices.foreach_set('co', values)
        mesh.update()
    for mesh in releasable:
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)


def apply_batch(context, plans):
    batch = plans if isinstance(plans, Batch) else Batch(tuple(plans), 0, ())
    originals, added = [], []
    meshes, coordinates = _snapshot_meshes(batch)
    try:
        # Solve mesh plans before changing ordinary props that may have been
        # visible during sampling. Each solver revalidates its own source.
        for plan in batch.parts:
            if plan.items:
                smart_ground.apply(context, plan)
        for forest in batch.forests:
            if forest.items:
                scatter_ground.apply(context, forest)
        for plan in batch.plans:
            if plan.pad:
                added.append(placement.create_footing(context, plan.obj, plan.pad))
            else:
                originals.append((plan.obj, plan.obj.location.copy()))
                placement.apply_ground_movement(plan)
        context.view_layer.update()
    except (ReferenceError, RuntimeError, ValueError, TypeError):
        for obj, location in reversed(originals):
            obj.location = location
        for pad in reversed(added):
            mesh = pad.data
            bpy.data.objects.remove(pad, do_unlink=True)
            if mesh.users == 0:
                bpy.data.meshes.remove(mesh)
        _restore_meshes(meshes, coordinates)
        context.view_layer.update()
        raise
    if any(placement.stair(plan.obj) for plan in batch.plans):
        placement.asset_check.refresh_after_stair_fix(context)
    return batch.to_apply


def batch_segments(batch):
    for plan in batch.plans:
        if plan.pad:
            yield from placement.mesh_segments(*plan.pad)
        for corners in plan.bounds:
            for a, b in assets.OUTLINE_EDGES:
                yield corners[a] + plan.movement, corners[b] + plan.movement


def review_items(batch):
    for name, reason in batch.skipped:
        yield ground_review.Issue(name, SCATTER_REASONS.get(reason, reason), preserved=reason in _KEEP)
    for plans, title in ((batch.parts, '{name} · Part {number}'), (batch.forests, '{name} · Tree {number}')):
        for plan in plans:
            name = plan.source.name
            for number, issue in enumerate(plan.issues, 1):
                label = tr(title, name=name, number=number)
                yield ground_review.Issue(name, SCATTER_REASONS.get(issue.reason, issue.reason),
                                          tuple(issue.base) if issue.base is not None else None, label)


class BR_OT_GroundSelected(bpy.types.Operator):
    bl_idname = 'blendrelay.ground_selected'
    bl_label = 'Ground Each Selected Item'
    bl_description = 'Preview lifting buried models and lowering floating models to the ground'
    bl_options = {'UNDO'}

    target: bpy.props.StringProperty(options={'SKIP_SAVE', 'HIDDEN'})
    all_models: bpy.props.BoolProperty(options={'SKIP_SAVE', 'HIDDEN'})
    choose_scope: bpy.props.BoolProperty(options={'SKIP_SAVE', 'HIDDEN'})
    scope: bpy.props.EnumProperty(
        name='Scope',
        items=(('SELECTED', 'Selected Assets', 'Check the models currently selected'),
               ('VISIBLE', 'All Visible Assets', 'Check editable models visible in the 3D view')),
        default='SELECTED', options={'SKIP_SAVE'})
    ground_name: bpy.props.StringProperty(name='Optional Ground Surface', options={'SKIP_SAVE'})

    @classmethod
    def description(cls, _context, properties):
        if properties.choose_scope:
            return tr('Lift buried models or lower floating models, for the selection or all visible assets')
        if properties.all_models:
            return tr('Preview upward and downward grounding for visible asset groups and scatter batches')
        return tr(cls.bl_description)

    @classmethod
    def poll(cls, context):
        if context.mode != 'OBJECT' or context.scene is None:
            cls.poll_message_set(tr('Switch to Object Mode to use asset tools.'))
            return False
        return True

    def invoke(self, context, _event):
        area = assets.asset_viewport(context)
        if area is None:
            assets.tool_report(self, context, tr('A 3D viewport is required for the placement preview.'), 'WARNING')
            return {'CANCELLED'}
        if self.choose_scope:
            self.scope = 'SELECTED' if selected_targets(context) else 'VISIBLE'
        self._scene = context.scene
        self.refresh_preview(context)
        if self._error and not self.choose_scope:
            assets.tool_report(self, context, tr(self._error), 'WARNING')
            return {'CANCELLED'}
        batch = self._batch
        if not self.choose_scope and batch and not (batch.to_apply or batch.reasons or batch.protected):
            assets.tool_report(self, context, tr('The selected asset is already supported.'))
            return {'CANCELLED'}
        label = 'Smart Grounding' if self.choose_scope else (
            'Ground All Visible Assets' if self.all_models else
            'Ground Scattered Trees Individually' if batch and batch.forests and not (batch.parts or batch.plans)
            else 'Ground Each Selected Item')
        confirm = 'Confirm Grounding' if self.choose_scope else (
            'Apply Placement' if batch and batch.to_apply else 'Record Grounding Report')
        return context.window_manager.invoke_props_dialog(
            self, width=440, title=tr(label), confirm_text=tr(confirm), translate=False)

    def inputs(self, context):
        visible = self.scope == 'VISIBLE' if self.choose_scope else self.all_models
        if visible:
            targets = scene_targets(context)
        elif self.target:
            source = placement.placement_object(context, self.target)
            targets = (source,) if source else ()
        else:
            targets = selected_targets(context)
        ground = None
        if self.choose_scope and not visible and self.ground_name:
            ground = context.scene.objects.get(self.ground_name)
            if ground is None:
                raise ValueError('Choose a visible mesh surface as ground.')
        return targets, visible, ground

    def check(self, context):
        if self.choose_scope and self._preview_options != (self.scope, self.ground_name):
            self.refresh_preview(context)
            return True
        return False

    def refresh_preview(self, context):
        self._preview_options = (self.scope, self.ground_name)
        placement.remove_preview(getattr(self, '_handle', None))
        self._handle = None
        self._batch, self._error = None, ''
        area = assets.asset_viewport(context)
        if area is None:
            self._error = 'A 3D viewport is required for the placement preview.'
            return
        try:
            targets, visible, ground = self.inputs(context)
            if not targets:
                raise ValueError('No editable assets were found in this scope.' if visible else
                                 'Select at least one visible model to ground.')
            self._targets = targets
            self._batch = build_batch(context, targets, protect_connections=visible, ground=ground)
            self._matrices = tuple(obj.matrix_world.copy() for obj in targets)
            self._signature = self._batch.signature()
        except (ValueError, RuntimeError, ReferenceError) as error:
            self._error = str(error)
            area.tag_redraw()
            return
        batch = self._batch
        radius = .18 / placement.metres_per_unit(context.scene)
        axes = (Vector((radius, 0, 0)), Vector((0, radius, 0)))
        segments = list(batch_segments(batch))
        for group in (*batch.parts, *batch.forests):
            segments.extend(group.segments)
            segments.extend((item.target - axis, item.target + axis) for item in group.items for axis in axes)
        if segments:
            self._handle = bpy.types.SpaceView3D.draw_handler_add(
                placement.draw_preview, (area.as_pointer(), context.scene.as_pointer(), segments, (), ()),
                'WINDOW', 'POST_VIEW')
            placement._previews.add(self._handle)
        area.tag_redraw()

    def draw(self, context):
        if self.choose_scope:
            self.layout.row(align=True).prop(self, 'scope', expand=True)
            if self.scope == 'SELECTED':
                self.layout.prop_search(self, 'ground_name', context.scene, 'objects', text=tr('Optional Ground Surface'))
                if self.ground_name:
                    self.layout.label(text=tr('Use the chosen surface to check for lifting or lowering.'),
                                      icon='RESTRICT_SELECT_OFF')
            self.layout.separator()
        if self._error:
            self.layout.label(text=tr(self._error), icon='ERROR')
            return
        batch = self._batch
        reasons = batch.reasons
        skipped = sum(reasons.values())
        pending = skipped + batch.protected - batch.kept
        total = batch.to_apply + batch.already + skipped + batch.protected
        self.layout.label(text=tr('{total} checked · {moved} to move · {supported} already supported',
                                  total=total, moved=batch.to_apply, supported=batch.already), icon='INFO')
        raised, lowered = batch.vertical_moves
        if raised or lowered:
            self.layout.label(text=tr('Raise {raised} · Lower {lowered}', raised=raised, lowered=lowered))
        if any(plan.pad for plan in batch.plans):
            self.layout.label(text=tr('Add a footing pad and keep the stair at its current height.'))
        if batch.kept:
            self.layout.label(text=tr('{count} parts or features intentionally kept in place', count=batch.kept),
                              icon='LOCKED')
        if pending:
            self.layout.label(text=tr('{count} need ground or ownership review', count=pending), icon='ERROR')
            unresolved = [(reason, count) for reason, count in reasons.most_common() if reason not in _KEEP]
            for reason, count in unresolved[:4]:
                self.layout.label(text=tr('{count} · {reason}', count=count,
                                          reason=tr(SCATTER_REASONS.get(reason, reason))))
            if len(unresolved) > 4:
                self.layout.label(text=tr('And {count} more issues', count=len(unresolved) - 4))
        if batch.to_apply:
            self.layout.label(text=tr('The green outline shows the proposed placement.'))
        if pending:
            self.layout.label(text=tr('Confirm, then open the grounding result to locate unresolved parts.'), icon='INFO')

    def cancel(self, context):
        placement.remove_preview(getattr(self, '_handle', None))
        assets.redraw_review(None, context)

    def execute(self, context):
        self.cancel(context)
        if error := getattr(self, '_error', ''):
            assets.tool_report(self, context, tr(error), 'WARNING')
            return {'CANCELLED'}
        if getattr(self, '_batch', None) is None or context.scene != self._scene:
            assets.tool_report(self, context, tr('Open the grounding preview first.'), 'WARNING')
            return {'CANCELLED'}
        try:
            targets, visible, ground = self.inputs(context)
            result = build_batch(context, targets, protect_connections=visible, ground=ground)
            if (targets != self._targets or tuple(obj.matrix_world for obj in targets) != self._matrices
                    or result.signature() != self._signature):
                raise ValueError('The ground changed after preview. Run the tool again.')
            moved = apply_batch(context, result) if result.to_apply else 0
        except (ReferenceError, RuntimeError, ValueError, TypeError) as error:
            assets.tool_report(self, context, tr(str(error)), 'WARNING')
            return {'CANCELLED'}
        ground_review.publish(context, review_items(result), moved=moved, supported=result.already,
                              protected=result.kept)
        message = tr('Grounded {moved} · Already supported {supported} · Kept in place {protected}',
                     moved=moved, supported=result.already, protected=result.kept)
        raised, lowered = result.vertical_moves
        if raised or lowered:
            message += ' · ' + tr('Raised {raised} · Lowered {lowered}', raised=raised, lowered=lowered)
        assets.tool_report(self, context, message)
        return {'FINISHED'} if moved else {'CANCELLED'}


def register():
    bpy.utils.register_class(BR_OT_GroundSelected)


def unregister():
    bpy.utils.unregister_class(BR_OT_GroundSelected)
