# SPDX-License-Identifier: GPL-3.0-or-later
"""Native isolation and a reversible replacement for selected mesh props."""

import bpy
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from . import asset_selection, game_assets
from .localization import tr



_isolated_views = {}
_VIEW_VALUES = ('view_distance', 'view_perspective', 'view_camera_zoom')
_VIEW_VECTORS = ('view_location', 'view_rotation', 'view_camera_offset')


def _view_regions(space):
    return tuple(space.region_quadviews) or (space.region_3d,)


def _save_view(space):
    return [{**{name: getattr(view, name) for name in _VIEW_VALUES},
             **{name: tuple(getattr(view, name)) for name in _VIEW_VECTORS}}
            for view in _view_regions(space)]


def _restore_view(space, saved):
    for view, values in zip(_view_regions(space), saved):
        for name, value in values.items():
            setattr(view, name, value)


@bpy.app.handlers.persistent
def _clear_isolated_views(*_args):
    _isolated_views.clear()


class BR_OT_IsolateGameAsset(bpy.types.Operator):
    bl_idname = 'blendrelay.isolate_game_asset'
    bl_label = 'Isolate Selection'
    bl_description = 'Show the selected asset by itself, or restore the previous viewport'

    @classmethod
    def poll(cls, context):
        if context.mode != 'OBJECT':
            cls.poll_message_set(tr('Switch to Object Mode to use asset tools.'))
            return False
        if game_assets.asset_viewport(context) is None:
            cls.poll_message_set(tr('Open a 3D viewport to isolate a model.'))
            return False
        return True

    def execute(self, context):
        area = game_assets.asset_viewport(context)
        region = next((r for r in area.regions if r.type == 'WINDOW'), None)
        if region is None:
            game_assets.tool_report(self, context, tr('Open a 3D viewport to isolate a model.'), 'WARNING')
            return {'CANCELLED'}
        with context.temp_override(area=area, region=region):
            view = context.view_layer
            space = context.space_data
            key = (context.screen.as_pointer(), space.as_pointer())
            if space.local_view:
                result = bpy.ops.view3d.localview(frame_selected=False)
                if 'FINISHED' in result:
                    if saved := _isolated_views.pop(key, None):
                        _restore_view(space, saved)
                        area.tag_redraw()
                    game_assets.tool_report(self, context, tr('Restored the full viewport.'))
                else:
                    game_assets.tool_report(self, context, tr('The viewport could not change isolation.'), 'WARNING')
                return result
            initial = set(context.selected_objects)
            if not initial:
                game_assets.tool_report(self, context, tr('Select an object or asset to isolate.'))
                return {'CANCELLED'}
            selectable = set(context.selectable_objects)
            targets = set(initial)
            for selected in initial:
                root = game_assets.asset_root(selected)
                if root:
                    targets.update(obj for obj in (root, *root.children_recursive) if obj in selectable)
                elif len(initial) == 1:
                    _, members = asset_selection.whole_asset(context, selected, selectable)
                    targets.update(members)

            added = targets - initial
            saved = _save_view(space)
            try:
                for obj in added:
                    obj.select_set(True, view_layer=view)
                result = bpy.ops.view3d.localview(frame_selected=True)
                if 'FINISHED' in result:
                    _isolated_views[key] = saved
                    game_assets.tool_report(self, context, tr('Showing {count} selected asset objects', count=len(targets)))
                else:
                    game_assets.tool_report(self, context, tr('The viewport could not change isolation.'), 'WARNING')
                return result
            finally:
                for obj in added:
                    obj.select_set(False, view_layer=view)


_SOURCE_MODIFIERS = frozenset({
    'BEVEL', 'SOLIDIFY', 'WEIGHTED_NORMAL', 'TRIANGULATE', 'EDGE_SPLIT', 'DECIMATE', 'SUBSURF', 'MIRROR', 'ARRAY',
})
_replacement_preview = None


def _static_source(obj):
    return (obj is not None and obj.type == 'MESH' and bool(obj.data and obj.data.vertices)
            and not obj.data.shape_keys and not obj.animation_data
            and all(mod.type in _SOURCE_MODIFIERS for mod in obj.modifiers))


def _replaceable(obj):
    return (obj.type == 'MESH' and obj.is_editable and obj.mode == 'OBJECT'
            and obj.data is not None and not obj.data.shape_keys and not obj.modifiers
            and not obj.vertex_groups and not obj.animation_data)


@bpy.app.handlers.persistent
def _stop_replacement_preview(*_args):
    global _replacement_preview
    if _replacement_preview is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_replacement_preview, 'WINDOW')
        _replacement_preview = None


def _slot_settings(obj):
    return tuple((slot.link, slot.material) for slot in obj.material_slots)


def replace_meshes(context, source, targets):
    """Give the targets a shared copy of the source appearance in their local spaces."""
    depsgraph = context.evaluated_depsgraph_get()
    evaluated = source.evaluated_get(depsgraph)
    original = [(obj, obj.data, _slot_settings(obj)) for obj in targets]
    mesh = bpy.data.meshes.new_from_object(evaluated, preserve_all_data_layers=True, depsgraph=depsgraph)
    try:
        mesh.name = source.data.name + ' · BlendRelay'
        for index, slot in enumerate(evaluated.material_slots):
            if index < len(mesh.materials):
                material = slot.material
                mesh.materials[index] = material.original if material else None
        for obj in targets:
            obj.data = mesh
            for slot in obj.material_slots:
                slot.link = 'DATA'
    except (RuntimeError, ValueError, TypeError):
        for obj, previous, slots in original:
            if obj.data == mesh:
                obj.data = previous
                for slot, (link, material) in zip(obj.material_slots, slots):
                    slot.link = link
                    if link == 'OBJECT':
                        slot.material = material
        bpy.data.meshes.remove(mesh)
        raise


def _draw_replacement(operator, area_id, scene):
    context = bpy.context
    if not context.area or context.area.as_pointer() != area_id or context.scene != scene:
        return
    source = context.scene.objects.get(operator.source_name)
    if not _static_source(source):
        return
    targets, _ = operator.targets(context)
    if not targets:
        return
    source = source.evaluated_get(context.evaluated_depsgraph_get())
    low = tuple(min(corner[axis] for corner in source.bound_box) for axis in range(3))
    high = tuple(max(corner[axis] for corner in source.bound_box) for axis in range(3))
    corners = [Vector(tuple(high[axis] if bit & (1 << axis) else low[axis] for axis in range(3)))
               for bit in range(8)]
    vertices = [obj.matrix_world @ corner for obj in targets for corner in corners]
    edges = [(start + a, start + b) for start in range(0, len(vertices), 8)
             for a, b in game_assets.OUTLINE_EDGES]
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    previous_depth = gpu.state.depth_test_get()
    gpu.state.depth_test_set('NONE')
    try:
        shader.bind()
        shader.uniform_float('color', (.41, .86, 1, 1))
        batch_for_shader(shader, 'LINES', {'pos': vertices}, indices=edges).draw(shader)
    finally:
        gpu.state.depth_test_set(previous_depth)


class BR_OT_ReplaceGameProps(bpy.types.Operator):
    bl_idname = 'blendrelay.replace_game_props'
    bl_label = 'Replace Selected Props'
    bl_description = 'Replace the shape and materials of selected mesh props while keeping their transforms'
    bl_options = {'UNDO'}

    source_name: bpy.props.StringProperty(name='Replacement model', update=game_assets.redraw_review,
                                          options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        if context.mode != 'OBJECT':
            cls.poll_message_set(tr('Switch to Object Mode to use asset tools.'))
            return False
        if not any(_replaceable(obj) for obj in getattr(context, 'selected_objects', ())):
            cls.poll_message_set(tr('Select an editable mesh prop to replace.'))
            return False
        return True

    def targets(self, context):
        selected = self._selection if hasattr(self, '_selection') else tuple(context.selected_objects)
        source = context.scene.objects.get(self.source_name)
        targets = []
        skipped = 0
        for obj in selected:
            if obj == source:
                continue
            if context.view_layer.objects.get(obj.name) == obj and _replaceable(obj):
                targets.append(obj)
            else:
                skipped += 1
        return targets, skipped

    def invoke(self, context, _event):
        global _replacement_preview
        self._selection = tuple(context.selected_objects)
        active = context.view_layer.objects.active
        if active in self._selection and len(self._selection) > 1 and _static_source(active):
            self.source_name = active.name
        _stop_replacement_preview()
        if area := game_assets.asset_viewport(context):
            _replacement_preview = bpy.types.SpaceView3D.draw_handler_add(
                _draw_replacement, (self, area.as_pointer(), context.scene), 'WINDOW', 'POST_VIEW')
            area.tag_redraw()
        return context.window_manager.invoke_props_dialog(
            self, width=420, title=tr('Replace Selected Props'), confirm_text=tr('Apply Replacement'), translate=False)

    def draw(self, context):
        layout = self.layout
        layout.prop_search(self, 'source_name', context.scene, 'objects', text=tr('Replacement model'))
        targets, skipped = self.targets(context)
        if not _static_source(context.scene.objects.get(self.source_name)):
            layout.label(text=tr('Choose a static mesh as the replacement.'), icon='INFO')
        if targets:
            layout.label(text=tr('{count} selected props will keep their transforms', count=len(targets)))
            for obj in targets[:3]:
                layout.label(text=obj.name, icon='OBJECT_DATA')
            if len(targets) > 3:
                layout.label(text=tr('And {count} more', count=len(targets) - 3))
        if skipped:
            layout.label(text=tr('{count} objects will be skipped', count=skipped), icon='INFO')
        layout.label(text=tr('Blue outlines show the replacement bounds.'), icon='INFO')

    def cancel(self, context):
        _stop_replacement_preview()
        game_assets.redraw_review(self, context)

    def execute(self, context):
        self.cancel(context)
        source = context.scene.objects.get(self.source_name)
        targets, skipped = self.targets(context)
        if not _static_source(source) or not targets:
            game_assets.tool_report(self, context, tr('Choose a replacement and at least one editable mesh prop.'), 'WARNING')
            return {'CANCELLED'}
        try:
            replace_meshes(context, source, targets)
        except (RuntimeError, ValueError, TypeError) as error:
            game_assets.tool_report(self, context, tr('Could not replace the selected props.') + ' ' + str(error), 'WARNING')
            return {'CANCELLED'}
        message = tr('Replaced {count} props', count=len(targets))
        if skipped:
            message += ' · ' + tr('{count} objects skipped', count=skipped)
        game_assets.tool_report(self, context, message)
        return {'FINISHED'}


CLASSES = (BR_OT_IsolateGameAsset, BR_OT_ReplaceGameProps)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.app.handlers.load_pre.append(_stop_replacement_preview)
    bpy.app.handlers.load_pre.append(_clear_isolated_views)


def unregister():
    bpy.app.handlers.load_pre.remove(_clear_isolated_views)
    bpy.app.handlers.load_pre.remove(_stop_replacement_preview)
    _clear_isolated_views()
    _stop_replacement_preview()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
