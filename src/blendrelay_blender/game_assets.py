# SPDX-License-Identifier: GPL-3.0-or-later
"""Find loose building parts, review doubtful matches, and package them as an asset."""

from dataclasses import dataclass
import json
import re

import bpy
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector

from .localization import tr

ROOT_KEY = 'blendrelay_game_asset'
MEMBERS_KEY = 'blendrelay_game_asset_members'
GENERATED_MESH_KIND = 'blendrelay_generated_mesh_kind'
# These modifiers operate on local geometry and commute with a translation of that geometry.
RECENTER_MODIFIERS = frozenset({'BEVEL', 'SOLIDIFY'})
ORIGIN_TOLERANCE = 1e-4

# Longer phrases are ordered before their generic forms, such as 门扇 before 门.
ROLES = {
    'foundation': ('地基', '石基', '房基', '屋基', '台基', '基础', 'foundation', 'plinth', 'base'),
    'roof': ('屋面', '屋顶', '屋脊', '瓦脊', '逐列瓦垄', '瓦垄', '檐梁', '屋檐', 'roof', 'eaves', 'ridge'),
    'shell': ('围护', '墙体', '山墙', '外墙', '地板', '木柱', '柱子', '横梁', '门框', '窗框',
              '门阶', '墙', '柱', '梁', 'wall', 'floor', 'beam', 'post', 'column', 'trim'),
    'movable': ('门扇', '门板', '格窗', '窗扇', '窗户', '百叶窗', '门', '窗', 'door', 'window', 'shutter'),
    'accessory': ('门前石踏步', '石踏步', '踏步', '台阶', '花槽', 'steps', 'stairs'),
}
PART_TERMS = sorted((word for terms in ROLES.values() for word in terms), key=len, reverse=True)
PART_END = re.compile(r'[\s·_.-]*(' + '|'.join(map(re.escape, PART_TERMS)) + r')[\s_.-]*\d*$',
                      re.IGNORECASE)
ROLE_BY_TERM = {word: role for role, terms in ROLES.items() for word in terms}
OUTSIDE = re.compile(r'接路|小径|坡道|河岸|地形|树林|水面|碎岩|岩石|石桥|道路|篱笆|'
                     r'\b(?:path|road|terrain|water|tree|rock|bridge|fence)\b', re.IGNORECASE)
OUTLINE_EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8) if (i ^ j) in (1, 2, 4)]
_tool_feedback = {}


@dataclass
class Part:
    object: bpy.types.Object
    family: str
    role: str
    low: Vector
    high: Vector

    @property
    def center(self):
        return (self.low + self.high) * .5


@dataclass
class Plan:
    name: str
    seed: Part
    members: list
    review: list
    foundation: Part | None


def part_name(name):
    serial_free = re.sub(r'\.\d{3,}$', '', name)
    match = PART_END.search(serial_free)
    if not match:
        return serial_free, ''
    term = match[1].casefold()
    family = serial_free[:match.start()].strip(' _.-·')
    # A generic English word at the end of an unrelated word is not a role label.
    if family and term.isascii() and serial_free[match.start()].isalnum():
        return serial_free, ''
    return family, ROLE_BY_TERM[term]


def part(obj):
    family, role = part_name(obj.name)
    corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    low = Vector(min(vertex[i] for vertex in corners) for i in range(3))
    high = Vector(max(vertex[i] for vertex in corners) for i in range(3))
    return Part(obj, family, role, low, high)


def eligible(obj):
    return (obj.type == 'MESH' and obj.parent is None and not obj.constraints
            and not obj.animation_data and obj.library is None and obj.override_library is None
            and obj.data is not None and len(obj.data.vertices) > 0 and not is_generated_helper(obj))


def is_generated_helper(obj):
    return obj.get(GENERATED_MESH_KIND) in ('COLLISION', 'LOD')


def asset_root(obj):
    while obj is not None:
        if obj.type == 'EMPTY' and obj.get(ROOT_KEY):
            return obj
        obj = obj.parent
    return None


def xy_overlap(a, b, margin=0):
    return all(a.high[i] + margin >= b.low[i] and b.high[i] + margin >= a.low[i] for i in (0, 1))


def fit_inside(part_, footprint, margin):
    return all(footprint.low[i] - margin <= part_.low[i] and part_.high[i] <= footprint.high[i] + margin
               for i in (0, 1))


def infer(context, seed_object, *, related=()):
    related = set(related)
    if seed_object not in related and not eligible(seed_object):
        raise ValueError('Select a loose, editable mesh in Object Mode.')
    seed = part(seed_object)
    view = context.view_layer
    # Selection-based discovery admits other visible objects from the same view layer.
    parts = [part(obj) for obj in view.objects
             if obj != seed_object and (obj in related or (eligible(obj) and obj.visible_get(view_layer=view)))
             and not OUTSIDE.search(obj.name.replace('_', ' '))]
    peers = [p for p in parts if seed.role and seed.family and p.family.casefold() == seed.family.casefold()
             and p.role and xy_overlap(seed, p)]
    base_candidates = [p for p in (seed, *peers) if p.role == 'foundation']
    foundation = min(base_candidates, key=lambda p: ((p.center.xy - seed.center.xy).length_squared, p.low.z),
                     default=None)
    footprint = foundation or seed
    extent = max(footprint.high.x - footprint.low.x, footprint.high.y - footprint.low.y, .1)
    margin = max(.04, min(.8, extent * .08))
    floor = footprint.low.z if foundation else seed.low.z - extent * .8
    ceiling = max(seed.high.z, footprint.high.z) + extent * .28
    collections = set(seed_object.users_collection)
    members = [seed]
    review = []

    for candidate in parts:
        if not xy_overlap(footprint, candidate, margin):
            continue
        if candidate.high.z < floor - margin or candidate.low.z > ceiling:
            continue
        same_family = bool(seed.role and seed.family and candidate.family.casefold() == seed.family.casefold())
        same_collection = bool(collections.intersection(candidate.object.users_collection))
        contained = fit_inside(candidate, footprint, margin)
        close_to_seed = xy_overlap(seed, candidate, margin)
        if same_family and candidate.role and same_collection and (contained or close_to_seed):
            if candidate.role != 'accessory' and (candidate.role != 'foundation' or candidate is foundation):
                members.append(candidate)
            else:
                review.append((candidate, 'Possible foundation or nearby accessory'))
        elif same_family and (contained or candidate.role == 'accessory' or close_to_seed):
            review.append((candidate, 'Matching name, uncertain boundary or collection'))
        elif same_collection and contained and not (candidate.family and candidate.role):
            review.append((candidate, 'Fits the footprint, ownership is unlabeled'))

    return Plan(seed.family or seed_object.name, seed, members, review, foundation)


def pivot_location(members, foundation):
    if foundation:
        return Vector((foundation.center.x, foundation.center.y, foundation.low.z))
    low = [min(p.low[i] for p in members) for i in range(3)]
    high = [max(p.high[i] for p in members) for i in range(3)]
    return Vector(((low[0] + high[0]) * .5, (low[1] + high[1]) * .5, low[2]))


def foundation_center(foundation, frame):
    """Bottom centre of the foundation measured in the asset's axes."""
    local = frame.inverted_safe() @ foundation.object.matrix_world
    corners = [local @ Vector(corner) for corner in foundation.object.bound_box]
    low = Vector(min(vertex[i] for vertex in corners) for i in range(3))
    high = Vector(max(vertex[i] for vertex in corners) for i in range(3))
    center = Vector(((low.x + high.x) * .5, (low.y + high.y) * .5, low.z))
    return frame @ center


def find_foundation(root, members):
    source = root.get('blendrelay_asset_pivot_source', '')
    named = next((obj for obj in members if obj.name == source), None)
    if named:
        return part(named)
    possible = [part(obj) for obj in members if part_name(obj.name)[1] == 'foundation']
    return possible[0] if len(possible) == 1 else None


def move_root_origin(root, point, view_layer):
    """Move an assembly's origin while keeping all child transforms in place."""
    previous = root.matrix_world.copy()
    root.location += point - previous.translation
    view_layer.update()
    compensation = root.matrix_world.inverted() @ previous
    for child in root.children:
        child.matrix_parent_inverse = compensation @ child.matrix_parent_inverse


def mesh_can_recenter(obj):
    return (obj.type == 'MESH' and obj.data is not None and len(obj.data.vertices) > 0
            and obj.library is None and obj.override_library is None
            and not obj.constraints and not obj.animation_data and not obj.rigid_body and not any(obj.lock_location)
            and (obj.parent is None or obj.parent_type == 'OBJECT')
            and all(child.parent_type == 'OBJECT' for child in obj.children)
            and all(modifier.type in RECENTER_MODIFIERS for modifier in obj.modifiers)
            and part_name(obj.name)[1] != 'movable')


def move_mesh_origin(obj, center, converted):
    """Rebase a mesh, reusing the same rebased data for compatible instances."""
    data = obj.data
    key = (data.as_pointer(), tuple(center))
    if key in converted:
        obj.data = converted[key]
    else:
        if data.users > 1 or data.library:
            data = data.copy()
            obj.data = data
            converted[key] = data
        data.transform(Matrix.Translation(-center), shape_keys=True)
        data.update()

    shift = Matrix.Translation(-center)
    obj.location += obj.matrix_basis.to_3x3() @ center
    for child in obj.children:
        child.matrix_parent_inverse = shift @ child.matrix_parent_inverse


def select_object(context, obj):
    for selected in context.selected_objects:
        selected.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj


def organize(context, plan, approved):
    members = plan.members + [p for p, _ in plan.review if p.object.name in approved]
    foundation = plan.foundation if any(p is plan.foundation for p in members) else None
    if not foundation:
        foundation = min((p for p in members if p.role == 'foundation'), key=lambda p: p.low.z, default=None)
    collection = next((c for c in plan.seed.object.users_collection if c.library is None), context.scene.collection)
    root = bpy.data.objects.new(f'Asset · {plan.name}', None)
    originals = {p.object: p.object.matrix_parent_inverse.copy() for p in members}
    try:
        collection.objects.link(root)
        root.location = pivot_location(members, foundation)
        if foundation:
            root.rotation_mode = 'QUATERNION'
            root.rotation_quaternion = foundation.object.matrix_world.to_quaternion()
        root.empty_display_type = 'PLAIN_AXES'
        root.empty_display_size = max(.15, min(1.2, (plan.seed.high - plan.seed.low).length * .1))
        root[ROOT_KEY] = True
        root[MEMBERS_KEY] = json.dumps([p.object.name for p in members], ensure_ascii=False)
        root['blendrelay_asset_pivot_source'] = foundation.object.name if foundation else 'Bounds'
        context.view_layer.update()
        if foundation:
            root.location = foundation_center(foundation, root.matrix_world)
            context.view_layer.update()
        inverse = root.matrix_world.inverted()
        for member in members:
            member.object.parent = root
            member.object.matrix_parent_inverse = inverse
        context.view_layer.update()
        select_object(context, root)
    except Exception:
        for obj, inverse in originals.items():
            if obj.parent == root:
                obj.parent = None
                obj.matrix_parent_inverse = inverse
        bpy.data.objects.remove(root, do_unlink=True)
        raise
    return root


def dissolve(context, root):
    recorded = set(json.loads(root.get(MEMBERS_KEY, '[]')))
    children = tuple(root.children)
    if {obj.name for obj in children} != recorded:
        raise ValueError('The asset hierarchy changed. Use Blender Undo to undo the original operation.')
    transforms = {obj: obj.matrix_world.copy() for obj in children}
    for obj, matrix in transforms.items():
        obj.parent = None
        obj.matrix_parent_inverse.identity()
        obj.matrix_world = matrix
    bpy.data.objects.remove(root, do_unlink=True)
    context.view_layer.update()
    if children:
        select_object(context, children[0])


def asset_viewport(context):
    area = getattr(context, 'area', None)
    if area and area.type == 'VIEW_3D':
        return area
    screen = getattr(context, 'screen', None)
    return max((item for item in screen.areas if item.type == 'VIEW_3D'),
               key=lambda item: item.width * item.height, default=None) if screen else None


def selectable_asset_objects(context):
    area = asset_viewport(context)
    if area and getattr(context, 'area', None) != area:
        region = next((item for item in area.regions if item.type == 'WINDOW'), None)
        if region:
            with context.temp_override(area=area, region=region):
                return tuple(bpy.context.selectable_objects)
    objects = getattr(context, 'selectable_objects', None)
    if objects is not None:
        return tuple(objects)
    return tuple(obj for obj in context.view_layer.objects
                 if obj.visible_get(view_layer=context.view_layer) and not obj.hide_select)


def redraw_review(_item, context):
    if area := asset_viewport(context):
        area.tag_redraw()


def tool_report(operator, context, message, level='INFO'):
    """Keep the last result next to the tools, even after Blender's report fades."""
    operator.report({level}, message)
    scene = getattr(context, 'scene', None)
    if scene is not None:
        _tool_feedback[scene.as_pointer()] = (level, message)
    screen = getattr(context, 'screen', None)
    if screen:
        for area in screen.areas:
            if area.type in {'VIEW_3D', 'NODE_EDITOR'}:
                area.tag_redraw()


@bpy.app.handlers.persistent
def _clear_tool_feedback(*_):
    _tool_feedback.clear()


def _draw_tool_feedback(layout, context):
    entry = _tool_feedback.get(context.scene.as_pointer())
    if entry is None:
        return
    from . import ai_editor
    level, message = entry
    scale = ai_editor._ui_scale()
    width = max(100 * scale, context.region.width - 52 * scale)
    lines = ai_editor._wrap(message, width, 11.5 * scale)
    box = layout.box()
    box.label(text=tr('Last Tool Result'), icon='ERROR' if level in {'ERROR', 'WARNING'} else 'INFO')
    for line in lines:
        box.label(text=line)


class BR_PG_AssetReview(bpy.types.PropertyGroup):
    object_name: bpy.props.StringProperty(options={'SKIP_SAVE'})
    reason: bpy.props.StringProperty(options={'SKIP_SAVE'})
    include: bpy.props.BoolProperty(default=False, options={'SKIP_SAVE'}, update=redraw_review)


_preview = None


@bpy.app.handlers.persistent
def stop_preview(*_):
    global _preview
    if _preview is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_preview, 'WINDOW')
        _preview = None


def draw_review(area_id, object_names, rows):
    if bpy.context.area is None or bpy.context.area.as_pointer() != area_id:
        return
    approved = {row.object_name for row in rows if row.include}
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    depth = gpu.state.depth_test_get()
    gpu.state.depth_test_set('NONE')
    try:
        for name in object_names:
            obj = bpy.context.scene.objects.get(name)
            if obj is None:
                continue
            bounds = part(obj)
            coords = [tuple(bounds.high[i] if bit & (1 << i) else bounds.low[i] for i in range(3))
                      for bit in range(8)]
            shader.bind()
            shader.uniform_float('color', (0.40, .92, .56, 1) if name in approved else (1, .64, .13, 1))
            batch_for_shader(shader, 'LINES', {'pos': coords}, indices=OUTLINE_EDGES).draw(shader)
    finally:
        gpu.state.depth_test_set(depth)


def finish_preview(context):
    stop_preview()
    if area := asset_viewport(context):
        area.tag_redraw()


class BR_OT_OrganizeGameAsset(bpy.types.Operator):
    bl_idname = 'blendrelay.organize_game_asset'
    bl_label = 'Organize as Game Asset'
    bl_description = 'Find an assembly from the selected part and place its root at the foundation'
    bl_options = {'REGISTER', 'UNDO'}

    seed_name: bpy.props.StringProperty(options={'SKIP_SAVE', 'HIDDEN'})
    review: bpy.props.CollectionProperty(type=BR_PG_AssetReview, options={'SKIP_SAVE', 'HIDDEN'})
    reviewed: bpy.props.BoolProperty(options={'SKIP_SAVE', 'HIDDEN'})

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        if context.mode != 'OBJECT':
            cls.poll_message_set(tr('Switch to Object Mode to use asset tools.'))
            return False
        if not obj or not (obj.type == 'MESH' or asset_root(obj)):
            cls.poll_message_set(tr('Select a loose, editable mesh in Object Mode.'))
            return False
        return True

    def invoke(self, context, _event):
        global _preview
        seed = context.active_object
        root = asset_root(seed)
        if root:
            select_object(context, root)
            tool_report(self, context, tr('This model is already organized. The asset root is selected.'))
            return {'FINISHED'}
        try:
            plan = infer(context, seed)
        except ValueError as error:
            tool_report(self, context, tr(str(error)), 'WARNING')
            return {'CANCELLED'}
        self.seed_name = seed.name
        self.review.clear()
        if not plan.review and plan.foundation:
            return self.execute(context)
        for candidate, reason in plan.review:
            row = self.review.add()
            row.object_name = candidate.object.name
            row.reason = reason
        self.reviewed = True
        self._count = len(plan.members)
        self._has_foundation = plan.foundation in plan.members
        stop_preview()
        viewport = asset_viewport(context)
        if plan.review and viewport:
            names = [candidate.object.name for candidate, _ in plan.review]
            _preview = bpy.types.SpaceView3D.draw_handler_add(
                draw_review, (viewport.as_pointer(), names, self.review), 'WINDOW', 'POST_VIEW')
            viewport.tag_redraw()
        return context.window_manager.invoke_props_dialog(
            self, width=470, title=tr('Organize as Game Asset'), confirm_text=tr('Organize Asset'), translate=False)

    def draw(self, _context):
        layout = self.layout
        layout.label(text=tr('{count} parts matched', count=getattr(self, '_count', 0)), icon='CHECKMARK')
        if not getattr(self, '_has_foundation', True):
            layout.label(text=tr('No confirmed foundation. The pivot uses the bottom of the included parts.'), icon='INFO')
        if self.review:
            layout.label(text=tr('Amber means uncertain. Check the parts to include.'), icon='QUESTION')
            for row in self.review:
                line = layout.row()
                line.prop(row, 'include', text=row.object_name)
                line.label(text=tr(row.reason))
        layout.label(text=tr('Doors, windows, and other parts remain separate meshes.'))

    def execute(self, context):
        finish_preview(context)
        seed = context.view_layer.objects.get(self.seed_name) if self.seed_name else context.active_object
        if not seed:
            tool_report(self, context, tr('Select a loose, editable mesh in Object Mode.'), 'WARNING')
            return {'CANCELLED'}
        root = asset_root(seed)
        if root:
            select_object(context, root)
            tool_report(self, context, tr('This model is already organized. The asset root is selected.'))
            return {'FINISHED'}
        try:
            plan = infer(context, seed)
            approved = {row.object_name for row in self.review if row.include}
            if plan.review and (not self.reviewed or set(row.object_name for row in self.review) !=
                                {candidate.object.name for candidate, _ in plan.review}):
                tool_report(self, context, tr('Open the asset organizer to review uncertain parts.'), 'WARNING')
                return {'CANCELLED'}
            root = organize(context, plan, approved)
        except (ValueError, RuntimeError) as error:
            tool_report(self, context, tr(str(error)), 'WARNING')
            return {'CANCELLED'}
        tool_report(self, context, tr('Organized {count} parts. The asset root is selected.', count=len(root.children)))
        return {'FINISHED'}

    def cancel(self, context):
        finish_preview(context)


class BR_OT_UnpackGameAsset(bpy.types.Operator):
    bl_idname = 'blendrelay.unpack_game_asset'
    bl_label = 'Undo Asset Organization'
    bl_description = 'Remove the generated root and keep the current placement of its parts'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        if context.mode != 'OBJECT':
            cls.poll_message_set(tr('Switch to Object Mode to use asset tools.'))
            return False
        if not asset_root(context.active_object):
            cls.poll_message_set(tr('Select an organized asset to restore its individual parts.'))
            return False
        return True

    def execute(self, context):
        try:
            root = asset_root(context.active_object)
            if not root:
                raise ValueError('Select an organized asset to restore its individual parts.')
            name = root.name
            dissolve(context, root)
        except (ValueError, RuntimeError) as error:
            tool_report(self, context, tr(str(error)), 'WARNING')
            return {'CANCELLED'}
        tool_report(self, context, tr('Ungrouped {name}. The parts kept their positions.', name=name))
        return {'FINISHED'}


class BR_OT_RecenterGameAsset(bpy.types.Operator):
    bl_idname = 'blendrelay.recenter_game_asset'
    bl_label = 'Set Center Cursor'
    bl_description = 'Move the origin, transform gizmo, and 3D cursor to the foundation centre or mesh centre'
    bl_options = {'UNDO'}

    all_models: bpy.props.BoolProperty(name='All models', default=False, options={'SKIP_SAVE'})

    @classmethod
    def description(cls, _context, properties):
        if properties.all_models:
            return tr('Set origins across the current scene while keeping the model positions and door and window pivots')
        return tr(cls.bl_description)

    @classmethod
    def poll(cls, context):
        if context.mode != 'OBJECT':
            cls.poll_message_set(tr('Switch to Object Mode to use asset tools.'))
            return False
        return context.scene is not None

    def execute(self, context):
        from . import asset_check

        view = context.view_layer
        view.update()
        source = context.scene.objects if self.all_models else context.selected_objects
        if not source:
            tool_report(self, context, tr('Select a model to set its center cursor.'), 'WARNING')
            return {'CANCELLED'}
        objects = dict.fromkeys(asset_root(obj) or obj for obj in source
                                if not is_generated_helper(obj)
                                and (not self.all_models or obj.type == 'MESH' or obj.get(ROOT_KEY)))
        roots, processed = [], set()
        changed = centered = protected = skipped = bounds_used = 0
        converted = {}
        depsgraph = context.evaluated_depsgraph_get()
        for obj in objects:
            if obj.get(ROOT_KEY):
                if (obj.name not in view.objects or obj.parent or obj.constraints or obj.animation_data
                        or obj.library or obj.override_library
                        or any(obj.lock_location)
                        or abs(obj.matrix_world.to_3x3().determinant()) < 1e-12):
                    skipped += 1
                    continue
                members = tuple(child for child in obj.children_recursive
                                if child.type == 'MESH' and not is_generated_helper(child))
                if not members:
                    skipped += 1
                    continue
                foundation = find_foundation(obj, members)
                if foundation:
                    point = foundation_center(foundation, obj.matrix_world)
                else:
                    point = pivot_location([part(child) for child in members], None)
                    bounds_used += 1
                roots.append(obj)
                processed.add(obj)
                if (point - obj.matrix_world.translation).length <= ORIGIN_TOLERANCE:
                    centered += 1
                    continue
                move_root_origin(obj, point, view)
            else:
                if obj.type == 'MESH' and part_name(obj.name)[1] == 'movable':
                    protected += 1
                    continue
                if not mesh_can_recenter(obj):
                    skipped += 1
                    continue
                bounds_obj = obj.evaluated_get(depsgraph) if obj.modifiers and obj.name in view.objects else obj
                corners = [Vector(corner) for corner in bounds_obj.bound_box]
                center = sum(corners, Vector()) / len(corners)
                processed.add(obj)
                if center.length <= ORIGIN_TOLERANCE:
                    centered += 1
                    continue
                move_mesh_origin(obj, center, converted)
            changed += 1

        if not processed:
            tool_report(self, context, tr('No safe origin could be inferred for the selection.'), 'WARNING')
            return {'CANCELLED'}
        view.update()
        active = view.objects.active
        active = (asset_root(active) or active) if active else None
        if not self.all_models and active not in processed:
            active = next(obj for obj in objects if obj in processed)
        if active in processed:
            if not self.all_models and len(objects) == 1:
                select_object(context, active)
            else:
                active.select_set(True)
                view.objects.active = active
            context.scene.tool_settings.transform_pivot_point = 'ACTIVE_ELEMENT'
            context.scene.cursor.location = active.matrix_world.translation
        asset_check.refresh_report(context, roots)
        message = tr('Origins adjusted: {changed} · Already centred: {centred} · Skipped: {skipped}',
                     changed=changed, centred=centered, skipped=skipped)
        if protected:
            message += ' · ' + tr('Door/window pivots kept: {count}', count=protected)
        if bounds_used:
            message += ' · ' + tr('Used the bottom centre of the model for {count} assets', count=bounds_used)
        tool_report(self, context, message, 'WARNING' if skipped else 'INFO')
        return {'FINISHED'}


def draw_actions(layout, context, *, in_panel=False):
    from . import asset_batch, asset_check, asset_selection, ground_review, route_check
    root = asset_root(context.active_object)
    viewport = asset_viewport(context)
    isolate_label = tr('Restore Viewport' if viewport and viewport.spaces.active.local_view else 'Isolate Selection')
    layout.operator(asset_selection.BR_OT_SelectWholeAsset.bl_idname,
                    text=tr(asset_selection.BR_OT_SelectWholeAsset.bl_label), icon='RESTRICT_SELECT_OFF')
    layout.operator('blendrelay.select_same_model', icon='LINKED')
    layout.operator('blendrelay.isolate_game_asset', text=isolate_label, icon='ZOOM_SELECTED')
    if not root:
        layout.operator(BR_OT_OrganizeGameAsset.bl_idname, icon='OUTLINER_OB_EMPTY')
    layout.operator(BR_OT_RecenterGameAsset.bl_idname, text=tr('Set Center Cursor'), icon='PIVOT_BOUNDBOX')
    if not in_panel:
        layout.operator('blendrelay.ground_selected', text=tr('Smart Grounding'), icon='SNAP_FACE').choose_scope = True
    else:
        layout.operator(BR_OT_RecenterGameAsset.bl_idname, text=tr('Set Center Cursors for All Models'),
                        icon='OBJECT_DATA').all_models = True
    if root:
        layout.operator(BR_OT_UnpackGameAsset.bl_idname, text=tr('Undo Asset Organization'), icon='LOOP_BACK')
    if not in_panel:
        return

    repair = layout.box()
    repair.label(text=tr('Inspection and Repair'))
    repair.operator(asset_check.BR_OT_CheckGameAsset.bl_idname, icon='VIEWZOOM')
    repair.operator('blendrelay.ground_selected', text=tr('Smart Grounding'), icon='SNAP_FACE').choose_scope = True
    ground_review.draw(repair, context)
    repair.operator('blendrelay.repair_road_seam', icon='LINKED')
    route_check.draw(repair, context)
    asset_check.draw_latest(repair, context)

    placement = layout.box()
    placement.label(text=tr('Placement and Replacement'))
    placement.operator('blendrelay.clear_asset_footprint', icon='BRUSH_DATA')
    placement.operator('blendrelay.space_asset_evenly', icon='MOD_ARRAY')
    placement.operator('blendrelay.replace_game_props', icon='FILE_REFRESH')
    placement.operator('blendrelay.batch_rename_assets', icon='SORTALPHA')

    preparation = layout.box()
    preparation.label(text=tr('Game Asset Preparation'))
    preparation.operator('blendrelay.generate_collision', icon='MESH_CUBE')
    preparation.operator('blendrelay.generate_lod', icon='MOD_DECIM')
    preparation.operator('blendrelay.inspect_export_readiness', icon='VIEWZOOM')
    preparation.operator('blendrelay.inspect_all_assets', icon='VIEWZOOM')
    asset_batch.draw_report(preparation, context)

    files = layout.box()
    files.label(text=tr('Save and Export'))
    files.operator('blendrelay.save_asset_test_copy', icon='FILE_BLEND')
    files.operator('blendrelay.publish_blender_asset', icon='ASSET_MANAGER')
    files.operator('blendrelay.export_asset_godot', icon='EXPORT')
    files.operator('blendrelay.update_asset_godot', icon='FILE_REFRESH')
    files.operator('blendrelay.generate_asset_views', icon='RENDER_STILL')


def draw_context_menu(self, context):
    if BR_OT_OrganizeGameAsset.poll(context):
        self.layout.separator()
        self.layout.operator_context = 'INVOKE_DEFAULT'
        draw_actions(self.layout, context)


class BR_PT_GameAsset(bpy.types.Panel):
    bl_idname = 'BR_PT_game_asset'
    bl_label = 'One-Click Tools'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'BlendRelay'
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        from . import ai_editor
        return ai_editor.viewport_settings_visible(context)

    def draw(self, context):
        self.layout.operator_context = 'INVOKE_DEFAULT'
        _draw_tool_feedback(self.layout, context)
        if context.mode != 'OBJECT':
            self.layout.label(text=tr('Switch to Object Mode to use asset tools.'), icon='INFO')
        elif not getattr(context, 'selected_objects', None):
            self.layout.label(text=tr('Select an object to use tools for the current selection.'), icon='INFO')
        self.layout.prop(context.scene, 'blendrelay_select_whole_asset', text=tr('Click to select whole asset'))
        draw_actions(self.layout, context, in_panel=True)


CLASSES = (BR_PG_AssetReview, BR_OT_OrganizeGameAsset, BR_OT_UnpackGameAsset, BR_OT_RecenterGameAsset, BR_PT_GameAsset)


def register():
    from . import asset_selection
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.VIEW3D_MT_object_context_menu.append(draw_context_menu)
    bpy.app.handlers.load_pre.append(stop_preview)
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        handlers.append(_clear_tool_feedback)
    asset_selection.register()


def unregister():
    from . import asset_selection
    asset_selection.unregister()
    stop_preview()
    bpy.app.handlers.load_pre.remove(stop_preview)
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        handlers.remove(_clear_tool_feedback)
    _clear_tool_feedback()
    bpy.types.VIEW3D_MT_object_context_menu.remove(draw_context_menu)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
