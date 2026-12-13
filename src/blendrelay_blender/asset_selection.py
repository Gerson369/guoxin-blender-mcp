# SPDX-License-Identifier: GPL-3.0-or-later
"""Select related parts explicitly and promote plain picks of organized parts."""

import re

import bpy
from bpy_extras import view3d_utils
from mathutils import Vector

from . import game_assets
from .localization import tr


_listeners = {}


def selection_seed(context):
    area = getattr(context, 'area', None)
    active = context.view_layer.objects.active
    if area and area.type == 'OUTLINER':
        selected = [item for item in getattr(context, 'selected_ids', ()) if isinstance(item, bpy.types.Object)]
        return active if active in selected else next(iter(selected), None)
    if active and active.select_get(view_layer=context.view_layer):
        return active
    selected = getattr(context, 'selected_objects', ()) or ()
    return selected[0] if len(selected) == 1 else None


# Preserve the run number. Blender adds the final .001 suffix per rail or post.
FENCE_PART = re.compile(
    r'^(.*?(?:木篱笆?|篱笆|围栏|栏杆|fence)[\s_.-]*\d+)'
    r'[\s·_.-]*(?:横杆|立柱|木桩|桩|rails?|posts?)(?:\.\d{3,})?$',
    re.IGNORECASE,
)

GARDEN_BED = re.compile(r'土床|种植床|\b(?:garden|vegetable|planting|raised)[\s-]+beds?\b', re.I)
GARDEN_ROW = re.compile(r'田畦|菜畦|田垄|菜垄|\b(?:crop|vegetable|planting)[\s-]+rows?\b', re.I)


def _garden_bed_surface(obj, depsgraph):
    surface = obj.evaluated_get(depsgraph)
    if not surface.data.polygons:
        return None
    matrix = surface.matrix_world
    inverse = matrix.inverted_safe()
    corners = [matrix @ Vector(corner) for corner in surface.bound_box]
    low = tuple(min(corner[axis] for corner in corners) for axis in range(2))
    high = tuple(max(corner[axis] for corner in corners) for axis in range(3))
    down = inverse.to_3x3() @ Vector((0, 0, -1))
    return surface, inverse, low, high, down.normalized()


def _garden_row_owner(row, beds, depsgraph, tolerance):
    evaluated = row.evaluated_get(depsgraph)
    polygons = evaluated.data.polygons
    if not polygons:
        return None
    # Edge vertices may overhang the bed even when the entire row follows it.
    # Sample face centres against the actual soil mesh to keep adjacent beds separate.
    stride = max(1, (len(polygons) + 63) // 64)
    points = [evaluated.matrix_world @ polygons[index].center
              for index in range(0, len(polygons), stride)]
    owner = None
    for bed, (surface, inverse, low, high, down) in beds.items():
        supported = 0
        for point in points:
            if not all(low[axis] <= point[axis] <= high[axis] for axis in range(2)):
                continue
            origin = inverse @ Vector((point.x, point.y, high[2] + tolerance))
            hit, location, _, _ = surface.ray_cast(origin, down)
            if hit and abs((surface.matrix_world @ location).z - point.z) <= tolerance:
                supported += 1
        if supported * 3 >= len(points) * 2:
            if owner is not None:
                return None
            owner = bed
    return owner


def garden_group(context, seed, selectable):
    name = seed.name.replace('_', ' ')
    if seed not in selectable or not (GARDEN_BED.search(name) or GARDEN_ROW.search(name)):
        return []
    depsgraph = context.evaluated_depsgraph_get()
    beds, rows = {}, []
    for obj in selectable:
        if obj.type != 'MESH' or obj.parent or game_assets.is_generated_helper(obj):
            continue
        name = obj.name.replace('_', ' ')
        if GARDEN_BED.search(name):
            if surface := _garden_bed_surface(obj, depsgraph):
                beds[obj] = surface
        elif GARDEN_ROW.search(name):
            rows.append(obj)
    if not beds or (seed not in beds and seed not in rows):
        return []
    # Import here because asset placement also uses the selection helpers.
    from .asset_placement import metres_per_unit
    tolerance = .5 / metres_per_unit(context.scene)
    owners = {row: _garden_row_owner(row, beds, depsgraph, tolerance) for row in rows}
    bed = seed if seed in beds else owners.get(seed)
    if bed is None:
        return []
    return [bed, *(row for row, owner in owners.items() if owner == bed)]


def fence_group(seed, selectable):
    match = FENCE_PART.fullmatch(seed.name)
    if not match:
        return []
    family = match[1].casefold()
    candidates = dict.fromkeys(obj for collection in seed.users_collection for obj in collection.objects)
    members = []
    for obj in candidates:
        if obj.type != 'MESH' or obj not in selectable:
            continue
        part = FENCE_PART.fullmatch(obj.name)
        if part and part[1].casefold() == family:
            members.append(obj)
    # A lone match may already have its own root. Only expand a recognized run
    # when it has at least one other physical piece.
    if len(members) < 2:
        return []
    for obj in tuple(members):
        if (root := game_assets.asset_root(obj)) in selectable and len(root.children_recursive) == 1:
            members.append(root)
    return list(dict.fromkeys(members))


def whole_asset(context, seed, selectable):
    root = game_assets.asset_root(seed)
    if root:
        children = root.children_recursive
        if len(children) == 1 and children[0] in selectable and (fence := fence_group(children[0], selectable)):
            return root, fence
        return root, [obj for obj in (root, *children) if obj in selectable]

    if fence := fence_group(seed, selectable):
        return seed, fence

    if garden := garden_group(context, seed, selectable):
        return seed, garden

    family, role = game_assets.part_name(seed.name)
    if family and role and game_assets.eligible(seed) and not game_assets.OUTSIDE.search(seed.name):
        plan = game_assets.infer(context, seed)
        members = [part.object for part in plan.members if part.object in selectable]
        return seed, members
    return seed, [seed]


class BR_OT_SelectWholeAsset(bpy.types.Operator):
    bl_idname = 'blendrelay.select_whole_asset'
    bl_label = 'Select Whole Asset in One Click'
    bl_description = 'Select the whole asset from one part while preserving the scene hierarchy'
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        if context.mode != 'OBJECT':
            cls.poll_message_set(tr('Switch to Object Mode to use asset tools.'))
            return False
        if selection_seed(context) is None:
            cls.poll_message_set(tr('Select one part to find its whole asset.'))
            return False
        return True

    def execute(self, context):
        view = context.view_layer
        seed = selection_seed(context)
        if seed is None:
            game_assets.tool_report(self, context, tr('Select one part to find its whole asset.'), 'WARNING')
            return {'CANCELLED'}
        selectable = set(game_assets.selectable_asset_objects(context))
        active, members = whole_asset(context, seed, selectable)
        if seed not in selectable or len(members) < 2:
            game_assets.tool_report(self, context, tr('No whole asset could be identified. Selection kept.'))
            return {'CANCELLED'}
        for obj in context.selected_objects:
            obj.select_set(False, view_layer=view)
        for obj in members:
            obj.select_set(True, view_layer=view)
        view.objects.active = active if active in members else seed
        game_assets.tool_report(self, context, tr('Selected {count} asset objects', count=len(members)))
        return {'FINISHED'}


def _draw_outliner_selection(self, context):
    if BR_OT_SelectWholeAsset.poll(context):
        self.layout.operator(BR_OT_SelectWholeAsset.bl_idname,
                             text=tr(BR_OT_SelectWholeAsset.bl_label), icon='RESTRICT_SELECT_OFF')


OUTLINER_MENUS = ('OUTLINER_MT_object', 'OUTLINER_MT_context_menu')


def viewport_region(screen, x, y):
    for area in screen.areas:
        if area.type != 'VIEW_3D' or not (area.x <= x < area.x + area.width and area.y <= y < area.y + area.height):
            continue
        for region in area.regions:
            if region.type in {'UI', 'TOOLS', 'HEADER', 'TOOL_HEADER', 'ASSET_SHELF', 'ASSET_SHELF_HEADER'}:
                if region.width > 1 and region.height > 1 and (
                    region.x <= x < region.x + region.width and region.y <= y < region.y + region.height
                ):
                    return None
        region = next((r for r in area.regions if r.type == 'WINDOW' and r.x <= x < r.x + r.width
                       and r.y <= y < r.y + r.height), None)
        if region:
            return area, region
    return None


def picked_same_part(context, obj, x, y):
    region = context.region
    view = context.region_data
    if view is None:
        return False
    coords = (x - region.x, y - region.y)
    origin = view3d_utils.region_2d_to_origin_3d(region, view, coords, clamp=context.space_data.clip_end)
    direction = view3d_utils.region_2d_to_vector_3d(region, view, coords)
    hit, _, _, _, target, _ = context.scene.ray_cast(context.evaluated_depsgraph_get(), origin, direction)
    return hit and target is not None and target.original == obj


def finish_pick(window, screen, scene, area, region, before, x, y):
    try:
        if window.screen != screen or window.scene != scene or not scene.blendrelay_select_whole_asset:
            return None
        with bpy.context.temp_override(window=window, area=area, region=region):
            context = bpy.context
            if context.mode != 'OBJECT' or not space_is_pickable(context.space_data):
                return None
            obj = context.view_layer.objects.active
            if not obj or not obj.select_get(view_layer=context.view_layer):
                return None
            root = game_assets.asset_root(obj)
            if root is None or root == obj or root.hide_select or not root.visible_get(view_layer=context.view_layer):
                return None
            if obj != before or picked_same_part(context, obj, x, y):
                game_assets.select_object(context, root)
                if scene.tool_settings.transform_pivot_point == 'CURSOR':
                    scene.tool_settings.transform_pivot_point = 'ACTIVE_ELEMENT'
                area.tag_redraw()
    except (AttributeError, ReferenceError, RuntimeError, TypeError):
        pass  # The view or its layout was replaced after the click.
    return None


def space_is_pickable(space):
    return space and space.type == 'VIEW_3D' and not space.local_view


class BR_OT_AssetSelectionListener(bpy.types.Operator):
    bl_idname = 'blendrelay.asset_selection_listener'
    bl_label = 'BlendRelay Asset Click Listener'
    bl_options = {'INTERNAL'}

    def execute(self, context):
        key = context.window.as_pointer()
        if key in _listeners:
            return {'CANCELLED'}
        self._window = key
        self._press = None
        _listeners[key] = self
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if _listeners.get(self._window) is not self:
            return {'CANCELLED'}
        if event.type in {'ESC', 'RIGHTMOUSE', 'WINDOW_DEACTIVATE'}:
            self._press = None
        if event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'} and self._press:
            px, py = self._press[3:5]
            if abs(event.mouse_x - px) > 5 or abs(event.mouse_y - py) > 5:
                self._press = None
        if event.type == 'LEFTMOUSE':
            self.handle_click(context, event)
        return {'PASS_THROUGH'}

    def handle_click(self, context, event):
        window = context.window
        scene = context.scene
        if not window or not scene or context.mode != 'OBJECT' or not scene.blendrelay_select_whole_asset:
            self._press = None
            return
        if event.shift or event.ctrl or event.alt or event.oskey:
            self._press = None
            return
        x, y = event.mouse_x, event.mouse_y
        if event.value == 'PRESS':
            hit = viewport_region(window.screen, x, y)
            if hit and space_is_pickable(hit[0].spaces.active):
                self._press = (window.screen, *hit, x, y, context.view_layer.objects.active)
            else:
                self._press = None
        elif event.value == 'RELEASE' and self._press:
            screen, area, region, px, py, before = self._press
            self._press = None
            if window.screen == screen and abs(x - px) <= 5 and abs(y - py) <= 5:
                if viewport_region(screen, x, y) == (area, region):
                    bpy.app.timers.register(lambda: finish_pick(window, screen, scene, area, region, before, x, y),
                                            first_interval=0)


def ensure_listeners():
    manager = bpy.context.window_manager
    if manager is None:
        return .5
    windows = {window.as_pointer(): window for window in manager.windows}
    for key in _listeners.keys() - windows.keys():
        _listeners.pop(key, None)
    for key in windows.keys() - _listeners.keys():
        try:
            with bpy.context.temp_override(window=windows[key]):
                bpy.ops.blendrelay.asset_selection_listener()
        except (RuntimeError, ReferenceError):
            pass
    return .5


@bpy.app.handlers.persistent
def reset_listeners(*_):
    _listeners.clear()


def register():
    bpy.types.Scene.blendrelay_select_whole_asset = bpy.props.BoolProperty(
        name='Click to select whole asset', default=True)
    bpy.utils.register_class(BR_OT_SelectWholeAsset)
    bpy.utils.register_class(BR_OT_AssetSelectionListener)
    for name in OUTLINER_MENUS:
        getattr(bpy.types, name).append(_draw_outliner_selection)
    bpy.app.handlers.load_post.append(reset_listeners)
    if not bpy.app.background:
        bpy.app.timers.register(ensure_listeners, first_interval=.3, persistent=True)


def unregister():
    if bpy.app.timers.is_registered(ensure_listeners):
        bpy.app.timers.unregister(ensure_listeners)
    bpy.app.handlers.load_post.remove(reset_listeners)
    reset_listeners()
    for name in OUTLINER_MENUS:
        getattr(bpy.types, name).remove(_draw_outliner_selection)
    bpy.utils.unregister_class(BR_OT_AssetSelectionListener)
    bpy.utils.unregister_class(BR_OT_SelectWholeAsset)
    del bpy.types.Scene.blendrelay_select_whole_asset
