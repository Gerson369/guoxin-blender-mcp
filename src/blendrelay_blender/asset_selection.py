# SPDX-License-Identifier: GPL-3.0-or-later
"""Promote plain viewport picks of an organized part to the asset root."""

import bpy
from bpy_extras import view3d_utils

from . import game_assets


_listeners = {}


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
    bpy.utils.register_class(BR_OT_AssetSelectionListener)
    bpy.app.handlers.load_post.append(reset_listeners)
    if not bpy.app.background:
        bpy.app.timers.register(ensure_listeners, first_interval=.3, persistent=True)


def unregister():
    if bpy.app.timers.is_registered(ensure_listeners):
        bpy.app.timers.unregister(ensure_listeners)
    bpy.app.handlers.load_post.remove(reset_listeners)
    reset_listeners()
    bpy.utils.unregister_class(BR_OT_AssetSelectionListener)
    del bpy.types.Scene.blendrelay_select_whole_asset
