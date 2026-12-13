# SPDX-License-Identifier: GPL-3.0-or-later
"""Native menu and interactive screen-space selection for viewport attachments."""

import bpy
from .asset_selection import viewport_region
from .localization import tr


class BLENDRELAY_MT_capture(bpy.types.Menu):
    bl_idname = 'BLENDRELAY_MT_capture'
    bl_label = 'Attach viewport screenshot'

    def draw(self, context):
        layout = self.layout
        layout.operator_context = 'EXEC_DEFAULT'
        layout.operator('blendrelay.attach_viewport_screenshot', text=tr('Entire viewport'), icon='IMAGE_DATA')
        layout.operator('blendrelay.capture_viewport_region', text=tr('Select screenshot region'), icon='SELECT_SET')


class BR_OT_CaptureViewportRegion(bpy.types.Operator):
    bl_idname = 'blendrelay.capture_viewport_region'
    bl_label = 'Select screenshot region'
    bl_options = {'INTERNAL'}

    def execute(self, context):
        """Arm selection in the 3D viewport after the camera menu has closed."""
        from . import bridge_ui
        window, screen, scene = context.window, context.screen, context.scene
        area, region = bridge_ui.viewport_for_attachment(context)
        if not window or region is None:
            self.report({'WARNING'}, tr('Open a 3D viewport to attach a screenshot.'))
            return {'CANCELLED'}

        def arm():
            try:
                if window.screen == screen and window.scene == scene and area in screen.areas.values():
                    with bpy.context.temp_override(window=window, area=area, region=region):
                        bpy.ops.blendrelay.capture_viewport_region('INVOKE_DEFAULT')
            except (ReferenceError, RuntimeError):
                pass
            return None

        bpy.app.timers.register(arm, first_interval=0)
        return {'FINISHED'}

    def invoke(self, context, event):
        from . import bridge_ui
        self.hint_area, self.hint_region = bridge_ui.viewport_for_attachment(context)
        if not context.window or self.hint_region is None:
            self.report({'WARNING'}, tr('Open a 3D viewport to attach a screenshot.'))
            return {'CANCELLED'}
        self.window, self.screen, self.scene = context.window, context.screen, context.scene
        self.area = self.region = None
        self.start = self.end = None
        self.handler = bpy.types.SpaceView3D.draw_handler_add(self.draw_selection, (), 'WINDOW', 'POST_PIXEL')
        self.window.cursor_modal_set('CROSSHAIR')
        self.hint_area.tag_redraw()
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def draw_selection(self):
        from . import viewport_hud as hud
        region = self.region or self.hint_region
        if bpy.context.region != region:
            return
        hud._draw_text(tr('Drag to capture · Esc to cancel'), 16, region.height - 32, size=14)
        if self.start is None or self.end is None:
            return
        x0, x1 = sorted((self.start[0], self.end[0]))
        y0, y1 = sorted((self.start[1], self.end[1]))
        if x1 > x0 and y1 > y0:
            hud._draw_rounded_box(x0 - region.x, y0 - region.y, x1 - x0, y1 - y0, 0,
                                  fill_color=(.10, .55, 1.0, .22), border_color=(.25, .75, 1.0, 1.0))

    def cancel(self, context):
        if getattr(self, 'handler', None) is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self.handler, 'WINDOW')
            self.handler = None
        try:
            self.window.cursor_modal_restore()
            if self.window.screen == self.screen:
                for area in self.screen.areas:
                    if area.type == 'VIEW_3D':
                        area.tag_redraw()
        except ReferenceError:
            pass

    def _update_target(self, x, y, press):
        hit = viewport_region(self.screen, x, y)
        if not hit:
            return
        area, region = hit
        if self.hint_area != area:
            if self.hint_area in self.screen.areas.values():
                self.hint_area.tag_redraw()
            self.hint_area, self.hint_region = area, region
            area.tag_redraw()
        if press:
            self.area, self.region = hit
            self.geometry = _capture_geometry(area, region)
            self.start = self.end = (x, y)

    def modal(self, context, event):
        if (not context.window or context.window.screen != self.screen or context.scene != self.scene
                or event.type in {'ESC', 'RIGHTMOUSE'}):
            self.cancel(context)
            return {'CANCELLED'}
        x, y = event.mouse_x, event.mouse_y
        if self.start is None:
            press = event.type == 'LEFTMOUSE' and event.value == 'PRESS'
            if press or event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'}:
                self._update_target(x, y, press)
            return {'RUNNING_MODAL'}
        try:
            unchanged = (self.area in self.screen.areas.values()
                         and self.region in self.area.regions.values()
                         and _capture_geometry(self.area, self.region) == self.geometry)
        except ReferenceError:
            unchanged = False
        if not unchanged:
            self.cancel(context)
            self.report({'WARNING'}, tr('The viewport changed. Select the screenshot region again.'))
            return {'CANCELLED'}
        r = self.region
        point = (min(max(x, r.x), r.x + r.width - 1), min(max(y, r.y), r.y + r.height - 1))
        if event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE', 'LEFTMOUSE'}:
            self.end = point
            self.area.tag_redraw()
        if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
            if min(abs(point[0] - self.start[0]), abs(point[1] - self.start[1])) < 4:
                self.start = self.end = None
                self.area = self.region = None
                return {'RUNNING_MODAL'}
            x0, x1 = sorted((self.start[0], point[0]))
            y0, y1 = sorted((self.start[1], point[1]))
            window, screen, scene, area, region = self.window, self.screen, self.scene, self.area, self.region
            geometry = self.geometry
            self.cancel(context)

            def capture():
                from . import ai_editor, bridge_ui
                try:
                    if window.screen != screen or window.scene != scene:
                        return None
                    if (area not in screen.areas.values() or region not in area.regions.values()
                            or _capture_geometry(area, region) != geometry):
                        ai_editor._flash(tr('The viewport changed. Select the screenshot region again.'))
                    else:
                        with bpy.context.temp_override(window=window, area=area, region=region):
                            if not bridge_ui.capture_viewport_attachment(bpy.context, area, region, (x0, y0, x1, y1)):
                                ai_editor._flash(tr('Could not attach the viewport screenshot.'))
                except (ReferenceError, RuntimeError):
                    ai_editor._flash(tr('The viewport changed. Select the screenshot region again.'))
                return None

            # Let the viewport redraw after removing the selection overlay.
            bpy.app.timers.register(capture, first_interval=.15)
            return {'FINISHED'}
        return {'RUNNING_MODAL'}


def _capture_geometry(area, region):
    return (area.x, area.y, area.width, area.height, region.x, region.y, region.width, region.height)
