# SPDX-License-Identifier: GPL-3.0-or-later
"""Pick, inspect and locate issues on a walking route without changing geometry."""

from dataclasses import dataclass

import bpy
from bpy.app.handlers import persistent
from bpy_extras import view3d_utils
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from . import asset_selection, game_assets, route_probe
from .localization import tr

MAX_POINTS = 50
ISSUES_PER_PAGE = 8
KINDS = {
    'gap': 'Missing ground',
    'narrow': 'Too narrow',
    'slope': 'Too steep',
    'step': 'Step too high',
    'clearance': 'Low clearance',
}
COLORS = {
    'gap': (1, .38, .25, 1),
    'narrow': (1, .65, .19, 1),
    'slope': (1, .68, .27, 1),
    'step': (1, .45, .31, 1),
    'clearance': (1, .64, .22, 1),
}
PATH_COLOR = (.30, .78, 1, 1)
_reports = {}
_pickers = {}
_handler = None


class BR_PG_RouteSettings(bpy.types.PropertyGroup):
    width_m: bpy.props.FloatProperty(name='Character width (m)', default=.8, min=.2, max=5, precision=2)
    height_m: bpy.props.FloatProperty(name='Character height (m)', default=1.7, min=.3, max=8, precision=2)
    step_m: bpy.props.FloatProperty(name='Maximum step (m)', default=.25, min=.01, max=1.5, precision=2)
    slope_deg: bpy.props.FloatProperty(name='Maximum slope (°)', default=35, min=5, max=60, precision=0)
    show_parameters: bpy.props.BoolProperty(default=False, options={'SKIP_SAVE'})


@dataclass
class Review:
    points: tuple
    limits: dict
    result: route_probe.Result
    page: int = 0
    focus: int = -1
    visible: bool = True


def _key(context):
    return context.scene.as_pointer(), context.view_layer.name


def _limits(scene):
    settings = scene.blendrelay_route_settings
    return {name: getattr(settings, name) for name in ('width_m', 'height_m', 'step_m', 'slope_deg')}


def _viewport(context):
    area = game_assets.asset_viewport(context)
    region = next((r for r in area.regions if r.type == 'WINDOW'), None) if area else None
    return area, region


def _redraw(context):
    for area in context.screen.areas if context.screen else ():
        area.tag_redraw()


def _store_review(context, points):
    limits = _limits(context.scene)
    context.view_layer.update()
    review = Review(tuple(point.copy() for point in points), limits, route_probe.analyze(context, points, **limits))
    _reports[_key(context)] = review
    _redraw(context)
    return review


def _path_segments(points):
    return [point for start, end in zip(points, points[1:]) for point in (start, end)]


def _marker(point, radius):
    return [point + Vector(d) * radius for d in
            ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))]


def _draw_overlay():
    context = bpy.context
    if not context.window or not context.area or not context.scene:
        return
    picker = _pickers.get(context.window.as_pointer())
    if picker and picker._area == context.area and picker._scene == context.scene:
        points, issues, focus = picker._points, (), -1
    else:
        review = _reports.get(_key(context))
        if not review or not review.visible or picker:
            return
        points, issues, focus = review.points, review.result.issues, review.focus
    if not points:
        return
    units = context.scene.unit_settings
    scale = max(units.scale_length, 1e-6) if units.system != 'NONE' else 1.0
    radius = .13 / scale
    paths = {PATH_COLOR: _path_segments(points)}
    for point in points:
        paths[PATH_COLOR].extend(_marker(point, radius))
    for index, issue in enumerate(issues):
        color = (1, .95, .57, 1) if index == focus else COLORS[issue.kind]
        paths.setdefault(color, []).extend((issue.start, issue.end))
        paths[color].extend(_marker(issue.position, radius * (2.7 if index == focus else 1.6)))
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    depth = gpu.state.depth_test_get()
    gpu.state.depth_test_set('NONE')
    try:
        shader.bind()
        for color, vertices in paths.items():
            shader.uniform_float('color', color)
            batch_for_shader(shader, 'LINES', {'pos': vertices}).draw(shader)
    finally:
        gpu.state.depth_test_set(depth)


def _pick_point(context, area, region, event):
    with context.temp_override(area=area, region=region):
        view = context.region_data
        if not view:
            return None
        space = context.space_data
        coords = (event.mouse_x - region.x, event.mouse_y - region.y)
        origin = view3d_utils.region_2d_to_origin_3d(region, view, coords, clamp=space.clip_end)
        direction = view3d_utils.region_2d_to_vector_3d(region, view, coords)
        return route_probe.pick_surface(context, origin, direction, space.clip_end)


class BR_OT_CheckRoute(bpy.types.Operator):
    bl_idname = 'blendrelay.check_route'
    bl_label = 'Check Walkable Route'
    bl_description = 'Pick a route and inspect its ground, width, slope, step height and overhead clearance'

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and context.window is not None and _viewport(context)[1] is not None

    def _hint(self, message, **values):
        self._area.header_text_set(tr(message, **values))
        self._area.tag_redraw()

    def invoke(self, context, _event):
        self._window_id = context.window.as_pointer()
        if self._window_id in _pickers:
            return {'CANCELLED'}
        self._area, _ = _viewport(context)
        self._scene, self._screen = context.scene, context.screen
        self._points = []
        _pickers[self._window_id] = self
        self._hint('Click the route start · Esc cancels')
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def cancel(self, _context):
        if _pickers.get(getattr(self, '_window_id', None)) is self:
            _pickers.pop(self._window_id, None)
        try:
            if hasattr(self, '_area'):
                self._area.header_text_set(None)
                self._area.tag_redraw()
        except ReferenceError:
            pass

    def modal(self, context, event):
        if (_pickers.get(self._window_id) is not self or self._scene != context.scene
                or self._screen != context.screen or self._area not in tuple(context.screen.areas)
                or self._area.type != 'VIEW_3D' or context.mode != 'OBJECT'):
            self.cancel(context)
            return {'CANCELLED'}
        if event.value != 'PRESS':
            return {'PASS_THROUGH'}
        if event.type in {'ESC', 'RIGHTMOUSE'}:
            self.cancel(context)
            return {'CANCELLED'}
        if event.type in {'RET', 'NUMPAD_ENTER'}:
            if len(self._points) < 2:
                self._hint('Pick at least two points to check the route.')
                return {'RUNNING_MODAL'}
            region = next((r for r in self._area.regions if r.type == 'WINDOW'), None)
            self.cancel(context)
            if not region:
                return {'CANCELLED'}
            with context.temp_override(area=self._area, region=region):
                return _run(self, context, self._points)
        if event.type == 'BACK_SPACE':
            if self._points:
                self._points.pop()
            self._update_hint()
            return {'RUNNING_MODAL'}
        if event.type != 'LEFTMOUSE':
            return {'PASS_THROUGH'}
        hit = asset_selection.viewport_region(self._screen, event.mouse_x, event.mouse_y)
        if not hit or hit[0] != self._area:
            return {'RUNNING_MODAL'}
        if len(self._points) >= MAX_POINTS:
            self._hint('Point limit reached · Enter checks the route')
            return {'RUNNING_MODAL'}
        point = _pick_point(context, *hit, event)
        if point is None or (self._points and (point - self._points[-1]).xy.length < 1e-4):
            self._hint('Click a different visible surface on the route.')
            return {'RUNNING_MODAL'}
        self._points.append(point)
        self._update_hint()
        return {'RUNNING_MODAL'}

    def _update_hint(self):
        if self._points:
            self._hint('{count} points · Click to add · Enter checks · Backspace removes', count=len(self._points))
        else:
            self._hint('Click the route start · Esc cancels')


def _run(operator, context, points):
    try:
        review = _store_review(context, points)
    except (RuntimeError, ValueError) as error:
        operator.report({'WARNING'}, tr(str(error)))
        return {'CANCELLED'}
    count = len(review.result.issues)
    operator.report({'WARNING' if count else 'INFO'},
                    tr('Found {count} route issues', count=count) if count else tr('No route issues found in this check.'))
    return {'FINISHED'}


class BR_OT_RecheckRoute(bpy.types.Operator):
    bl_idname = 'blendrelay.recheck_route'
    bl_label = 'Recheck Route'
    bl_description = 'Inspect the same picked points against the current scene and character limits'

    def execute(self, context):
        review = _reports.get(_key(context))
        area, region = _viewport(context)
        if review and region:
            with context.temp_override(area=area, region=region):
                return _run(self, context, review.points)
        return {'CANCELLED'}


class BR_OT_RouteReportAction(bpy.types.Operator):
    bl_idname = 'blendrelay.route_report_action'
    bl_label = 'Route Report Action'
    bl_options = {'INTERNAL'}

    action: bpy.props.EnumProperty(items=[(name, name, '') for name in ('FOCUS', 'PREVIOUS', 'NEXT', 'SHOW')])
    issue: bpy.props.IntProperty(min=0, options={'SKIP_SAVE'})

    @classmethod
    def description(cls, _context, properties):
        return tr({
            'SHOW': 'Show or hide the markers in the viewport',
            'FOCUS': 'Focus the viewport on this issue',
            'PREVIOUS': 'Show the previous report page',
            'NEXT': 'Show the next report page',
        }[properties.action])

    def execute(self, context):
        review = _reports.get(_key(context))
        if review is None:
            return {'CANCELLED'}
        issues = review.result.issues
        if self.action == 'SHOW':
            review.visible = not review.visible
        elif self.action == 'PREVIOUS':
            review.page = max(0, review.page - 1)
        elif self.action == 'NEXT':
            review.page = min(max(0, (len(issues) - 1) // ISSUES_PER_PAGE), review.page + 1)
        else:
            area, region = _viewport(context)
            if self.issue >= len(issues) or not region:
                return {'CANCELLED'}
            with context.temp_override(area=area, region=region):
                view = context.region_data
                if view is None:
                    return {'CANCELLED'}
                view.view_location = issues[self.issue].position
                units = context.scene.unit_settings
                metres = max(units.scale_length, 1e-6) if units.system != 'NONE' else 1.0
                view.view_distance = max(2.5, review.limits['width_m'] * 3) / metres
                if view.view_perspective == 'CAMERA':
                    view.view_perspective = 'PERSP'
            review.focus, review.visible = self.issue, True
        _redraw(context)
        return {'FINISHED'}


def draw(layout, context):
    settings = context.scene.blendrelay_route_settings
    layout.operator(BR_OT_CheckRoute.bl_idname, icon='TRACKING_FORWARDS')
    layout.prop(settings, 'show_parameters', text=tr('Character Limits'), emboss=False,
                icon='TRIA_DOWN' if settings.show_parameters else 'TRIA_RIGHT')
    if settings.show_parameters:
        limits = layout.column(align=True)
        for prop in ('width_m', 'height_m', 'step_m', 'slope_deg'):
            limits.prop(settings, prop)
    review = _reports.get(_key(context))
    if not review:
        return
    report = layout.box()
    report.label(text=tr('Route length {distance:.1f} m · {samples} samples',
                         distance=review.result.length_m, samples=review.result.sample_count))
    changed = review.limits != _limits(context.scene)
    if changed:
        report.label(text=tr('Character limits changed. Recheck the route.'), icon='INFO')
    row = report.row(align=True)
    row.operator(BR_OT_RecheckRoute.bl_idname, icon='FILE_REFRESH')
    row.operator(BR_OT_RouteReportAction.bl_idname, text='',
                 icon='HIDE_OFF' if review.visible else 'HIDE_ON').action = 'SHOW'

    issues = review.result.issues
    if not issues:
        report.label(text=tr('No route issues found in this check.'), icon='CHECKMARK')
        return
    report.label(text=tr('{count} issues · Click to locate', count=len(issues)), icon='ERROR')
    start = review.page * ISSUES_PER_PAGE
    for index, issue in enumerate(issues[start:start + ISSUES_PER_PAGE], start):
        label = tr('{distance:.1f} m · {issue}', distance=issue.start_m, issue=tr(KINDS[issue.kind]))
        row = report.row()
        item = row.operator(BR_OT_RouteReportAction.bl_idname, text=label,
                            icon='ZOOM_SELECTED', depress=review.focus == index)
        item.action, item.issue = 'FOCUS', index
        if review.focus == index:
            report.label(text=tr('{start:.1f}–{end:.1f} m along route', start=issue.start_m, end=issue.end_m))
            measurement = {
                'slope': 'Measured slope {value:.1f}°',
                'step': 'Measured step or drop {value:.2f} m',
                'clearance': 'Measured clearance {value:.2f} m',
                'narrow': 'Sampled width along this line {value:.2f} m',
            }.get(issue.kind)
            if measurement and issue.value is not None:
                report.label(text=tr(measurement, value=issue.value))
    if len(issues) > ISSUES_PER_PAGE:
        pages = (len(issues) - 1) // ISSUES_PER_PAGE + 1
        row = report.row(align=True)
        prev = row.row()
        prev.enabled = review.page > 0
        prev.operator(BR_OT_RouteReportAction.bl_idname, text='', icon='TRIA_LEFT').action = 'PREVIOUS'
        row.label(text=f'{review.page + 1} / {pages}')
        nxt = row.row()
        nxt.enabled = review.page < pages - 1
        nxt.operator(BR_OT_RouteReportAction.bl_idname, text='', icon='TRIA_RIGHT').action = 'NEXT'


@persistent
def _clear_all(*_):
    for operator in tuple(_pickers.values()):
        operator.cancel(None)
    _reports.clear()


CLASSES = (BR_PG_RouteSettings, BR_OT_CheckRoute, BR_OT_RecheckRoute, BR_OT_RouteReportAction)


def register():
    global _handler
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.blendrelay_route_settings = bpy.props.PointerProperty(type=BR_PG_RouteSettings)
    _handler = bpy.types.SpaceView3D.draw_handler_add(_draw_overlay, (), 'WINDOW', 'POST_VIEW')
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        handlers.append(_clear_all)


def unregister():
    global _handler
    _clear_all()
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        handlers.remove(_clear_all)
    if _handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handler, 'WINDOW')
        _handler = None
    del bpy.types.Scene.blendrelay_route_settings
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
