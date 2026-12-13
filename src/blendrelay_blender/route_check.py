# SPDX-License-Identifier: GPL-3.0-or-later
"""Inspect a walking route and preview a local repair before applying it."""

from dataclasses import dataclass

import bpy
from bpy.app.handlers import persistent
from bpy_extras import view3d_utils
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from . import asset_selection, game_assets, road_detour_surface, route_auto, route_detour, route_obstacle, route_probe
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
DETOUR_COLOR = (.35, .96, .58, 1)
_reports = {}
_pickers = {}
_handler = None
_hint_handler = None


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
    road: str = ''
    road_material: int | None = None
    detour: route_detour.Detour | None = None
    strip: road_detour_surface.StripPlan | None = None
    detour_note: str = ''
    applied: bool = False
    used_existing_road: bool = False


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


def _active_picker(context):
    if not context.window:
        return None
    picker = _pickers.get(context.window.as_pointer())
    if picker and picker._screen == context.screen and picker._scene == context.scene:
        return picker
    return None


def _draw_picker_hint():
    context = bpy.context
    picker = _active_picker(context)
    if not picker or context.area != picker._area or not context.region:
        return
    from . import ai_editor, viewport_hud
    area, region = context.area, context.region
    scale = ai_editor._ui_scale()
    canvas = ai_editor._canvas_width(area, region)
    available = canvas - 28 * scale
    if available < 130 * scale or region.height < 120 * scale:
        return None
    size = 13 * scale
    label = ai_editor._fit(picker._message, available - 22 * scale, size)
    width = ai_editor._measure(label, size) + 26 * scale
    height = 34 * scale
    top = min((region.y + region.height, *(item.y for item in area.regions
               if item.type in {'HEADER', 'TOOL_HEADER'} and item.height > 1
               and item.y > region.y + region.height / 2)))
    x, y = (canvas - width) / 2, top - region.y - height - 16 * scale
    viewport_hud._draw_rounded_box(x, y, width, height, 8 * scale, (0.055, 0.10, 0.16, .96),
                                  border_color=PATH_COLOR)
    viewport_hud._draw_text_centered(label, x, y, width, height, size=size)


def _road_in_report(context, review):
    if not review.road:
        return road_detour_surface.recognize(context, review.points)
    source = context.view_layer.objects.get(review.road)
    if source is None:
        return None
    return road_detour_surface.recognize(context, review.points, source=source,
                                         material_index=review.road_material)


def _store_review(context, points, road_name='', road_material=None):
    limits = _limits(context.scene)
    context.view_layer.update()
    review = Review(tuple(point.copy() for point in points), limits, route_probe.analyze(context, points, **limits),
                    road=road_name, road_material=road_material)
    road = _road_in_report(context, review)
    if road_name and not road:
        raise ValueError('The selected pavement changed. Pick the road again.')
    if road:
        review.road = road.name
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
        detour, strip = None, None
    else:
        review = _reports.get(_key(context))
        if not review or not review.visible or picker:
            return
        points, issues, focus = review.points, review.result.issues, review.focus
        detour, strip = review.detour, review.strip
    if not points:
        return
    units = context.scene.unit_settings
    scale = max(units.scale_length, 1e-6) if units.system != 'NONE' else 1.0
    radius = .13 / scale
    paths = {PATH_COLOR: _path_segments(points)}
    if detour is not None:
        paths[DETOUR_COLOR] = _path_segments(detour.bypass)
        if strip is not None:
            paths[DETOUR_COLOR].extend(strip.preview_lines)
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


def _pick_pavement(context, area, region, event, source=None, material_index=None):
    with context.temp_override(area=area, region=region):
        view = context.region_data
        if not view:
            return None
        space = context.space_data
        coords = (event.mouse_x - region.x, event.mouse_y - region.y)
        origin = view3d_utils.region_2d_to_origin_3d(region, view, coords, clamp=space.clip_end)
        direction = view3d_utils.region_2d_to_vector_3d(region, view, coords)
        return road_detour_surface.pick(context, origin, direction, space.clip_end, source=source,
                                        material_index=material_index)


class BR_OT_CheckRoute(bpy.types.Operator):
    bl_idname = 'blendrelay.check_route'
    bl_label = 'Check Walkable Route'
    bl_description = 'Find a blocked crossing on the selected road or fence, or pick two points to check the route'

    @classmethod
    def poll(cls, context):
        if context.mode != 'OBJECT':
            cls.poll_message_set(tr('Switch to Object Mode to check a road.'))
            return False
        if not context.window or _viewport(context)[1] is None:
            cls.poll_message_set(tr('Open a 3D viewport to check a road.'))
            return False
        return True

    def _hint(self, message, **values):
        self._message = tr(message, **values)
        for area in self._screen.areas:
            area.tag_redraw()

    def _auto_check(self, context):
        area, region = _viewport(context)
        if region is not None:
            with context.temp_override(area=area, region=region):
                try:
                    points = route_auto.seed(context, _limits(context.scene))
                except (ReferenceError, RuntimeError, ValueError):
                    points = None
                if points:
                    return _run(self, context, points)
        return None

    def execute(self, context):
        result = self._auto_check(context)
        if result is not None:
            return result
        if bpy.app.background:
            self.report({'INFO'}, tr('Pick the start and end to check this road.'))
            return {'CANCELLED'}
        return self._start_picker(context)

    def invoke(self, context, _event):
        return self.execute(context)

    def _start_picker(self, context):
        from . import viewport_hud
        area, region = _viewport(context)
        if region is None:
            self.report({'WARNING'}, tr('Open a 3D viewport to check a road.'))
            return {'CANCELLED'}
        self._window_id = context.window.as_pointer()
        previous = _pickers.get(self._window_id)
        if previous is not None:
            previous.cancel(context)
        self._area = area
        self._scene, self._screen = context.scene, context.screen
        self._points = []
        self._road_name, self._road_material = '', None
        _pickers[self._window_id] = self
        self._update_hint()
        viewport_hud.clear_prompt_focus()
        try:
            # Keep the launching sidebar interactive. Only the actual pick and
            # geometry check override context to the target 3D viewport.
            context.window_manager.modal_handler_add(self)
        except (ReferenceError, RuntimeError, ValueError):
            self.cancel(context)
            self.report({'WARNING'}, tr('Could not start road picking. Open a 3D viewport and try again.'))
            return {'CANCELLED'}
        return {'RUNNING_MODAL'}

    def cancel(self, _context):
        if _pickers.get(getattr(self, '_window_id', None)) is self:
            _pickers.pop(self._window_id, None)
            try:
                for area in self._screen.areas:
                    area.tag_redraw()
            except ReferenceError:
                pass

    def finish(self, operator, context):
        if len(self._points) < 2:
            self._hint('Pick at least two points to check the route.')
            return None
        region = next((r for r in self._area.regions if r.type == 'WINDOW'), None)
        if region is None:
            return {'CANCELLED'}
        with context.temp_override(area=self._area, region=region):
            result = self._run_check(operator, context)
        if result == {'FINISHED'}:
            self.cancel(context)
        return result

    def _run_check(self, operator, context):
        source = context.view_layer.objects.get(self._road_name)
        if source is None:
            self._hint('The selected pavement changed. Pick the road again.')
            return {'CANCELLED'}
        road = road_detour_surface.recognize(context, self._points, source=source,
                                             material_index=self._road_material)
        if road is None:
            self._hint('The selected pavement changed. Pick the road again.')
            return {'CANCELLED'}
        limits = _limits(context.scene)
        try:
            stations = route_probe._stations(self._points, road.metres, limits['width_m'])
        except ValueError as error:
            self._hint(str(error))
            return {'CANCELLED'}
        # On a branched road, a straight A–B chord can cut across a yard or
        # another lane. Check the actual clicked span, and ask for bend points
        # if the chord spends more than a short seam-width off that pavement.
        last_on_road = 0.
        for station in stations:
            if road.contains(station.point):
                last_on_road = station.distance_m
            elif station.distance_m - last_on_road > .40:
                self._hint('The line leaves this road. Remove the last point and add a point at the bend.')
                return {'CANCELLED'}
        return _run(operator, context, self._points, self._road_name, self._road_material)

    def modal(self, context, event):
        if (_active_picker(context) is not self or self._area not in tuple(context.screen.areas)
                or self._area.type != 'VIEW_3D' or context.mode != 'OBJECT'):
            self.cancel(context)
            return {'CANCELLED'}
        if event.value != 'PRESS':
            return {'PASS_THROUGH'}
        if event.type == 'ESC':
            self.cancel(context)
            return {'CANCELLED'}
        if event.type in {'RET', 'NUMPAD_ENTER'}:
            status = self.finish(self, context)
            return {'FINISHED'} if status == {'FINISHED'} else {'RUNNING_MODAL'}
        if event.type == 'BACK_SPACE':
            if self._points:
                self._points.pop()
            if not self._points:
                self._road_name, self._road_material = '', None
            self._update_hint()
            return {'RUNNING_MODAL'}
        if event.type not in {'LEFTMOUSE', 'RIGHTMOUSE'}:
            return {'PASS_THROUGH'}
        hit = asset_selection.viewport_region(self._screen, event.mouse_x, event.mouse_y)
        if not hit or hit[0] != self._area:
            return {'PASS_THROUGH'}
        if event.type == 'RIGHTMOUSE':
            self.cancel(context)
            return {'CANCELLED'}
        if len(self._points) >= MAX_POINTS:
            self._hint('Point limit reached · Enter checks the route')
            return {'RUNNING_MODAL'}
        source = context.view_layer.objects.get(self._road_name) if self._road_name else None
        pavement = _pick_pavement(context, *hit, event, source=source, material_index=self._road_material)
        if pavement is None:
            self._hint('Click on the same road surface as point A.' if self._road_name
                       else 'Click on the road surface itself.')
            return {'RUNNING_MODAL'}
        if self._road_name and (pavement.source.name != self._road_name
                                or pavement.material_index != self._road_material):
            self._hint('Click on the same road surface as point A.')
            return {'RUNNING_MODAL'}
        point = pavement.point
        if self._points and (point - self._points[-1]).xy.length < 1e-4:
            self._hint('Click a different visible surface on the route.')
            return {'RUNNING_MODAL'}
        self._road_name, self._road_material = pavement.source.name, pavement.material_index
        self._points.append(point)
        self._update_hint()
        return {'RUNNING_MODAL'}

    def _update_hint(self):
        if len(self._points) >= 2:
            self._hint('{count} points · Click to add · Enter checks · Backspace removes', count=len(self._points))
        elif self._points:
            self._hint('A selected · Click point B on the same road')
        else:
            self._hint('Road check started · Click point A on the road in the 3D viewport')


class BR_OT_RoutePickAction(bpy.types.Operator):
    bl_idname = 'blendrelay.route_pick_action'
    bl_label = 'Check This Road Section'
    bl_options = {'INTERNAL'}

    cancel_picking: bpy.props.BoolProperty(default=False, options={'SKIP_SAVE'})

    def execute(self, context):
        picker = _active_picker(context)
        if picker is None:
            return {'CANCELLED'}
        if self.cancel_picking:
            picker.cancel(context)
            return {'FINISHED'}
        return picker.finish(self, context) or {'CANCELLED'}


def _run(operator, context, points, road_name='', road_material=None):
    try:
        review = _store_review(context, points, road_name, road_material)
    except (RuntimeError, ValueError) as error:
        game_assets.tool_report(operator, context, tr(str(error)), 'WARNING')
        return {'CANCELLED'}
    count = len(review.result.issues)
    if any(issue.obstacle for issue in review.result.issues):
        _preview_detour(context, review)
    message = (tr('Detour preview ready') if review.detour is not None else
               tr('Found {count} route issues', count=count) if count else tr('No route issues found in this check.'))
    game_assets.tool_report(operator, context, message, 'WARNING' if count and review.detour is None else 'INFO')
    return {'FINISHED'}


def _preview_detour(context, review):
    review.detour, review.strip = None, None
    review.detour_note = ''
    try:
        context.view_layer.update()
        road = _road_in_report(context, review)
        if not road:
            raise ValueError('No existing road could be identified at the route ends.')
        review.road = road.name
        detour = route_detour.plan(context, review.points, review.result, road_names=(road.name,),
                                  road_contains=road.contains, target=_obstacle_issue(review), **review.limits)
        if detour is None:
            raise ValueError('No nearby detour meets the character limits.')
        limits = dict(review.limits, width_m=detour.width_m)
        if not road_detour_surface.fits_existing(road, detour.bypass, detour.width_m):
            review.strip = road_detour_surface.prepare(context, road, detour.bypass, **limits)
        review.detour = detour
        review.visible = True
    except (ReferenceError, RuntimeError, ValueError) as error:
        review.detour_note = str(error)
    _redraw(context)
    return review.detour is not None


def _route_action_context(operator, context, *, recheck=False):
    if context.mode != 'OBJECT':
        game_assets.tool_report(operator, context, tr('Switch to Object Mode to check a road.'), 'WARNING')
        return None
    area, region = _viewport(context)
    if not region:
        game_assets.tool_report(operator, context, tr('Open a 3D viewport to check a road.'), 'WARNING')
        return None
    review = _reports.get(_key(context))
    if review is None:
        game_assets.tool_report(operator, context, tr('Pick the start and end to check this road.'), 'WARNING')
        return None
    if not recheck and review.limits != _limits(context.scene):
        game_assets.tool_report(operator, context, tr('Character limits changed. Recheck the route.'), 'WARNING')
        return None
    return review, area, region


class BR_OT_PreviewRoadDetour(bpy.types.Operator):
    bl_idname = 'blendrelay.preview_road_detour'
    bl_label = 'Preview Automatic Road Detour'
    bl_description = 'Find a walkable bend around the blockage and show the replacement road segment'

    def execute(self, context):
        inputs = _route_action_context(self, context)
        if inputs is None:
            return {'CANCELLED'}
        review, area, region = inputs
        with context.temp_override(area=area, region=region):
            success = _preview_detour(context, review)
        game_assets.tool_report(self, context, tr('Detour preview ready' if success else review.detour_note),
                                'INFO' if success else 'WARNING')
        return {'FINISHED'} if success else {'CANCELLED'}


class BR_OT_ApplyRoadDetour(bpy.types.Operator):
    bl_idname = 'blendrelay.apply_road_detour'
    bl_label = 'Apply Road Detour'
    bl_description = 'Build the shown bend as an editable road segment using the existing road material. Undo is available'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        inputs = _route_action_context(self, context)
        if inputs is None:
            return {'CANCELLED'}
        review, area, region = inputs
        if review.detour is None:
            game_assets.tool_report(self, context, tr('Recheck the route before applying this detour.'), 'WARNING')
            return {'CANCELLED'}
        with context.temp_override(area=area, region=region):
            try:
                updated = _apply_detour(context, review)
            except (ReferenceError, RuntimeError, ValueError) as error:
                game_assets.tool_report(self, context, tr(str(error)), 'WARNING')
                return {'CANCELLED'}
        _reports[_key(context)] = updated
        _redraw(context)
        game_assets.tool_report(self, context, tr('Detour saved on the existing road.' if updated.used_existing_road
                                                  else 'Road detour built and checked.'))
        return {'FINISHED'}


def _apply_detour(context, review):
    context.view_layer.update()
    detour = review.detour
    road = _road_in_report(context, review)
    changed = 'The road or ground changed. Recheck and preview the detour again.'
    if road is None or road.name != review.road:
        raise ValueError(changed)
    original = route_probe.analyze(context, review.points, **review.limits)
    target = detour.issue
    # A clear bypass alone is not enough. The obstruction must still be
    # present where the preview was requested, within one sample interval.
    if not any(issue.kind == target.kind and issue.obstacle == target.obstacle
               and abs(issue.start_m - target.start_m) <= .28 and abs(issue.end_m - target.end_m) <= .28
               for issue in original.issues):
        review.result, review.page, review.focus = original, 0, -1
        review.detour, review.strip, review.detour_note = None, None, ''
        _redraw(context)
        raise ValueError('The route issue changed. Recheck the route.')
    limits = dict(review.limits, width_m=detour.width_m)
    if route_probe.analyze(context, detour.bypass, **limits).issues:
        raise ValueError(changed)
    units = route_probe._Probe(context).scale
    if review.strip is None:
        if not road_detour_surface.fits_existing(road, detour.bypass, detour.width_m):
            raise ValueError(changed)
        patch = None
    else:
        strip = road_detour_surface.prepare(context, road, detour.bypass, **limits)
        if len(strip.vertices) != len(review.strip.vertices) or any(
            (Vector(a) - Vector(b)).length * units > .015
            for a, b in zip(strip.vertices, review.strip.vertices)
        ):
            raise ValueError(changed)
        patch = road_detour_surface.apply(context, strip) if strip.off_road else None
    try:
        context.view_layer.update()
        if route_probe.analyze(context, detour.bypass, **review.limits).issues:
            raise ValueError('The created road did not pass the walking check.')
        result = route_probe.analyze(context, detour.points, **review.limits)
    except (ReferenceError, RuntimeError, ValueError):
        if patch is not None:
            mesh = patch.data
            bpy.data.objects.remove(patch, do_unlink=True)
            if not mesh.users:
                bpy.data.meshes.remove(mesh)
        raise
    if patch is None:
        _save_route_guide(context, detour.points, road.name, units)
    return Review(detour.points, review.limits, result, road=road.name, road_material=review.road_material, applied=True,
                  used_existing_road=patch is None)


def _save_route_guide(context, points, road_name, scale):
    if not context.scene.is_editable:
        raise ValueError('The scene must be editable to apply a route repair.')
    lift = Vector((0, 0, .035 / scale))
    for obj in context.scene.objects:
        if (obj.type != 'CURVE' or not obj.get('blendrelay_road_route_guide')
                or obj.get('blendrelay_source_road') != road_name or len(obj.data.splines) != 1):
            continue
        line = obj.data.splines[0]
        if (len(line.points) == len(points) and all(
            (obj.matrix_world @ point.co.to_3d() - expected - lift).length * scale <= .01
            for point, expected in zip(line.points, points)
        )):
            return obj
    name = tr('Checked road detour')
    curve = bpy.data.curves.new(name, 'CURVE')
    guide = None
    try:
        curve.dimensions = '3D'
        line = curve.splines.new('POLY')
        line.points.add(len(points) - 1)
        origin = points[0]
        for vertex, point in zip(line.points, points):
            offset = point - origin
            vertex.co = (*offset, 1.0)
        guide = bpy.data.objects.new(name, curve)
        guide.location = origin + lift
        guide.hide_render = True
        guide.show_in_front = True
        guide.color = DETOUR_COLOR
        guide['blendrelay_road_route_guide'] = True
        guide['blendrelay_source_road'] = road_name
        context.scene.collection.objects.link(guide)
    except Exception:
        if guide is not None:
            bpy.data.objects.remove(guide, do_unlink=True)
        bpy.data.curves.remove(curve)
        raise
    return guide


def _obstacle_issue(review):
    issues = review.result.issues
    if 0 <= review.focus < len(issues) and issues[review.focus].obstacle:
        return issues[review.focus]
    candidates = {issue.obstacle: issue for issue in reversed(issues) if issue.obstacle}
    return next(iter(candidates.values())) if len(candidates) == 1 else None


class BR_OT_AdjustRouteObstacle(bpy.types.Operator):
    bl_idname = 'blendrelay.adjust_route_obstacle'
    bl_label = 'Move Route Obstacle'
    bl_description = 'Move the identified asset as a whole to a safe nearby position and recheck the original route. Undo is available'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        inputs = _route_action_context(self, context)
        if inputs is None:
            return {'CANCELLED'}
        review, area, region = inputs
        issue = _obstacle_issue(review)
        if issue is None:
            game_assets.tool_report(self, context, tr('Choose a blocked location before moving an obstacle.'), 'WARNING')
            return {'CANCELLED'}
        with context.temp_override(area=area, region=region):
            try:
                moved = route_obstacle.relocate(context, review.points, issue, review.limits)
            except (ReferenceError, RuntimeError, ValueError) as error:
                game_assets.tool_report(self, context, tr(str(error)), 'WARNING')
                return {'CANCELLED'}
        _reports[_key(context)] = Review(review.points, review.limits, moved.result, road=review.road,
                                         road_material=review.road_material)
        _redraw(context)
        game_assets.tool_report(self, context, tr('Moved {name} by {distance:.2f} m and rechecked the original route.',
                                                 name=moved.name, distance=moved.distance_m))
        return {'FINISHED'}


class BR_OT_RecheckRoute(bpy.types.Operator):
    bl_idname = 'blendrelay.recheck_route'
    bl_label = 'Recheck Route'
    bl_description = 'Inspect the same picked points against the current scene and character limits'

    def execute(self, context):
        inputs = _route_action_context(self, context, recheck=True)
        if inputs is None:
            return {'CANCELLED'}
        review, area, region = inputs
        with context.temp_override(area=area, region=region):
            return _run(self, context, review.points, review.road, review.road_material)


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
            if (review.detour and issues[self.issue].obstacle
                    and issues[self.issue] != review.detour.issue):
                review.detour, review.strip = None, None
        _redraw(context)
        return {'FINISHED'}


def draw(layout, context):
    settings = context.scene.blendrelay_route_settings
    picker = _active_picker(context)
    launch = layout.row()
    launch.operator_context = 'INVOKE_DEFAULT'
    launch.operator(BR_OT_CheckRoute.bl_idname, icon='TRACKING_FORWARDS',
                    text=tr('Restart Road Picking' if picker else 'Check Walkable Route'))
    if picker:
        status = layout.box()
        status.label(text=tr('Picking road points · {count} selected', count=len(picker._points)),
                     icon='RESTRICT_SELECT_OFF')
        status.label(text=tr('Pick A and B in the 3D viewport.'))
        if picker._road_name:
            status.label(text=picker._road_name, icon='MESH_GRID')
        actions = status.row(align=True)
        actions.operator_context = 'EXEC_DEFAULT'
        check = actions.row(align=True)
        check.enabled = len(picker._points) >= 2
        check.operator(BR_OT_RoutePickAction.bl_idname, icon='CHECKMARK')
        actions.operator(BR_OT_RoutePickAction.bl_idname, text=tr('Cancel Road Picking'),
                         icon='X').cancel_picking = True
        return
    if context.mode != 'OBJECT' or _viewport(context)[1] is None:
        layout.label(text=tr('Switch to Object Mode to check a road.' if context.mode != 'OBJECT'
                             else 'Open a 3D viewport to check a road.'), icon='INFO')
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
    if review.road:
        report.label(text=tr('Recognized road: {name}', name=review.road), icon='MESH_GRID')
    if review.applied:
        report.label(text=tr('Detour saved on the existing road.' if review.used_existing_road
                             else 'Road detour built and checked.'), icon='CHECKMARK')
    row = report.row(align=True)
    row.operator(BR_OT_RecheckRoute.bl_idname, icon='FILE_REFRESH')
    row.operator(BR_OT_RouteReportAction.bl_idname, text='',
                 icon='HIDE_OFF' if review.visible else 'HIDE_ON').action = 'SHOW'

    issues = review.result.issues
    if review.detour is not None:
        action = report.column(align=True)
        action.enabled = not changed
        action.label(text=tr('Green preview · Road around the blockage'), icon='TRACKING_FORWARDS')
        action.operator(BR_OT_ApplyRoadDetour.bl_idname, icon='CHECKMARK')
    elif any(issue.kind in {'narrow', 'clearance'} for issue in issues):
        if review.detour_note:
            report.label(text=tr(review.detour_note), icon='INFO')
        action = report.row()
        action.enabled = not changed
        action.operator(BR_OT_PreviewRoadDetour.bl_idname, icon='TRACKING_FORWARDS')
    if any(issue.obstacle for issue in issues):
        blocker = _obstacle_issue(review)
        if blocker is None:
            report.label(text=tr('Choose a blocked location before moving an obstacle.'), icon='INFO')
        action = report.row()
        action.enabled = not changed and blocker is not None
        action.operator(BR_OT_AdjustRouteObstacle.bl_idname, icon='TRANSFORM_MOVE')
    if not issues:
        report.label(text=tr('No route issues found in this check.'), icon='CHECKMARK')
        return
    report.label(text=tr('{count} issues · Click to locate', count=len(issues)), icon='ERROR')
    start = review.page * ISSUES_PER_PAGE
    for index, issue in enumerate(issues[start:start + ISSUES_PER_PAGE], start):
        description = tr('Blocked by {name}', name=issue.obstacle) if issue.obstacle else tr(KINDS[issue.kind])
        label = tr('{distance:.1f} m · {issue}', distance=issue.start_m, issue=description)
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


CLASSES = (BR_PG_RouteSettings, BR_OT_CheckRoute, BR_OT_RoutePickAction, BR_OT_PreviewRoadDetour,
           BR_OT_ApplyRoadDetour, BR_OT_AdjustRouteObstacle, BR_OT_RecheckRoute, BR_OT_RouteReportAction)


def register():
    global _handler, _hint_handler
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.blendrelay_route_settings = bpy.props.PointerProperty(type=BR_PG_RouteSettings)
    _handler = bpy.types.SpaceView3D.draw_handler_add(_draw_overlay, (), 'WINDOW', 'POST_VIEW')
    _hint_handler = bpy.types.SpaceView3D.draw_handler_add(_draw_picker_hint, (), 'WINDOW', 'POST_PIXEL')
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        handlers.append(_clear_all)


def unregister():
    global _handler, _hint_handler
    _clear_all()
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        handlers.remove(_clear_all)
    if _handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handler, 'WINDOW')
        _handler = None
    if _hint_handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_hint_handler, 'WINDOW')
        _hint_handler = None
    del bpy.types.Scene.blendrelay_route_settings
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
