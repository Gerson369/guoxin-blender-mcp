# SPDX-License-Identifier: GPL-3.0-or-later
"""Keep inspectable results from the latest grounding preview without editing models."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import count
from time import monotonic

import bpy
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from . import asset_placement, game_assets
from .localization import tr

_PAGE_SIZE = 6
_MARKER_LIFETIME = 8.0
_EMPTY_FILTER = [('ALL', 'All Issues', '')]
_reports = {}
_markers = {}
_tokens = count(1)
_handler = None

_HINTS = {
    'No ground within sampling range': 'Select the model and pick its intended ground surface.',
    'No dependable ground was found under the selected asset.': 'Select the model and pick its intended ground surface.',
    'Multiple possible ground surfaces': 'Select the model and pick its intended ground surface.',
    'Steep terrain': 'Inspect the support at this point before lowering the model.',
    'Ground varies across this part': 'Inspect the support at this point before lowering the model.',
    'Only part of this footing is supported. Review the contact points.': 'Inspect the support at this point before lowering the model.',
    'Fixed scene feature needs a dedicated check.': 'Check the joint and support of this feature on its own.',
    'This may be an attached part. Organize the whole asset before grounding.': 'Select and organize the whole asset first.',
    'Unmatched tree crown': 'Check which trunk and crown belong together.',
    'Unrecognized tree stem': 'Check which trunk and crown belong together.',
    'Part ownership is uncertain': 'Check which parts belong to this model.',
}


@dataclass(frozen=True)
class Issue:
    object_name: str
    reason: str
    point: tuple[float, float, float] | None = None
    label: str = ''
    detail: str = ''
    preserved: bool = False


@dataclass(frozen=True)
class _Entry:
    issue: Issue
    uid: int
    local_point: Vector | None


@dataclass
class _Report:
    entries: tuple
    filters: dict
    enum_items: list
    moved: int
    supported: int
    protected: int
    token: int
    reason: str = 'ALL'
    page: int = 1


def _key(context):
    return context.scene.session_uid, context.view_layer.name


def _report(context):
    return _reports.get(_key(context)) if context and context.scene and context.view_layer else None


def _redraw(context):
    if context.screen:
        for area in context.screen.areas:
            area.tag_redraw()


def publish(context, issues, *, moved, supported, protected):
    """Record the latest outcome for this scene and view layer."""
    entries, by_reason = [], defaultdict(list)
    preserved, review = [], []
    for issue in issues:
        obj = context.scene.objects.get(issue.object_name)
        point = obj.matrix_world.inverted_safe() @ Vector(issue.point) if obj and issue.point is not None else None
        index = len(entries)
        entries.append(_Entry(issue, obj.session_uid if obj else 0, point))
        by_reason[issue.reason].append(index)
        (preserved if issue.preserved else review).append(index)
    filters = {'ALL': tuple(range(len(entries)))}
    choices = [('ALL', 'All Issues', '')]
    for key, name, indices in (('REVIEW', 'Needs Review', review), ('PRESERVED', 'Kept in Place', preserved)):
        if indices:
            filters[key] = tuple(indices)
            choices.append((key, name, ''))
    for index, (reason, members) in enumerate(sorted(by_reason.items(), key=lambda item: -len(item[1]))):
        key = f'REASON_{index}'
        filters[key] = tuple(members)
        choices.append((key, f'{tr(reason)} ({len(members)})', ''))
    key = _key(context)
    initial = 'REVIEW' if review else 'ALL'
    _reports[key] = _Report(tuple(entries), filters, choices, moved, supported, protected,
                            next(_tokens), initial)
    _markers.pop(key, None)
    _redraw(context)


def _items(_self, context):
    report = _report(context)
    return report.enum_items if report else _EMPTY_FILTER


def _filter_changed(self, context):
    if (report := _report(context)) and report.token == self.token:
        report.reason, report.page = self.reason, 1
        self.page = 1


def _page_changed(self, context):
    if (report := _report(context)) and report.token == self.token:
        pages = max(1, (len(report.filters[report.reason]) + _PAGE_SIZE - 1) // _PAGE_SIZE)
        report.page = min(self.page, pages)
        if self.page != report.page:
            self.page = report.page


class BR_OT_ShowGroundReview(bpy.types.Operator):
    bl_idname = 'blendrelay.show_ground_review'
    bl_label = 'Grounding Report'
    bl_description = 'Review grounding results and locate the work that still needs a decision'
    bl_options = {'INTERNAL'}

    token: bpy.props.IntProperty(options={'SKIP_SAVE', 'HIDDEN'})
    reason: bpy.props.EnumProperty(items=_items, update=_filter_changed, options={'SKIP_SAVE'})
    page: bpy.props.IntProperty(default=1, min=1, update=_page_changed, options={'SKIP_SAVE'})

    def invoke(self, context, _event):
        report = _report(context)
        if not report:
            return {'CANCELLED'}
        page = report.page
        self.token = report.token
        self.reason = report.reason
        self.page = page
        return context.window_manager.invoke_popup(self, width=485)

    def draw(self, context):
        layout = self.layout
        report = _report(context)
        if not report or report.token != self.token:
            layout.label(text=tr('Run Smart Grounding to refresh the report.'))
            return
        layout.label(text=tr('Grounding Report'), icon='INFO')
        layout.label(text=tr('Grounded {moved} · Already supported {supported} · Kept in place {protected}',
                             moved=report.moved, supported=report.supported, protected=report.protected))
        if not report.entries:
            layout.label(text=tr('No issues found in these checks.'), icon='CHECKMARK')
            return
        layout.prop(self, 'reason', text=tr('Show'))
        indices = report.filters[self.reason]
        layout.label(text=tr('{count} issues · Click to locate', count=len(indices)))
        start = (report.page - 1) * _PAGE_SIZE
        for index in indices[start:start + _PAGE_SIZE]:
            issue = report.entries[index].issue
            box = layout.box()
            action = box.operator('blendrelay.locate_ground_issue', text=issue.label or issue.object_name,
                                  icon='ZOOM_SELECTED')
            action.index, action.token = index, report.token
            box.label(text=tr(issue.reason), icon='LOCKED' if issue.preserved else 'INFO')
            if detail := issue.detail or _HINTS.get(issue.reason):
                box.label(text=tr(detail))
        if len(indices) > _PAGE_SIZE:
            pages = (len(indices) + _PAGE_SIZE - 1) // _PAGE_SIZE
            layout.prop(self, 'page', text=tr('Page of {pages}', pages=pages))

    def execute(self, _context):
        return {'FINISHED'}


class BR_OT_LocateGroundIssue(bpy.types.Operator):
    bl_idname = 'blendrelay.locate_ground_issue'
    bl_label = 'Locate Grounding Issue'
    bl_description = 'Frame this model or the recorded grounding point'
    bl_options = {'INTERNAL'}

    token: bpy.props.IntProperty(options={'SKIP_SAVE', 'HIDDEN'})
    index: bpy.props.IntProperty(min=0, options={'SKIP_SAVE', 'HIDDEN'})

    def execute(self, context):
        report = _report(context)
        area = game_assets.asset_viewport(context)
        region = next((candidate for candidate in area.regions if candidate.type == 'WINDOW'), None) if area else None
        if not report or report.token != self.token or self.index >= len(report.entries) or not region:
            self.report({'INFO'}, tr('Run Smart Grounding to refresh the report.'))
            return {'CANCELLED'}
        entry = report.entries[self.index]
        obj = context.scene.objects.get(entry.issue.object_name)
        if not obj or obj.session_uid != entry.uid:
            obj = next((obj for obj in context.scene.objects if obj.session_uid == entry.uid), None)
        if not obj or context.mode != 'OBJECT':
            self.report({'INFO'}, tr('The reported object is hidden or no longer in this view. Run the check again.'))
            return {'CANCELLED'}
        space = area.spaces.active
        layer = context.view_layer
        visible = layer.objects.get(obj.name) == obj and obj.visible_get(view_layer=layer, viewport=space)
        with context.temp_override(area=area, region=region):
            view = context.region_data
            if not view:
                return {'CANCELLED'}
            units = asset_placement.metres_per_unit(context.scene)
            if entry.local_point is not None:
                # One scatter mesh can cover the whole map. Focus only its reported part.
                point = obj.matrix_world @ entry.local_point
                view.view_location = point
                view.view_distance = max(3.0 / units, space.clip_start * 12)
                if view.view_perspective == 'CAMERA':
                    view.view_perspective = 'PERSP'
                _mark(context, area, point, .2 / units)
            elif visible and not obj.hide_select:
                game_assets.select_object(context, obj)
                bpy.ops.view3d.view_selected(use_all_regions=False)
            else:
                view.view_location = obj.matrix_world @ (sum((Vector(v) for v in obj.bound_box), Vector()) / 8
                                                        if obj.type == 'MESH' else Vector())
                view.view_distance = max(1.5 / units, obj.dimensions.length * 1.5)
                if view.view_perspective == 'CAMERA':
                    view.view_perspective = 'PERSP'
        area.tag_redraw()
        return {'FINISHED'}


def _mark(context, area, point, radius):
    key = _key(context)
    stop = monotonic() + _MARKER_LIFETIME
    _markers[key] = (area.as_pointer(), point, radius, stop)

    def expire():
        if key in _markers and _markers[key][-1] == stop:
            _markers.pop(key)
            for window in bpy.context.window_manager.windows:
                for item in window.screen.areas:
                    if item.type == 'VIEW_3D':
                        item.tag_redraw()
        return None

    bpy.app.timers.register(expire, first_interval=_MARKER_LIFETIME)


def _draw_marker():
    context = bpy.context
    if not (context.scene and context.area and context.view_layer):
        return
    marker = _markers.get(_key(context))
    if not marker:
        return
    area_id, point, radius, stop = marker
    if area_id != context.area.as_pointer() or monotonic() >= stop:
        return
    coords = [point + radius * Vector(axis) for axis in
              ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))]
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    depth = gpu.state.depth_test_get()
    gpu.state.depth_test_set('NONE')
    try:
        shader.bind()
        shader.uniform_float('color', (1.0, .68, .18, 1.0))
        batch_for_shader(shader, 'LINES', {'pos': coords}).draw(shader)
    finally:
        gpu.state.depth_test_set(depth)


def draw(layout, context):
    if report := _report(context):
        row = layout.row()
        row.operator_context = 'INVOKE_DEFAULT'
        row.operator(BR_OT_ShowGroundReview.bl_idname,
                     text=tr('Grounding Report · {count} to review', count=len(report.filters.get('REVIEW', ()))),
                     icon='VIEWZOOM')


@bpy.app.handlers.persistent
def clear_reports(*_):
    _markers.clear()
    _reports.clear()


_CLASSES = (BR_OT_ShowGroundReview, BR_OT_LocateGroundIssue)


def register():
    global _handler
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        handlers.append(clear_reports)
    _handler = bpy.types.SpaceView3D.draw_handler_add(_draw_marker, (), 'WINDOW', 'POST_VIEW')


def unregister():
    global _handler
    if _handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handler, 'WINDOW')
        _handler = None
    for handlers in (bpy.app.handlers.redo_post, bpy.app.handlers.undo_post, bpy.app.handlers.load_pre):
        handlers.remove(clear_reports)
    clear_reports()
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
