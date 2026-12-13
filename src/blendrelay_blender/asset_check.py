# SPDX-License-Identifier: GPL-3.0-or-later
"""Inspect a game asset's hierarchy, foundation pivot and physical footing."""

from dataclasses import dataclass, field
import json
import re

import bpy
from mathutils import Vector

from . import game_assets as assets
from .localization import tr

STAIR = re.compile(r'石阶|门阶|台阶|踏步|阶梯|楼梯|\b(?:stairs?|steps?|staircase)\b', re.I)
NON_SUPPORT = re.compile(r'水面|水纹|水流|水花|浪花|白沫|水体|植被|草|松树|柳树|河柳|竹|'
                         r'\b(?:water|river|foam|grass|tree|foliage|leaves)\b', re.I)
UP = Vector((0, 0, 1))
DOWN = -UP
PIVOT_TOLERANCE_M = .01
SUPPORT_TOLERANCE_M = .03
FOOTING_MARK = 'blendrelay_stair_footing'
PROBE_DEPTH_M = 2.0


@dataclass
class Issue:
    target: str
    message: str
    detail: str = ''
    review: bool = False
    fix_stair: bool = False


@dataclass
class Report:
    root: str
    issues: list = field(default_factory=list)
    parts: int = 0
    stairs: int = 0
    pivot_offset_m: float | None = None
    organized: bool = True



@dataclass
class RoadReport:
    roads: tuple[str, ...]
    findings: tuple[str, ...]


_reports = {}


def _member_names(root):
    try:
        names = json.loads(root.get(assets.MEMBERS_KEY, '[]'))
    except (TypeError, ValueError):
        return ()
    return tuple(name for name in names if isinstance(name, str)) if isinstance(names, list) else ()


def family_plan(context, root, members):
    # The original reference part is stored first. A roof makes a useful
    # replacement when the user removed that part from the assembly.
    recorded = _member_names(root)
    by_name = {obj.name: obj for obj in members}
    seed = by_name.get(recorded[0]) if recorded else None
    if seed is None:
        seed = next((obj for obj in members if assets.part_name(obj.name)[1] == 'roof'), members[0])
    return assets.infer(context, seed, related=members)


def underside_samples(obj, depsgraph, metres_per_unit):
    evaluated = obj.evaluated_get(depsgraph)
    if not evaluated.data.polygons:
        return []
    matrix = evaluated.matrix_world
    inverse = matrix.inverted_safe()
    corners = [matrix @ Vector(corner) for corner in evaluated.bound_box]
    low = Vector(min(vertex[i] for vertex in corners) for i in range(3))
    high = Vector(max(vertex[i] for vertex in corners) for i in range(3))
    if min(high.x - low.x, high.y - low.y) < .001 / metres_per_unit:
        return []
    direction = (inverse.to_3x3() @ UP).normalized()
    points = []
    # Probe the real underside so unused corners of a rotated bounding box do not
    # count as missing support. Only the lowest footing band needs ground contact.
    for i in range(7):
        for j in range(7):
            x = low.x + (high.x - low.x) * (i + .5) / 7
            y = low.y + (high.y - low.y) * (j + .5) / 7
            origin = inverse @ Vector((x, y, low.z - .04 / metres_per_unit))
            hit, point, _, _ = evaluated.ray_cast(origin, direction)
            if hit:
                points.append(matrix @ point)
    if not points:
        return points
    bottom = min(point.z for point in points)
    return [point for point in points if (point.z - bottom) * metres_per_unit <= .05]


def supporting_meshes(obj, samples, depsgraph, metres_per_unit):
    low = Vector(min(point[i] for point in samples) for i in range(3))
    high = Vector(max(point[i] for point in samples) for i in range(3))
    low.z -= PROBE_DEPTH_M / metres_per_unit
    high.z += .18 / metres_per_unit
    supports = []
    for instance in depsgraph.object_instances:
        mesh = instance.object
        if (mesh.type != 'MESH' or mesh.original == obj or not mesh.data.polygons
                or assets.is_generated_helper(mesh.original) or NON_SUPPORT.search(mesh.name.replace('_', ' '))):
            continue
        matrix = instance.matrix_world.copy()
        corners = [matrix @ Vector(corner) for corner in mesh.bound_box]
        if any(max(vertex[i] for vertex in corners) < low[i] or
               min(vertex[i] for vertex in corners) > high[i] for i in range(3)):
            continue
        inverse = matrix.inverted_safe()
        down = inverse.to_3x3() @ DOWN
        if down.length_squared:
            supports.append((mesh, matrix, inverse, down.normalized(), down.length))
    return supports


def below(supports, point, metres_per_unit):
    # Omit the stair from the ray targets. A single scene ray would hit its underside
    # first and could skip a floor exactly flush with that surface.
    origin = point + UP * (.18 / metres_per_unit)
    reach = (PROBE_DEPTH_M + .18) / metres_per_unit
    nearest = None
    for mesh, matrix, inverse, down, scale in supports:
        hit, location, normal, _ = mesh.ray_cast(inverse @ origin, down, distance=reach * scale)
        if hit and (inverse.to_3x3().transposed() @ normal).normalized().z > .12:
            gap = max(0.0, (point.z - (matrix @ location).z) * metres_per_unit)
            nearest = min(nearest, gap) if nearest is not None else gap
    return nearest



def is_stair(obj):
    return not obj.get(FOOTING_MARK) and bool(STAIR.search(obj.name.replace('_', ' ')))


def check_stair(obj, depsgraph, metres_per_unit):
    samples = underside_samples(obj, depsgraph, metres_per_unit)
    if not samples:
        return Issue(obj.name, tr('Stair footing could not be sampled'), review=True)
    supports = supporting_meshes(obj, samples, depsgraph, metres_per_unit)
    gaps = [below(supports, point, metres_per_unit) for point in samples]
    bad = sum(gap is None or gap > SUPPORT_TOLERANCE_M for gap in gaps)
    if not bad:
        return None
    missing = gaps.count(None)
    distance = [gap for gap in gaps if gap is not None]
    detail = tr('{bad}/{total} footing samples exceed {limit} cm',
                bad=bad, total=len(samples), limit=round(SUPPORT_TOLERANCE_M * 100))
    if missing:
        detail += ' · ' + tr('{count} rays found no support within {depth} m', count=missing, depth=f'{PROBE_DEPTH_M:g}')
    elif distance:
        detail += ' · ' + tr('largest gap {gap} cm', gap=round(max(distance) * 100, 1))
    message = 'Stair footing is floating' if bad == len(samples) else 'Stair footing is partly unsupported'
    return Issue(obj.name, tr(message), detail, fix_stair=True)


def _metres(scene):
    units = scene.unit_settings
    return max(units.scale_length, 1e-6) if units.system != 'NONE' else 1.0


def _check_stairs(context, record, stairs):
    depsgraph = context.evaluated_depsgraph_get()
    units = _metres(context.scene)
    record.stairs = len(stairs)
    for obj in sorted(stairs, key=lambda stair: stair.name):
        if issue := check_stair(obj, depsgraph, units):
            record.issues.append(issue)


def inspect(context, root):
    context.view_layer.update()
    scene = context.scene
    units = _metres(scene)
    members = [obj for obj in root.children_recursive if obj.type == 'MESH' and not assets.is_generated_helper(obj)]
    record = Report(root.name, parts=len(members))
    if not members:
        record.issues.append(Issue(root.name, tr('The asset has no mesh parts')))
    member_set = set(members)
    reported = set()
    stairs = {obj for obj in members if is_stair(obj)}

    # The original roster gives stronger evidence than nearby geometry. A
    # separately approved part which was later unparented can still be identified.
    for name in _member_names(root):
        if obj := scene.objects.get(name):
            if obj not in member_set:
                record.issues.append(Issue(name, tr('Recorded part is outside the asset hierarchy')))
                reported.add(obj)
                if is_stair(obj):
                    stairs.add(obj)

    if members:
        plan = family_plan(context, root, members)
        for candidate in plan.members:
            obj = candidate.object
            if obj not in member_set and obj not in reported:
                record.issues.append(Issue(obj.name, tr('Matching part is outside the asset hierarchy')))
                reported.add(obj)
                if is_stair(obj):
                    stairs.add(obj)
        for candidate, reason in plan.review:
            obj = candidate.object
            if obj not in member_set and obj not in reported:
                record.issues.append(Issue(obj.name, tr('Confirm whether this nearby part belongs'), tr(reason), review=True))
                if is_stair(obj):
                    stairs.add(obj)

    foundation = assets.find_foundation(root, members)
    if foundation is None:
        record.issues.append(Issue(root.name, tr('Foundation is unclear; the pivot was not verified'), review=True))
    else:
        expected = assets.foundation_center(foundation, root.matrix_world)
        offset = root.matrix_world.translation - expected
        record.pivot_offset_m = offset.length * units
        if record.pivot_offset_m > PIVOT_TOLERANCE_M:
            record.issues.append(Issue(
                root.name, tr('Asset pivot is offset from the foundation centre'),
                tr('{offset} cm from the bottom centre of {foundation}',
                   offset=round(record.pivot_offset_m * 100, 1), foundation=foundation.object.name),
            ))

    _check_stairs(context, record, stairs)
    return record


def inspect_loose(context, seed):
    """Check a mesh and its confirmed neighbors without creating an asset root."""
    context.view_layer.update()
    record = Report(seed.name, parts=1, organized=False)
    family, role = assets.part_name(seed.name)
    matches = []
    if family and role and assets.eligible(seed) and not assets.OUTSIDE.search(seed.name):
        plan = assets.infer(context, seed)
        matches = [part.object for part in plan.members if part.object != seed]
        if matches:
            record.parts += len(matches)
            record.issues.append(Issue(seed.name, tr('Matching parts are still separate objects'), review=True))
        for candidate, reason in plan.review:
            record.issues.append(Issue(candidate.object.name, tr('Confirm whether this nearby part belongs'),
                                       tr(reason), review=True))
    if not seed.data.polygons:
        record.issues.append(Issue(seed.name, tr('This mesh has no faces to inspect'), review=True))
    elif not matches and assets.mesh_can_recenter(seed):
        evaluated = seed.evaluated_get(context.evaluated_depsgraph_get())
        center = sum((Vector(corner) for corner in evaluated.bound_box), Vector((0, 0, 0))) / 8
        record.pivot_offset_m = (seed.matrix_world.to_3x3() @ center).length * _metres(context.scene)
        if record.pivot_offset_m > PIVOT_TOLERANCE_M:
            record.issues.append(Issue(seed.name, tr('Model origin is offset from the mesh centre')))
    _check_stairs(context, record, {obj for obj in (seed, *matches) if is_stair(obj)})
    return record


def draw_report(layout, report):
    layout.label(text=report.root, icon='OUTLINER_OB_EMPTY' if report.organized else 'OBJECT_DATA')
    layout.label(text=tr('{parts} mesh parts · {stairs} stairs checked', parts=report.parts, stairs=report.stairs))
    if report.pivot_offset_m is not None:
        offset_label = 'Foundation pivot offset: {offset} cm' if report.organized else 'Model origin offset: {offset} cm'
        layout.label(text=tr(offset_label, offset=round(report.pivot_offset_m * 100, 1)),
                     icon='CHECKMARK' if report.pivot_offset_m <= PIVOT_TOLERANCE_M else 'ERROR')
    if not report.issues:
        layout.label(text=tr('No issues found in these checks.'), icon='CHECKMARK')
        return
    layout.label(text=tr('Click a result to select and frame it.'))
    for issue in report.issues:
        box = layout.box()
        button = box.operator('blendrelay.locate_asset_issue', text=issue.target,
                              icon='QUESTION' if issue.review else 'ERROR')
        button.target = issue.target
        box.label(text=issue.message)
        if issue.fix_stair:
            row = box.row()
            row.operator_context = 'INVOKE_DEFAULT'
            row.operator('blendrelay.ground_asset', text=tr('Preview Stair Repair'),
                         icon='SNAP_FACE').target = issue.target
        for line in issue.detail.split(' · '):
            if line:
                box.label(text=line)


def draw_latest(layout, context):
    from . import asset_road
    report = _reports.get(context.scene.as_pointer())
    if isinstance(report, Report):
        draw_report(layout.box(), report)
    elif isinstance(report, RoadReport):
        box = layout.box()
        box.label(text=tr('Road Seam Inspection'), icon='VIEWZOOM')
        for name in report.roads:
            box.label(text=name, icon='OBJECT_DATA')
        for line in report.findings:
            box.label(text=line)
        row = box.row()
        row.enabled = set(report.roads) == {obj.name for obj in asset_road.selected_roads(context)}
        row.operator_context = 'INVOKE_DEFAULT'
        row.operator('blendrelay.repair_road_seam', icon='SNAP_FACE')


def refresh_after_stair_fix(context):
    report = _reports.get(context.scene.as_pointer())
    if isinstance(report, Report) and (root := context.view_layer.objects.get(report.root)):
        if report.organized:
            refresh_report(context, [root])
        else:
            _reports[context.scene.as_pointer()] = inspect_loose(context, root)


def refresh_after_road_fix(context):
    from . import asset_road
    key = context.scene.as_pointer()
    report = _reports.get(key)
    if isinstance(report, RoadReport):
        roads = tuple(obj.name for obj in asset_road.selected_roads(context))
        if set(roads) == set(report.roads):
            _reports[key] = RoadReport(roads, tuple(asset_road.inspect_selection(context)))
            for area in context.screen.areas if context.screen else ():
                area.tag_redraw()


def refresh_report(context, roots):
    scene_key = context.scene.as_pointer()
    report = _reports.get(scene_key)
    if isinstance(report, Report) and report.organized:
        root = next((obj for obj in roots if obj.name == report.root), None)
        if root:
            _reports[scene_key] = inspect(context, root)
            if context.area:
                context.area.tag_redraw()


class BR_OT_CheckGameAsset(bpy.types.Operator):
    bl_idname = 'blendrelay.check_game_asset'
    bl_label = 'Check Game Asset'
    bl_description = 'Check the selected model, asset parts or the seam between two road sections'

    @classmethod
    def poll(cls, context):
        from . import asset_road, asset_selection
        if context.mode != 'OBJECT':
            cls.poll_message_set(tr('Switch to Object Mode to use asset tools.'))
            return False
        seed = asset_selection.selection_seed(context)
        if len(asset_road.selected_roads(context)) == 2 or (seed and (assets.asset_root(seed) or seed.type == 'MESH')):
            return True
        cls.poll_message_set(tr('Select a mesh, an organized asset, or two road sections to inspect.'))
        return False

    def execute(self, context):
        from . import asset_road, asset_selection
        roads = asset_road.selected_roads(context)
        if len(roads) == 2:
            report = RoadReport(tuple(obj.name for obj in roads), tuple(asset_road.inspect_selection(context)))
            message = tr('Checked the selected road seam. See the report below.')
        else:
            seed = asset_selection.selection_seed(context)
            root = assets.asset_root(seed)
            if root:
                report = inspect(context, root)
            elif seed and seed.type == 'MESH' and seed.data:
                report = inspect_loose(context, seed)
            else:
                assets.tool_report(self, context, tr('Select a mesh, an organized asset, or two road sections to inspect.'),
                                   'WARNING')
                return {'CANCELLED'}
            message = tr('Asset check complete · {count} findings', count=len(report.issues))
        _reports[context.scene.as_pointer()] = report
        assets.tool_report(self, context, message)
        return {'FINISHED'}


class BR_OT_LocateAssetIssue(bpy.types.Operator):
    bl_idname = 'blendrelay.locate_asset_issue'
    bl_label = 'Locate Asset Issue'
    bl_description = 'Select the reported object and frame it in the 3D viewport'

    target: bpy.props.StringProperty(options={'SKIP_SAVE', 'HIDDEN'})

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and assets.asset_viewport(context) is not None

    def execute(self, context):
        obj = context.view_layer.objects.get(self.target)
        area = assets.asset_viewport(context)
        region = next((r for r in area.regions if r.type == 'WINDOW'), None) if area else None
        if (not obj or not region or obj.hide_select
                or not obj.visible_get(view_layer=context.view_layer, viewport=area.spaces.active)):
            assets.tool_report(self, context,
                               tr('The reported object is hidden or no longer in this view. Run the check again.'),
                               'WARNING')
            return {'CANCELLED'}
        with context.temp_override(area=area, region=region):
            if obj not in bpy.context.selectable_objects:
                assets.tool_report(self, context, tr('The reported object is not selectable in this viewport.'), 'WARNING')
                return {'CANCELLED'}
            assets.select_object(bpy.context, obj)
            bpy.ops.view3d.view_selected(use_all_regions=False)
        area.tag_redraw()
        return {'FINISHED'}


@bpy.app.handlers.persistent
def clear_reports(*_):
    _reports.clear()


CLASSES = (BR_OT_CheckGameAsset, BR_OT_LocateAssetIssue)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.app.handlers.load_pre.append(clear_reports)
    bpy.app.handlers.undo_post.append(clear_reports)
    bpy.app.handlers.redo_post.append(clear_reports)


def unregister():
    bpy.app.handlers.redo_post.remove(clear_reports)
    bpy.app.handlers.undo_post.remove(clear_reports)
    bpy.app.handlers.load_pre.remove(clear_reports)
    clear_reports()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
