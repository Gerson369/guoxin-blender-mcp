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
PROBE_DEPTH_M = 2.0


@dataclass
class Issue:
    target: str
    message: str
    detail: str = ''
    review: bool = False


@dataclass
class Report:
    root: str
    issues: list = field(default_factory=list)
    parts: int = 0
    stairs: int = 0
    pivot_offset_m: float | None = None


_reports = {}


def family_plan(context, root, members):
    # The original reference part is stored first. A roof makes a useful
    # replacement when the user removed that part from the assembly.
    recorded = json.loads(root.get(assets.MEMBERS_KEY, '[]'))
    by_name = {obj.name: obj for obj in members}
    seed = by_name.get(recorded[0]) if recorded else None
    if seed is None:
        seed = next((obj for obj in members if assets.part_name(obj.name)[1] == 'roof'), members[0])
    return assets.infer(context, seed, related=members)


def find_foundation(root, members):
    source = root.get('blendrelay_asset_pivot_source', '')
    named = next((obj for obj in members if obj.name == source), None)
    if named:
        return assets.part(named)
    possible = [assets.part(obj) for obj in members if assets.part_name(obj.name)[1] == 'foundation']
    return possible[0] if len(possible) == 1 else None


def underside_samples(obj, depsgraph, metres_per_unit):
    evaluated = obj.evaluated_get(depsgraph)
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
        if (mesh.type != 'MESH' or mesh.original == obj
                or NON_SUPPORT.search(mesh.name.replace('_', ' '))):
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
    return Issue(obj.name, tr(message), detail)


def inspect(context, root):
    context.view_layer.update()
    scene = context.scene
    units = max(scene.unit_settings.scale_length, 1e-6) if scene.unit_settings.system != 'NONE' else 1.0
    members = [obj for obj in root.children_recursive if obj.type == 'MESH']
    record = Report(root.name, parts=len(members))
    if not members:
        record.issues.append(Issue(root.name, tr('The asset has no mesh parts')))
    member_set = set(members)
    reported = set()
    stairs = {obj for obj in members if STAIR.search(obj.name.replace('_', ' '))}

    # The original roster gives stronger evidence than nearby geometry. A
    # separately approved part which was later unparented can still be identified.
    for name in json.loads(root.get(assets.MEMBERS_KEY, '[]')):
        if obj := scene.objects.get(name):
            if obj not in member_set:
                record.issues.append(Issue(name, tr('Recorded part is outside the asset hierarchy')))
                reported.add(obj)
                if STAIR.search(obj.name.replace('_', ' ')):
                    stairs.add(obj)

    if members:
        plan = family_plan(context, root, members)
        for candidate in plan.members:
            obj = candidate.object
            if obj not in member_set and obj not in reported:
                record.issues.append(Issue(obj.name, tr('Matching part is outside the asset hierarchy')))
                reported.add(obj)
                if STAIR.search(obj.name.replace('_', ' ')):
                    stairs.add(obj)
        for candidate, reason in plan.review:
            obj = candidate.object
            if obj not in member_set and obj not in reported:
                record.issues.append(Issue(obj.name, tr('Confirm whether this nearby part belongs'), tr(reason), review=True))
                if STAIR.search(obj.name.replace('_', ' ')):
                    stairs.add(obj)

    foundation = find_foundation(root, members)
    if foundation is None:
        record.issues.append(Issue(root.name, tr('Foundation is unclear; the pivot was not verified'), review=True))
    else:
        reference = root.get('blendrelay_asset_pivot_in_foundation')
        if reference is not None:
            expected = foundation.object.matrix_world @ Vector(reference)
        else:
            # Older roots predate the stored reference. Measure in the asset's
            # orientation so rotating the whole assembly does not move its test point.
            inverse = root.matrix_world.inverted_safe()
            corners = [inverse @ foundation.object.matrix_world @ Vector(corner)
                       for corner in foundation.object.bound_box]
            low = Vector(min(vertex[i] for vertex in corners) for i in range(3))
            high = Vector(max(vertex[i] for vertex in corners) for i in range(3))
            center = Vector(((low.x + high.x) * .5, (low.y + high.y) * .5, low.z))
            expected = root.matrix_world @ center
        offset = root.matrix_world.translation - expected
        record.pivot_offset_m = offset.length * units
        if record.pivot_offset_m > PIVOT_TOLERANCE_M:
            record.issues.append(Issue(
                root.name, tr('Asset pivot is offset from the foundation centre'),
                tr('{offset} cm from the bottom centre of {foundation}',
                   offset=round(record.pivot_offset_m * 100, 1), foundation=foundation.object.name),
            ))

    depsgraph = context.evaluated_depsgraph_get()
    record.stairs = len(stairs)
    for obj in sorted(stairs, key=lambda stair: stair.name):
        issue = check_stair(obj, depsgraph, units)
        if issue:
            record.issues.append(issue)
    return record


def draw_report(layout, report):
    layout.label(text=report.root, icon='OUTLINER_OB_EMPTY')
    layout.label(text=tr('{parts} mesh parts · {stairs} stairs checked', parts=report.parts, stairs=report.stairs))
    if report.pivot_offset_m is not None:
        layout.label(text=tr('Foundation pivot offset: {offset} cm', offset=round(report.pivot_offset_m * 100, 1)),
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
        for line in issue.detail.split(' · '):
            if line:
                box.label(text=line)


def draw_latest(layout, context):
    if report := _reports.get(context.scene.as_pointer()):
        draw_report(layout.box(), report)


class BR_OT_CheckGameAsset(bpy.types.Operator):
    bl_idname = 'blendrelay.check_game_asset'
    bl_label = 'Check Game Asset'
    bl_description = 'Check for missing hierarchy parts, floating stairs and a misplaced foundation pivot'

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and bool(assets.asset_root(context.active_object))

    def execute(self, context):
        root = assets.asset_root(context.active_object)
        _reports[context.scene.as_pointer()] = inspect(context, root)
        if context.area:
            context.area.tag_redraw()
        return {'FINISHED'}


class BR_OT_LocateAssetIssue(bpy.types.Operator):
    bl_idname = 'blendrelay.locate_asset_issue'
    bl_label = 'Locate Asset Issue'
    bl_description = 'Select the reported object and frame it in the 3D viewport'

    target: bpy.props.StringProperty(options={'SKIP_SAVE', 'HIDDEN'})

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and bool(context.area and context.area.type == 'VIEW_3D')

    def execute(self, context):
        obj = context.view_layer.objects.get(self.target)
        region = next((r for r in context.area.regions if r.type == 'WINDOW'), None)
        if not obj or not region or not obj.visible_get(view_layer=context.view_layer):
            self.report({'WARNING'}, tr('The reported object is hidden or no longer in this view. Run the check again.'))
            return {'CANCELLED'}
        assets.select_object(context, obj)
        with context.temp_override(region=region):
            bpy.ops.view3d.view_selected(use_all_regions=False)
        context.area.tag_redraw()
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
