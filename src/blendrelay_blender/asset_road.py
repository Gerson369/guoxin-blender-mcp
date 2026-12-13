# SPDX-License-Identifier: GPL-3.0-or-later
"""Inspect and patch the matching open ends of two selected road surfaces."""

from dataclasses import dataclass, field
import re

import bpy
from bpy.app.handlers import persistent
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector
from mathutils.kdtree import KDTree

from . import game_assets
from .asset_placement import metres_per_unit
from .localization import tr


ROAD_NAME = re.compile(r'路|官道|村巷|小径|坡道|桥面|搭接板|栈道|\b(?:road|path|trail|bridge|junction)\b', re.I)
NOT_ROAD = re.compile(r'水路|地形|备份|路灯|路标|路牌|路桩|路障|栏杆|篱笆|围栏|'
                      r'\b(?:terrain|backup|water|lamps?|signs?|bollards?|fences?|railings?)\b', re.I)
REVIEW_NAME = re.compile(r'桥|栈道|分叉|岔路|路口|交叉|\b(?:bridge|junction|crossroad)\b', re.I)
PATCH_MARK = 'blendrelay_road_seam_patch'
# World-space distances in metres, converted using the current scene scale.
SEARCH = .60
MAX_GAP = .35
MAX_STEP = .10
MAX_GRADE = .50
COINCIDENT = .003
MAX_EDGES = 16_000

_preview = None


@dataclass
class Edge:
    ids: tuple[int, int]
    points: tuple[Vector, Vector]
    direction: Vector
    outward: Vector
    material: int


@dataclass
class Match:
    a: Edge
    b: Edge
    b_ids: tuple[int, int]
    b_points: tuple[Vector, Vector]
    distances: tuple[float, float]
    heights: tuple[float, float]

    @property
    def cost(self):
        return sum(self.distances)


@dataclass
class RoadPlan:
    names: tuple[str, str]
    reason: str
    matches: list[Match] = field(default_factory=list)
    gap: float | None = None
    height: float | None = None

    @property
    def can_apply(self):
        return self.reason == 'Matching road boundaries found. Preview the patch before applying.'

    def findings(self):
        lines = [tr(self.reason)]
        if self.gap is not None:
            lines.append(tr('Seam gap: {gap:.1f} cm · Height difference: {height:.1f} cm',
                            gap=self.gap * 100, height=self.height * 100))
        return lines


def road_surface(obj):
    if (obj.type != 'MESH' or not obj.data.polygons or NOT_ROAD.search(obj.name)
            or game_assets.is_generated_helper(obj)):
        return False
    return bool(ROAD_NAME.search(obj.name))


def selected_roads(context):
    selected = tuple(getattr(context, 'selected_objects', ()) or ())
    if context.mode != 'OBJECT' or len(selected) != 2 or any(
        not road_surface(obj) or obj.get(PATCH_MARK) or obj.get('blendrelay_road_detour')
        for obj in selected
    ):
        return ()
    active = context.view_layer.objects.active
    return tuple(sorted(selected, key=lambda obj: (obj != active, obj.name)))


def edges(obj):
    mesh = obj.data
    world = [obj.matrix_world @ v.co for v in mesh.vertices]
    uses = {}
    for polygon in mesh.polygons:
        ids = tuple(polygon.vertices)
        for a, b in zip(ids, (*ids[1:], ids[0])):
            key = tuple(sorted((a, b)))
            if key in uses:
                uses[key] = None
            else:
                uses[key] = (a, b, polygon.index)
    result = []
    for use in uses.values():
        if use is None:
            continue
        a, b, face = use
        polygon = mesh.polygons[face]
        points = tuple(world[index] for index in polygon.vertices)
        normal = (points[1] - points[0]).cross(points[-1] - points[0])
        if normal.length_squared < 1e-12 or abs(normal.normalized().z) < .55:
            continue
        offset = (world[b] - world[a]).xy
        if offset.length_squared < 1e-10:
            continue
        direction = offset.normalized()
        outward = Vector((direction.y, -direction.x))
        midpoint = (world[a] + world[b]) * .5
        if outward.dot((sum(points, Vector()) / len(points) - midpoint).xy) > 0:
            outward.negate()
        result.append(Edge((a, b), (world[a], world[b]), direction, outward, polygon.material_index))
    return result


def match_edges(a, b, metres):
    alignment = a.direction.dot(b.direction)
    if abs(alignment) < .94 or a.outward.dot(b.outward) > -.85:
        return None
    ids = b.ids if alignment > 0 else b.ids[::-1]
    points = b.points if alignment > 0 else b.points[::-1]
    offsets = tuple(end - start for start, end in zip(a.points, points))
    distances = tuple(offset.xy.length * metres for offset in offsets)
    if max(distances) > SEARCH:
        return None
    for offset in offsets:
        # Only bridge a gap. Matching cross sections within each other's
        # interior are overlapping surfaces that require different treatment.
        outward = a.outward.dot(offset.xy) * metres
        backward = -b.outward.dot(offset.xy) * metres
        lateral = abs(a.direction.dot(offset.xy)) * metres
        if min(outward, backward) < -.01 or lateral > max(.04, outward * .45):
            return None
    heights = tuple(abs(offset.z) * metres for offset in offsets)
    return Match(a, b, ids, points, distances, heights)


def matching_edges(left, right, metres):
    tree = KDTree(len(right))
    for index, edge in enumerate(right):
        mid = (edge.points[0] + edge.points[1]) * .5
        tree.insert((mid.x, mid.y, 0), index)
    tree.balance()
    matches = []
    ambiguous = False
    for edge in left:
        mid = (edge.points[0] + edge.points[1]) * .5
        candidates = [match for _, index, _ in tree.find_range((mid.x, mid.y, 0), SEARCH / metres)
                      if (match := match_edges(edge, right[index], metres)) is not None]
        candidates.sort(key=lambda match: match.cost)
        if len(candidates) > 1 and candidates[1].cost - candidates[0].cost < .02:
            ambiguous = True
        if candidates:
            matches.append(candidates[0])
    return matches, ambiguous


def single_boundary(left, right, matches):
    # An equal number of adjacent edges on both roads must map one to one.
    # A leftover continuation indicates a partial seam or mismatched subdivision.
    targets = {}
    reverse = {}
    for match in matches:
        for a, b in zip(match.a.ids, match.b_ids):
            if a in targets and targets[a] != b or b in reverse and reverse[b] != a:
                return False
            targets[a] = b
            reverse[b] = a
    for boundary, paired in ((left, [m.a for m in matches]), (right, [m.b for m in matches])):
        keys = {edge.ids for edge in paired}
        if len(keys) != len(paired):
            return False
        incident = {}
        for edge in boundary:
            for v in edge.ids:
                incident.setdefault(v, []).append(edge)
        seen = set()
        todo = [paired[0]]
        while todo:
            edge = todo.pop()
            if edge.ids in seen:
                continue
            if edge.ids not in keys:
                return False
            seen.add(edge.ids)
            for v in edge.ids:
                todo.extend(other for other in incident[v]
                            if edge.outward.dot(other.outward) >= .94 and other.ids not in seen)
        if seen != keys:
            return False
    return True


def touches_other_road(context, roads, matches, metres):
    # A third surface under the proposed strip is a junction or a patch that
    # was already added. Checking surface hits avoids broad collection guesses.
    points = []
    for match in matches:
        a, b = match.a.points, match.b_points
        mids = tuple(p.lerp(q, .5) for p, q in zip(a, b))
        points.extend((*mids, mids[0].lerp(mids[1], .5)))
    depsgraph = context.evaluated_depsgraph_get()
    for candidate in context.visible_objects:
        if candidate in roads or candidate.type != 'MESH' or not (
            candidate.get(PATCH_MARK) or candidate.get('blendrelay_road_detour') or road_surface(candidate)
        ):
            continue
        obj = candidate.evaluated_get(depsgraph)
        corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
        low_x, high_x = min(c.x for c in corners), max(c.x for c in corners)
        low_y, high_y = min(c.y for c in corners), max(c.y for c in corners)
        inverse = obj.matrix_world.inverted_safe()
        direction = inverse.to_3x3() @ Vector((0, 0, -1))
        for point in points:
            if not (low_x <= point.x <= high_x and low_y <= point.y <= high_y):
                continue
            origin = inverse @ (point + Vector((0, 0, .20 / metres)))
            hit, local, *_ = obj.ray_cast(origin, direction, distance=.40 * direction.length / metres)
            if hit and abs((obj.matrix_world @ local).z - point.z) * metres <= .20:
                return 'This seam already has a patch.' if candidate.get(PATCH_MARK) else (
                    'Another road meets this seam. Review the junction manually.')
    return ''


def analyze(context, roads):
    names = tuple(obj.name for obj in roads)
    caution = any(REVIEW_NAME.search(name) for name in names)
    unsupported = ('Review this bridge or junction manually.' if caution
                   else 'Use two plain road surfaces with open edges for automatic patching.')
    if any(obj.modifiers or obj.data.shape_keys or len(obj.data.edges) > MAX_EDGES for obj in roads):
        return RoadPlan(names, unsupported)
    metres = metres_per_unit(context.scene)
    left, right = (edges(obj) for obj in roads)
    if not left or not right:
        return RoadPlan(names, unsupported)
    matches, ambiguous = matching_edges(left, right, metres)
    road_plan = RoadPlan(names, 'No matching open road boundaries were found nearby.', matches)
    if caution:
        road_plan.reason = 'Review this bridge or junction manually.'
    if not matches:
        return road_plan
    gap = max(max(match.distances) for match in matches)
    height = max(max(match.heights) for match in matches)
    road_plan.gap, road_plan.height = gap, height
    if caution:
        return road_plan
    if ambiguous or not single_boundary(left, right, matches):
        road_plan.reason = 'The seam has unmatched edges or multiple possible joins. Review the highlights.'
    elif gap <= COINCIDENT and height <= COINCIDENT:
        road_plan.reason = 'The selected road boundaries already touch.'
    elif gap > MAX_GAP:
        road_plan.reason = 'The road gap is too wide for an automatic patch.'
    elif height > MAX_STEP or any(
        rise > max(COINCIDENT, distance * MAX_GRADE) for match in matches
        for rise, distance in zip(match.heights, match.distances)
    ):
        road_plan.reason = 'The height difference would make the patch too steep. Review it manually.'
    else:
        road_plan.reason = (touches_other_road(context, roads, matches, metres)
                            or 'Matching road boundaries found. Preview the patch before applying.')
    return road_plan


def inspect_selection(context):
    roads = selected_roads(context)
    return analyze(context, roads).findings() if roads else []


def boundary_signature(plan):
    return tuple((m.a.ids, m.b_ids, *(tuple(point) for point in (*m.a.points, *m.b_points))) for m in plan.matches)


def apply_patch(context, roads, plan):
    """Create one separate seam surface and leave the original roads untouched."""
    vertices = []
    faces = []
    indices = {}
    materials = []
    tolerance = COINCIDENT / metres_per_unit(context.scene)
    for match in plan.matches:
        ordered = [(road, index, point) for road, ids, points in (
            (0, match.a.ids, match.a.points), (1, match.b_ids[::-1], match.b_points[::-1]),
        ) for index, point in zip(ids, points)]
        if ((ordered[1][2] - ordered[0][2]).cross(ordered[-1][2] - ordered[0][2])).z < 0:
            ordered.reverse()
        face = []
        for road, index, point in ordered:
            key = (road, index)
            if road == 1:
                counterpart = match.a.ids[match.b_ids.index(index)]
                a_point = match.a.points[match.a.ids.index(counterpart)]
                if (a_point - point).length < tolerance:
                    key = (0, counterpart)
                    point = a_point
            if key not in indices:
                indices[key] = len(vertices)
                vertices.append(point)
            face.append(indices[key])
        face = tuple(dict.fromkeys(face))
        if len(face) >= 3:
            faces.append(face)
            materials.append(match.a.material)
    if not faces:
        raise ValueError('The selected road boundaries already touch.')

    name = tr('Road seam patch')
    mesh = bpy.data.meshes.new(name)
    patch = None
    try:
        origin = sum(vertices, Vector()) / len(vertices)
        mesh.from_pydata([p - origin for p in vertices], [], faces)
        for slot in roads[0].material_slots:
            mesh.materials.append(slot.material)
        for face, index in zip(mesh.polygons, materials):
            if index < len(mesh.materials):
                face.material_index = index
        mesh.update()
        patch = bpy.data.objects.new(name, mesh)
        patch[PATCH_MARK] = True
        patch.location = origin
        selected_collections = roads[0].users_collection
        collection = next((item for item in selected_collections if item.is_editable), context.scene.collection)
        collection.objects.link(patch)
    except Exception:
        if patch is not None:
            bpy.data.objects.remove(patch, do_unlink=True)
        bpy.data.meshes.remove(mesh)
        raise
    return patch


@persistent
def stop_preview(*_):
    global _preview
    if _preview is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_preview, 'WINDOW')
        _preview = None


def preview_lines(roads, plan):
    if plan.matches:
        return [tuple(point) for match in plan.matches for edge in (
            match.a.points, match.b_points, (match.a.points[0], match.b_points[0]),
            (match.a.points[1], match.b_points[1]),
        ) for point in edge]
    lines = []
    for obj in roads:
        bounds = game_assets.part(obj)
        corners = [tuple(bounds.high[i] if bit & (1 << i) else bounds.low[i] for i in range(3))
                   for bit in range(8)]
        lines.extend(corners[index] for edge in game_assets.OUTLINE_EDGES for index in edge)
    return lines


def draw_preview(area_id, scene_id, lines, approved):
    context = bpy.context
    if not context.area or context.area.as_pointer() != area_id or context.scene.as_pointer() != scene_id:
        return
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    depth = gpu.state.depth_test_get()
    gpu.state.depth_test_set('NONE')
    try:
        shader.bind()
        shader.uniform_float('color', (.42, .94, .66, 1) if approved else (1, .64, .18, 1))
        batch_for_shader(shader, 'LINES', {'pos': lines}).draw(shader)
    finally:
        gpu.state.depth_test_set(depth)


class BR_OT_RepairRoadSeam(bpy.types.Operator):
    bl_idname = 'blendrelay.repair_road_seam'
    bl_label = 'Repair Road Seam'
    bl_description = 'Preview a reversible patch between two selected road surfaces'
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        if context.mode != 'OBJECT':
            cls.poll_message_set(tr('Switch to Object Mode to use asset tools.'))
            return False
        return True

    def invoke(self, context, _event):
        global _preview
        roads = selected_roads(context)
        if not roads:
            game_assets.tool_report(self, context, tr('Select exactly two road surfaces in Object Mode.'), 'WARNING')
            return {'CANCELLED'}
        self._plan = analyze(context, roads)
        stop_preview()
        if area := game_assets.asset_viewport(context):
            _preview = bpy.types.SpaceView3D.draw_handler_add(
                draw_preview, (area.as_pointer(), context.scene.as_pointer(),
                               preview_lines(roads, self._plan), self._plan.can_apply), 'WINDOW', 'POST_VIEW')
            area.tag_redraw()
        confirmation = 'Apply Road Patch' if self._plan.can_apply else 'Close Review'
        return context.window_manager.invoke_props_dialog(
            self, width=450, title=tr('Repair Road Seam'), confirm_text=tr(confirmation), translate=False)

    def draw(self, _context):
        plan = self._plan
        for name in plan.names:
            self.layout.label(text=name, icon='MESH_DATA')
        for line in plan.findings():
            self.layout.label(text=line, icon='CHECKMARK' if plan.can_apply else 'INFO')
        if plan.can_apply:
            self.layout.label(text=tr('Green marks the new patch. Both road meshes stay intact.'))

    def execute(self, context):
        self.cancel(context)
        original = getattr(self, '_plan', None)
        if original is None:
            game_assets.tool_report(self, context, tr('Open the road repair preview to apply a patch.'), 'WARNING')
            return {'CANCELLED'}
        if not original.can_apply:
            game_assets.tool_report(self, context, tr(original.reason))
            return {'CANCELLED'}
        roads = selected_roads(context)
        if len(roads) != 2 or tuple(obj.name for obj in roads) != original.names:
            game_assets.tool_report(self, context, tr('The road selection changed. Preview it again.'), 'WARNING')
            return {'CANCELLED'}
        try:
            updated = analyze(context, roads)
            if not updated.can_apply or boundary_signature(updated) != boundary_signature(original):
                raise ValueError('The road seam changed. Preview it again.')
            apply_patch(context, roads, updated)
        except (ReferenceError, RuntimeError, TypeError, ValueError) as error:
            game_assets.tool_report(self, context, tr(str(error)), 'WARNING')
            return {'CANCELLED'}
        context.view_layer.update()
        from . import asset_check
        asset_check.refresh_after_road_fix(context)
        game_assets.tool_report(self, context, tr('Road seam patched. Blender Undo removes the patch.'))
        return {'FINISHED'}

    def cancel(self, context):
        stop_preview()
        if area := game_assets.asset_viewport(context):
            area.tag_redraw()


def register():
    bpy.utils.register_class(BR_OT_RepairRoadSeam)
    bpy.app.handlers.load_pre.append(stop_preview)


def unregister():
    stop_preview()
    bpy.app.handlers.load_pre.remove(stop_preview)
    bpy.utils.unregister_class(BR_OT_RepairRoadSeam)
