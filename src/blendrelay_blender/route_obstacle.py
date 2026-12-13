# SPDX-License-Identifier: GPL-3.0-or-later
"""Move an identified blocking asset to nearby supported ground."""

from dataclasses import dataclass
from itertools import pairwise, product
from math import cos, radians
import re
from statistics import median

from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from . import asset_selection, game_assets, road_detour_surface, route_probe, scatter_ground, smart_ground

_NO_OBJECT = 'No specific obstacle was identified at this route issue.'
_LOOSE = 'This obstacle is a loose part or a scatter batch. Organize it as one asset first.'
_PROTECTED = 'This obstacle cannot be moved safely as an editable asset.'
_NO_PLACEMENT = 'No nearby supported position clears the route. The obstacle stayed in place.'
_STALE = 'The route issue changed. Recheck the route.'
_FENCE = re.compile(r'篱笆|木篱|围栏|栏杆|栅栏|栅门|护栏|\b(?:fence|palisade|railing|guardrail)\b', re.I)
_PLANT = re.compile(r'草丛|灌木|小草|松树|柳树|树木|\b(?:tree|shrub|bush|grass|plant|tuft)\b', re.I)
_TREE_PART = re.compile(r'树冠|树干|树枝|枝干|叶冠|\b(?:tree trunks?|treetop|tree crown|tree branch)\b', re.I)
_BATCH = re.compile(r'批次|散植|\b(?:batch|scatter|instances)\b', re.I)
_FIXED = re.compile(r'村道|道路|地形|地面|地表|河床|水面|主河|坡道|石桥|栈道|\b(?:road|terrain|landscape|water|bridge)\b', re.I)
_VERTEX_LIMIT = 80_000


@dataclass(frozen=True)
class Move:
    name: str
    distance_m: float
    result: route_probe.Result


@dataclass(frozen=True)
class _Shape:
    points: tuple
    faces: tuple
    low: Vector
    high: Vector

    def bvh(self, offset):
        return BVHTree.FromPolygons([point + offset for point in self.points], self.faces)


def _visible(context):
    probe = route_probe._Probe(context)
    return {obj for obj in context.visible_objects if
            probe.viewport is None or not probe.viewport.local_view or obj.local_view_get(probe.viewport)}


def _assembly(obj, visible, view_objects):
    if game_assets.is_generated_helper(obj) or _FIXED.search(obj.name):
        raise ValueError(_PROTECTED)
    if _BATCH.search(obj.name):
        raise ValueError(_LOOSE)
    root = game_assets.asset_root(obj)
    fence = (asset_selection.fence_group(obj, view_objects)
             if not root or len(root.children_recursive) == 1 else [])
    if fence:
        if not all(item in visible for item in fence if item.type == 'MESH'):
            raise ValueError(_LOOSE)
        roots = set(game_assets.asset_root(item) or item for item in fence)
        members = {part for item in roots for part in (item, *item.children_recursive)}
        return tuple(sorted(roots, key=lambda item: item.name)), members
    if root:
        return (root,), {root, *root.children_recursive}
    if (obj.type != 'MESH' or obj.parent or obj.children or game_assets.part_name(obj.name)[1]
            or _TREE_PART.search(obj.name) or asset_selection.FENCE_PART.fullmatch(obj.name)):
        raise ValueError(_LOOSE)
    return (obj,), {obj}


def _local_translation(obj):
    if not obj.parent:
        return Matrix.Identity(3)
    if obj.parent_type != 'OBJECT':
        raise ValueError(_PROTECTED)
    matrix = (obj.parent.matrix_world @ obj.matrix_parent_inverse).to_3x3()
    if abs(matrix.determinant()) < 1e-10:
        raise ValueError(_PROTECTED)
    return matrix.inverted()


def _bounds(obj):
    corners = tuple(obj.matrix_world @ Vector(point) for point in obj.bound_box)
    return tuple(Vector(extreme(point[i] for point in corners) for i in range(3)) for extreme in (min, max))


def _shape(obj):
    mesh = obj.data
    low, high = _bounds(obj)
    return _Shape(tuple(obj.matrix_world @ vert.co for vert in mesh.vertices),
                  tuple(tuple(face.vertices) for face in mesh.polygons), low, high)


def _verify_members(members):
    if any(not obj.is_editable or obj.override_library or obj.constraints or obj.animation_data
           or any(obj.lock_location) or obj.instance_type != 'NONE'
           or (obj.type == 'MESH' and (obj.modifiers or obj.data.shape_keys)) for obj in members):
        raise ValueError(_PROTECTED)


def _shapes(members, visible, obj, scale):
    meshes = [part for part in members if part in visible and part.type == 'MESH' and part.data.polygons]
    if not meshes or sum(len(part.data.vertices) for part in meshes) > _VERTEX_LIMIT:
        raise ValueError(_PROTECTED)
    if len(members) == 1 and len(scatter_ground._islands(obj.data)) > 1:
        low, high = _bounds(obj)
        span = (high - low).xy.length * scale
        if not ((_FENCE.search(obj.name) and span <= 15) or (_PLANT.search(obj.name) and span <= 5)):
            raise ValueError(_LOOSE)
    return [(part, _shape(part)) for part in meshes]


def _feet(items, soil, water, scale):
    feet = []
    for obj, shape in items:
        for indices in scatter_ground._islands(obj.data):
            bottom = min(shape.points[i].z for i in indices)
            # A modular fence has a separate bottom for each post. Its rails
            # and any roofs or upper parts must not be treated as feet.
            foot = tuple(shape.points[i] for i in indices if shape.points[i].z <= bottom + .04 / scale)
            check = sum(foot, Vector((0, 0, 0))) / len(foot)
            z, reason = scatter_ground._terrain_height(soil, water, check, scale, depth_m=.50, rise_m=.55)
            if z is None or reason or not -.46 < (check.z - z) * scale < .18:
                continue
            xy = [check, *(min(foot, key=lambda point: sign * point[axis])
                           for axis, sign in product((0, 1), (-1, 1)))]
            for point in xy:
                original, reason = scatter_ground._terrain_height(soil, water, point, scale, depth_m=.5, rise_m=.55)
                if original is not None and not reason and -.50 < (point.z - original) * scale < .20:
                    feet.append((point, original))
    return tuple(feet)


def _support(feet, offset, soil, water, road, probe, road_objects, scale, slope_deg):
    elevations = []
    for foot, old in feet:
        expected = Vector((foot.x + offset.x, foot.y + offset.y, old))
        z, reason = scatter_ground._terrain_height(soil, water, expected, scale, depth_m=1.0, rise_m=1.0)
        if z is None or reason:
            return None
        position = Vector((expected.x, expected.y, z))
        if road and road.contains(position):
            return None
        pavement = probe.floor(position, z, rise_m=.26, drop_m=.04)
        if pavement is not None and pavement.name in road_objects:
            return None
        surfaces = scatter_ground._hits(soil, position, scale, depth_m=.03, rise_m=.03)
        normal_z = max((normal for _, normal in surfaces), default=0)
        if normal_z < cos(radians(slope_deg)):
            return None
        elevations.append(z - old)
    if not elevations or (max(elevations) - min(elevations)) * scale > .16:
        return None
    return Vector((offset.x, offset.y, median(elevations)))


def _overlap(a_low, a_high, b_low, b_high, margin):
    return all(a_low[i] < b_high[i] + margin and a_high[i] > b_low[i] - margin for i in range(3))


def _collides(items, offset, nearby, scale, trees):
    for _, shape in items:
        translated = None
        low, high = shape.low + offset, shape.high + offset
        for other, other_low, other_high in nearby:
            if not _overlap(low, high, other_low, other_high, .025 / scale):
                continue
            if not _BATCH.search(other.name) or other.modifiers:
                return True
            if other not in trees:
                trees[other] = _shape(other).bvh(Vector((0, 0, 0)))
            if translated is None:
                translated = shape.bvh(offset)
            if translated.overlap(trees[other]):
                return True
    return False


def _offsets(points, issue, scale):
    best = float('inf')
    along = None
    point = issue.position.xy
    for a, b in pairwise(Vector(p).xy for p in points):
        edge = b - a
        if not edge.length_squared:
            continue
        t = max(0, min(1, (point - a).dot(edge) / edge.length_squared))
        distance = (point - a - t * edge).length_squared
        if distance < best:
            best, along = distance, edge.normalized()
    if along is None:
        return
    side = Vector((-along.y, along.x))
    for metres in (.55, .9, 1.3, 1.9, 2.7, 3.8, 5.2):
        for lean, sign in product((0, .65, -.65), (1, -1)):
            offset = (side * sign + along * lean).normalized() * (metres / scale)
            yield offset.to_3d()


def _near_issue(first, second, margin):
    return first.start_m <= second.end_m + margin and first.end_m >= second.start_m - margin


def _resolved(result, remaining, target, names):
    for issue in result.issues:
        if issue.obstacle in names and _near_issue(issue, target, .60):
            return False
        if not any(_unchanged_issue(issue, old) for old in remaining):
            return False
    return True


def _unchanged_issue(issue, old):
    if (old.kind != issue.kind or old.obstacle != issue.obstacle
            or issue.start_m < old.start_m - .28 or issue.end_m > old.end_m + .28):
        return False
    if issue.value is None or old.value is None:
        return issue.value is old.value
    if issue.kind in {'clearance', 'narrow'}:
        return issue.value + .02 >= old.value
    return issue.value <= old.value + (.4 if issue.kind == 'slope' else .02)


def relocate(context, points, issue, limits):
    """Try safe translations as one asset, leaving Blender Undo to the caller."""
    obj = context.view_layer.objects.get(issue.obstacle)
    visible = _visible(context)
    if obj is None or obj not in visible:
        raise ValueError(_NO_OBJECT)
    roots, members = _assembly(obj, visible, set(context.view_layer.objects))
    _verify_members(members)
    probe = route_probe._Probe(context)
    scale = probe.scale
    shapes = _shapes(members, visible, obj, scale)
    originals = tuple((root, root.location.copy(), _local_translation(root)) for root in roots)
    baseline = route_probe.analyze(context, points, **limits)
    if not any(item.obstacle == obj.name and _near_issue(item, issue, .28) for item in baseline.issues):
        raise ValueError(_STALE)
    names = {item.name for item in members}
    remaining = tuple(item for item in baseline.issues if not (
        _near_issue(item, issue, .42) and (item.obstacle in names or item.kind == 'clearance')
    ))
    terrain = tuple(item for item in visible if item not in members and smart_ground.is_ground_surface(item)
                    and not road_detour_surface._road_kinds(item)[0])
    try:
        soil, water = scatter_ground._surfaces(context, terrain, members)
    except ValueError as error:
        raise ValueError(_NO_PLACEMENT) from error
    feet = _feet(shapes, soil, water, scale)
    if not feet:
        raise ValueError(_NO_PLACEMENT)
    road = road_detour_surface.recognize(context, points)
    road_objects = {item.name for item in visible if road_detour_surface._road_kinds(item)[0]}
    near_low = Vector(min(shape.low[i] for _, shape in shapes) for i in range(3))
    near_high = Vector(max(shape.high[i] for _, shape in shapes) for i in range(3))
    nearby = []
    for item in visible - members - set(terrain):
        if item.type != 'MESH' or not item.data.polygons or game_assets.is_generated_helper(item):
            continue
        if road_detour_surface._road_kinds(item)[0] or route_probe._WATER.search(item.name):
            continue
        low, high = _bounds(item)
        if _overlap(near_low, near_high, low, high, 6.3 / scale):
            nearby.append((item, low, high))
    trees = {}
    for offset in _offsets(points, issue, scale):
        delta = _support(feet, offset, soil, water, road, probe, road_objects, scale, limits['slope_deg'])
        if delta is None or _collides(shapes, delta, nearby, scale, trees):
            continue
        accepted = False
        try:
            for root, location, local in originals:
                root.location = location + local @ delta
            context.view_layer.update()
            after = route_probe.analyze(context, points, **limits)
            accepted = _resolved(after, remaining, issue, names)
            if accepted:
                name = roots[0].name if len(roots) == 1 else obj.name
                return Move(name, delta.length * scale, after)
        finally:
            if not accepted:
                for root, location, _ in originals:
                    root.location = location
                context.view_layer.update()
    raise ValueError(_NO_PLACEMENT)
