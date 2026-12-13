# SPDX-License-Identifier: GPL-3.0-or-later
"""Recognize road surfaces and lay an independent, grounded detour strip."""

from dataclasses import dataclass
from itertools import pairwise
from math import ceil, cos, radians, tan
import re

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import delaunay_2d_cdt
from mathutils.kdtree import KDTree

from . import asset_road, route_probe
from .game_assets import is_generated_helper
from .localization import tr


_ROAD = re.compile(
    r'道路|土路|村道|街道|主路|支路|接路|岸路|官道|小径|小路|山道|村巷|夯土道|路面|便道|步道|'
    r'\b(?:roads?|paths?|trails?|tracks?|walkways?|pavement|asphalt|roadbed)\b', re.I)
_NON_ROAD = re.compile(
    r'水路|水面|河水|路牌|路标|路灯|路桩|路障|护墙|篱笆|栏杆|围栏|屋顶|屋面|备份|'
    r'\b(?:water|backup|signs?|lamps?|bollards?|walls?|fence|railing|roofs?|decal)\b', re.I)
_UP = Vector((0, 0, 1))
_DOWN = -_UP
_UNSUPPORTED = 'The detour has no safe continuous surface for a road strip.'
_MAX_VERTICES = 16_000
DETOUR_MARK = 'blendrelay_road_detour'


@dataclass(frozen=True)
class RoadHit:
    point: Vector
    normal: Vector
    material_index: int


@dataclass(frozen=True)
class RoadPick:
    point: Vector
    source: bpy.types.Object
    material_index: int


@dataclass
class Road:
    source: bpy.types.Object
    bvh: BVHTree
    material_indices: tuple[int, ...]
    materials: tuple
    metres: float
    bounds: tuple[Vector, Vector]
    pinned: bool = False
    pinned_material: int | None = None

    @property
    def name(self):
        return self.source.name

    def hit(self, point, *, rise_m=.26, drop_m=.30):
        """Return the pavement hit near this elevation, including its material."""
        low, high = self.bounds
        if not (low.x <= point.x <= high.x and low.y <= point.y <= high.y):
            return None
        origin = Vector(point) + _UP * (rise_m / self.metres)
        location, normal, index, _ = self.bvh.ray_cast(origin, _DOWN, (rise_m + drop_m) / self.metres)
        if location is None:
            return None
        return RoadHit(location, normal if normal.z > 0 else -normal, self.material_indices[index])

    def contains(self, point):
        return self.hit(point) is not None


@dataclass
class StripPlan:
    source: bpy.types.Object
    scene: bpy.types.Scene
    vertices: tuple[Vector, ...]
    triangles: tuple[tuple[int, int, int], ...]
    uv: tuple[tuple[float, float], ...]
    preview_lines: tuple[Vector, ...]
    material: bpy.types.Material | None
    width_m: float
    off_road: bool


def _road_kinds(obj):
    """Separate dedicated road objects from road material in terrain meshes."""
    if obj.type != 'MESH' or is_generated_helper(obj):
        return False, set()
    name = obj.name.replace('_', ' ')
    if _NON_ROAD.search(name):
        return False, set()
    named = not asset_road.NOT_ROAD.search(name) and bool(_ROAD.search(name) or asset_road.road_surface(obj))
    slots = {i for i, slot in enumerate(obj.material_slots)
             if slot.material and _ROAD.search(slot.material.name.replace('_', ' '))
             and not _NON_ROAD.search(slot.material.name.replace('_', ' '))}
    return named, slots


def _world_bounds(obj):
    corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    return tuple(Vector(extreme(point[axis] for point in corners) for axis in range(3))
                 for extreme in (min, max))


def _road(obj, evaluated, named, road_materials, metres, bounds, *, material_index=None, pinned=False):
    matrix = evaluated.matrix_world
    normals = matrix.to_3x3().inverted_safe().transposed()
    faces, material_indices = [], []
    for face in evaluated.data.polygons:
        if material_index is not None and face.material_index != material_index:
            continue
        if not named and face.material_index not in road_materials:
            continue
        normal = normals @ face.normal
        if normal.length_squared and abs(normal.normalized().z) >= .48:
            faces.append(tuple(face.vertices))
            material_indices.append(face.material_index)
    if not faces:
        return None
    points = [matrix @ vert.co for vert in evaluated.data.vertices]
    bvh = BVHTree.FromPolygons(points, faces)
    if not named or material_index is not None:
        used = {index for face in faces for index in face}
        bounds = tuple(Vector(extreme(points[index][axis] for index in used) for axis in range(3))
                       for extreme in (min, max))
    materials = tuple(slot.material.original if slot.material else None for slot in evaluated.material_slots)
    return Road(obj, bvh, tuple(material_indices), materials, metres, bounds, pinned, material_index)


def _recognition_points(points):
    if len(points) < 2:
        return tuple(points)
    # Interpolate along a short polyline so an off-road endpoint does not
    # outweigh the long portion which still crosses the original pavement.
    return tuple(points) + tuple(a.lerp(b, fraction)
                                for a, b in pairwise(points) for fraction in (.25, .5, .75))


def recognize(context, points=(), *, source=None, material_index=None):
    """Find a road. An explicit source and material never fall back to a different mesh."""
    selected = tuple(getattr(context, 'selected_objects', ()) or ())
    active = context.view_layer.objects.active
    nearby = _recognition_points(tuple(Vector(point) for point in points))
    probe = route_probe._Probe(context)
    if source is not None:
        if (context.view_layer.objects.get(source.name) != source
                or not source.visible_get(view_layer=probe.layer, viewport=probe.viewport)):
            return None
        objects = (source,)
    elif material_index is not None:
        return None
    elif nearby:
        objects = tuple(context.visible_objects)
        if probe.viewport and probe.viewport.local_view:
            objects = tuple(obj for obj in objects if obj.local_view_get(probe.viewport))
    else:
        objects = selected
    best, best_rank = None, (0, 0, 0, 0)
    for obj in objects:
        if obj.get(DETOUR_MARK):
            continue
        name_hint, materials = _road_kinds(obj)
        if not name_hint and not materials:
            continue
        evaluated = obj.evaluated_get(probe.depsgraph)
        bounds = low, high = _world_bounds(evaluated)
        if nearby and not any(low.x <= point.x <= high.x and low.y <= point.y <= high.y for point in nearby):
            continue
        candidate = _road(obj, evaluated, name_hint, materials, probe.scale, bounds,
                          material_index=material_index, pinned=source is not None)
        if candidate is None:
            continue
        hits = [(point, hit) for point in nearby if (hit := candidate.hit(point))]
        if nearby and not hits:
            continue
        # When paved geometry lies over a terrain face with a road material,
        # choose the surface closest to the picked elevation, not the lower
        # terrain merely because it extends farther under the route.
        score = (sum(max(.20, 1.0 - abs(point.z - hit.point.z) * probe.scale / .30)
                     for point, hit in hits) if nearby else 1.0)
        rank = (score, obj == active and obj in selected, name_hint, obj in selected)
        if rank > best_rank:
            best, best_rank = candidate, rank
    if source is None and not nearby and best and len(selected) > 1 and active != best.source:
        return None  # A non-active choice among several assets requires picking a route.
    return best


def pick(context, origin, direction, distance, *, source=None, material_index=None):
    """Pick the visible source pavement and its exact material region."""
    if not direction.length_squared:
        return None
    direction = direction.normalized()
    probe = route_probe._Probe(context)
    for _ in range(12):
        front = probe.ray(origin, direction, distance, accept_water=True)
        if front is None:
            return None
        visible = probe.layer.objects.get(front.name)
        if visible is not None and visible.get(DETOUR_MARK):
            distance -= (front.point - origin).length + probe.epsilon
            if distance <= 0:
                return None
            origin = front.point + direction * probe.epsilon
            continue  # A previous repair is not the source pavement.
        if (visible is None or (source is not None and visible != source)
                or front.kind != 'solid' or front.normal.z <= .10):
            return None
        road = recognize(context, (front.point,), source=visible, material_index=material_index)
        if road is None:
            return None
        point, normal, index, _ = road.bvh.ray_cast(origin, direction, distance)
        if (point is None or (point - front.point).length * probe.scale > .015
                or abs(normal.z) < .48 or probe.water_above(point)):
            return None
        return RoadPick(point, road.source, road.material_indices[index])
    return None


def _source_width(road, point, direction, minimum):
    lateral = Vector((-direction.y, direction.x, 0))
    extent = min(3.0, minimum)
    samples = ceil(extent / .16)
    if not road.contains(point):
        return minimum
    width = 0.0
    for sign in (-1, 1):
        for index in range(1, samples + 1):
            distance = extent * index / samples
            offset = lateral * (sign * distance / road.metres)
            if not road.contains(point + offset):
                break
            width += extent / samples
    return width


def _lateral(stations, index):
    current = stations[index].direction
    if index == 0 or index == len(stations) - 1 or not stations[index].waypoint:
        return Vector((-current.y, current.x, 0))
    outgoing = stations[index + 1].direction
    incoming_side = Vector((-current.y, current.x, 0))
    outgoing_side = Vector((-outgoing.y, outgoing.x, 0))
    side = (incoming_side + outgoing_side).normalized()
    scale = side.dot(incoming_side)
    if scale < .70:
        raise ValueError(_UNSUPPORTED)
    return side / scale


def fits_existing(road, bypass, width_m):
    """Check that the entire usable lane can stay on the recognized pavement."""
    if road is None:
        return False
    try:
        stations = route_probe._stations(bypass, road.metres, width_m)
        half = width_m / (2 * road.metres)
        for index, station in enumerate(stations):
            center = road.hit(station.point)
            if center is None or center.normal.z <= .1:
                return False
            side = _lateral(stations, index)
            side.z = -side.dot(center.normal) / center.normal.z
            if not all(road.contains(center.point + side * (half * sign)) for sign in (-1, -.5, .5, 1)):
                return False
    except ValueError:
        return False
    return True


def _lift_m(distance_m, length_m):
    return .006 + .010 * min(1, min(distance_m, length_m - distance_m) / .18)


def _union_rows(probe, road, vertices, triangles, uv, length_m, height_m, incline):
    """Remove folds on the inside of tight bends and reground intersection vertices."""
    xy, _, faces, source_vertices, *_ = delaunay_2d_cdt(
        [point.xy for point in vertices], [], triangles, 1, .001 / probe.scale)
    if not faces or len(xy) > _MAX_VERTICES:
        raise ValueError(_UNSUPPORTED)
    tree = KDTree(len(vertices))
    for index, point in enumerate(vertices):
        tree.insert((point.x, point.y, 0), index)
    tree.balance()

    output, output_uv = [], []
    off_road = False
    for point, sources in zip(xy, source_vertices):
        _, index, _ = tree.find((point.x, point.y, 0)) if not sources else (None, sources[0], None)
        seed = vertices[index]
        floor = probe.floor(point, seed.z, rise_m=.18, drop_m=.23)
        if not floor or floor.kind != 'solid' or floor.normal.z < incline:
            raise ValueError(_UNSUPPORTED)
        if route_probe._headroom(probe, floor, height_m) is not None:
            raise ValueError(_UNSUPPORTED)
        output.append(floor.point + _UP * (_lift_m(uv[index][1], length_m) / probe.scale))
        output_uv.append(uv[index])
        off_road |= not road.contains(floor.point)
    return output, faces, output_uv, off_road


def _sample_width(probe, road, stations, width_m, height_m, step_m, slope_deg):
    columns = max(2, 2 * ceil(width_m / .36))
    stride = columns + 1
    if stride * len(stations) > _MAX_VERTICES:
        raise ValueError('This detour is too long to pave automatically.')

    vertices, uv = [], []
    previous = None
    incline = cos(radians(slope_deg + .3))
    grade = tan(radians(slope_deg))
    off_road = False
    for row, station in enumerate(stations):
        center = route_probe._station_floor(probe, station, previous, step_m)
        if center is None or center.normal.z < incline:
            raise ValueError(_UNSUPPORTED)
        previous = center
        side = _lateral(stations, row)
        for column in range(stride):
            across_m = (column / columns - .5) * width_m
            position = center.point + side * (across_m / probe.scale)
            # Estimate crossfall from the known ground plane. Looking far
            # vertically from each sample can pick roofs over the intended lane.
            expected = center.point.z - side.dot(center.normal) * across_m / (center.normal.z * probe.scale)
            margin = max(.10, min(.22, step_m + .035))
            floor = (center if column * 2 == columns else
                     probe.floor(position, expected, rise_m=margin, drop_m=margin))
            if not floor or floor.kind != 'solid' or floor.normal.z < incline:
                raise ValueError(_UNSUPPORTED)
            if route_probe._headroom(probe, floor, height_m) is not None:
                raise ValueError(_UNSUPPORTED)
            off_road |= not road.contains(floor.point)
            lift_m = _lift_m(station.distance_m, stations[-1].distance_m)
            vertices.append(floor.point + _UP * (lift_m / probe.scale))
            uv.append((across_m + width_m / 2, station.distance_m))

    triangles = []
    folded = False
    for row in range(len(stations) - 1):
        for column in range(columns):
            a = row * stride + column
            b = a + stride
            for indices in ((a, b, b + 1), (a, b + 1, a + 1)):
                p, q, r = (vertices[index] for index in indices)
                normal = (q - p).cross(r - p)
                if normal.z <= 1e-12:
                    folded = True
                if abs(normal.z) > 1e-12:
                    triangles.append(indices if normal.z > 0 else indices[::-1])

    if folded:
        vertices, triangles, uv, off_road = _union_rows(probe, road, vertices, triangles, uv,
                                                       stations[-1].distance_m, height_m, incline)

    edges = {}
    for indices in triangles:
        a, b, c = indices
        p, q, r = (vertices[index] for index in indices)
        normal = (q - p).cross(r - p)
        if normal.z <= 1e-12 or normal.xy.length > normal.z * (grade + .045):
            raise ValueError(_UNSUPPORTED)
        for edge in ((a, b), (b, c), (c, a)):
            key = tuple(sorted(edge))
            edges[key] = edges.get(key, 0) + 1
    preview = tuple(vertices[index] for edge, uses in edges.items() if uses == 1 for index in edge)
    return tuple(vertices), tuple(tuple(indices) for indices in triangles), tuple(uv), preview, off_road


def prepare(context, road, bypass, *, width_m, height_m, step_m, slope_deg):
    """Validate the detour and build both preview and apply geometry."""
    if road is None:
        raise ValueError('A road surface could not be recognized for this detour.')
    probe = route_probe._Probe(context)
    stations = route_probe._stations(bypass, probe.scale, width_m)
    connects = all if road.pinned else any
    if not connects(road.contains(station.point) for station in (stations[0], stations[-1])):
        raise ValueError('The detour does not reconnect to the recognized road.')
    nominal = min(_source_width(road, station.point, station.direction, width_m)
                  for station in (stations[0], stations[-1]))
    nominal = max(width_m, min(nominal, width_m + .8, width_m * 1.45))
    for width in dict.fromkeys((nominal, width_m)):
        check = route_probe.analyze(context, bypass, width_m=width, height_m=height_m,
                                    step_m=step_m, slope_deg=slope_deg)
        if check.issues:
            continue
        try:
            verts, triangles, uv, preview, off_road = _sample_width(probe, road, stations, width, height_m,
                                                                  step_m, slope_deg)
        except ValueError:
            if width == width_m:
                raise
            continue
        if road.pinned_material is not None:
            material = road.materials[road.pinned_material] if road.pinned_material < len(road.materials) else None
        else:
            hit = next((hit for station in (stations[0], stations[-1], *stations[1:-1])
                        if (hit := road.hit(station.point)) is not None
                        and hit.material_index < len(road.materials) and road.materials[hit.material_index]), None)
            material = road.materials[hit.material_index] if hit else next((mat for mat in road.materials if mat), None)
        return StripPlan(road.source, context.scene, verts, triangles, uv, preview, material, width, off_road)
    raise ValueError(_UNSUPPORTED)


def apply(context, plan):
    """Link a new mesh while keeping the source road and obstacles intact."""
    if plan.scene != context.scene or not context.scene.is_editable or not plan.triangles:
        raise ValueError('Recheck the route before applying this detour.')
    if context.view_layer.objects.get(plan.source.name) != plan.source:
        raise ValueError('Recheck the route before applying this detour.')

    name = tr('Road detour strip')
    mesh = bpy.data.meshes.new(name)
    strip = None
    try:
        origin = sum(plan.vertices, Vector()) / len(plan.vertices)
        mesh.from_pydata([point - origin for point in plan.vertices], (), plan.triangles)
        if mesh.validate():
            raise ValueError(_UNSUPPORTED)
        if plan.material is not None:
            mesh.materials.append(plan.material)
        uv = mesh.uv_layers.new(name='Road UV').uv
        for polygon in mesh.polygons:
            for loop in polygon.loop_indices:
                uv[loop].vector = plan.uv[mesh.loops[loop].vertex_index]
        mesh.update()
        strip = bpy.data.objects.new(name, mesh)
        strip.location = origin
        strip.color = plan.source.color
        strip[DETOUR_MARK] = True
        strip['blendrelay_source_road'] = plan.source.name
        strip['blendrelay_detour_width_m'] = plan.width_m
        context.scene.collection.objects.link(strip)
    except Exception:
        if strip is not None:
            bpy.data.objects.remove(strip, do_unlink=True)
        bpy.data.meshes.remove(mesh)
        raise
    return strip
