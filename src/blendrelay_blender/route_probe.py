# SPDX-License-Identifier: GPL-3.0-or-later
"""Sample a Blender route for usable footing, player width, and headroom."""

from dataclasses import dataclass
from itertools import pairwise
from math import acos, ceil, degrees, isfinite
import re

from mathutils import Vector

from .game_assets import is_generated_helper


_UP = Vector((0, 0, 1))
_DOWN = -_UP
_MAX_SAMPLES = 1800
_DECORATION = re.compile(
    r'水面细流|水纹|水花|浪花|白沫|草丛|杂草|灌木叶|树叶|竹叶|藻类|'
    r'\b(?:foam|ripples?|grass blades?|foliage|leaves|particles?)\b', re.I)
_WATER = re.compile(
    r'水面|水体|水域|水路[一二三四五六七八九十\d\s·_-]|主河|支溪|溪水|河水|'
    r'\b(?:water|river|lake|pond|ocean)\b', re.I)
_CROSSING = re.compile(r'桥|栈道|码头|小径|道路|岸路|\b(?:road|path|bridge|dock|crossing|walkway)\b', re.I)
_NOT_FLOOR = re.compile(
    r'屋顶|屋面|屋脊|瓦垄|树冠|树干|松树|柳树|散植批次|栏杆|低木篱|'
    r'\b(?:roof|treetop|tree trunk|fence|railing)\b', re.I)

_GAP, _NARROW, _SLOPE, _STEP, _CLEARANCE = ('gap', 'narrow', 'slope', 'step', 'clearance')


@dataclass(frozen=True)
class Issue:
    kind: str
    start: Vector
    end: Vector
    start_m: float
    end_m: float
    # Metres for width, headroom and step, degrees for slope.
    value: float | None = None

    @property
    def position(self):
        return (self.start + self.end) * .5


@dataclass(frozen=True)
class Result:
    length_m: float
    sample_count: int
    issues: tuple[Issue, ...]


@dataclass(frozen=True)
class _Hit:
    point: Vector
    normal: Vector
    kind: str


@dataclass(frozen=True)
class _Station:
    point: Vector
    direction: Vector
    distance_m: float
    waypoint: bool


class _Probe:
    def __init__(self, context):
        self.scene = context.scene
        self.layer = context.view_layer
        self.depsgraph = context.evaluated_depsgraph_get()
        units = self.scene.unit_settings
        self.scale = max(1e-6, units.scale_length) if units.system != 'NONE' else 1.0
        self.epsilon = .001 / self.scale
        space = getattr(context, 'space_data', None)
        self.viewport = space if getattr(space, 'type', None) == 'VIEW_3D' else None
        self.kinds = {}
        self._water_regions = None

    def _kind(self, obj):
        key = obj.as_pointer()
        if key not in self.kinds:
            name = obj.name.replace('_', ' ')
            common = dict(view_layer=self.layer, viewport=self.viewport)
            # Instances multiply real geometry, even when their source object
            # isn't itself linked as a view-layer base.
            visible = self.layer.objects.get(obj.name) != obj or obj.visible_get(**common)
            if not visible or is_generated_helper(obj) or _DECORATION.search(name):
                kind = 'ignore'
            elif _WATER.search(name) and not _CROSSING.search(name):
                kind = 'water'
            elif _NOT_FLOOR.search(name):
                kind = 'obstacle'
            else:
                kind = 'solid'
            self.kinds[key] = kind
        return self.kinds[key]

    def ray(self, origin, direction, reach, *, floor=False, accept_water=False):
        for _ in range(24):
            hit, point, normal, _, obj, _ = self.scene.ray_cast(
                self.depsgraph, origin, direction, distance=reach)
            if not hit:
                return None
            kind = self._kind(obj)
            if floor:
                if kind == 'water' or (kind == 'solid' and normal.z > .10):
                    return _Hit(point, normal, kind)
            elif kind != 'ignore' and (accept_water or kind != 'water'):
                return _Hit(point, normal, kind)
            reach -= (point - origin).length + self.epsilon
            if reach <= 0:
                return None
            origin = point + direction * self.epsilon
        return None

    def _water_bounds(self):
        if self._water_regions is None:
            self._water_regions = []
            for instance in self.depsgraph.object_instances:
                obj = instance.object
                if obj.type != 'MESH' or not _WATER.search(obj.name.replace('_', ' ')):
                    continue
                if self._kind(obj.original) != 'water':
                    continue
                matrix = instance.matrix_world
                corners = [matrix @ Vector(corner) for corner in obj.bound_box]
                low = Vector(min(corner[axis] for corner in corners) for axis in range(3))
                high = Vector(max(corner[axis] for corner in corners) for axis in range(3))
                self._water_regions.append((low, high))
        return self._water_regions

    def water_above(self, point):
        # A downward footing ray can start below deep water. Probe upward
        # only inside water bounds, stopping at the first separating surface.
        origin = point + _UP * self.epsilon
        top = max((high.z for low, high in self._water_bounds()
                   if low.x <= point.x <= high.x and low.y <= point.y <= high.y and high.z >= origin.z),
                  default=None)
        if top is None:
            return None
        hit = self.ray(origin, _UP, top - origin.z + self.epsilon, accept_water=True)
        return hit if hit and hit.kind == 'water' else None

    def floor(self, point, z, *, rise_m, drop_m):
        origin = Vector((point.x, point.y, z + rise_m / self.scale))
        hit = self.ray(origin, _DOWN, (rise_m + drop_m) / self.scale, floor=True)
        if hit and hit.kind == 'solid':
            return self.water_above(hit.point) or hit
        return hit


def pick_surface(context, origin, direction, distance):
    """Resolve a viewport pick to a visible, solid top surface in world units."""
    if not direction.length_squared:
        return None
    probe = _Probe(context)
    hit = probe.ray(origin, direction.normalized(), distance, floor=True)
    return hit.point if hit and hit.kind == 'solid' and not probe.water_above(hit.point) else None


def _stations(points, scale, width_m):
    try:
        points = tuple(Vector(point) for point in points)
    except (TypeError, ValueError) as error:
        raise ValueError('Route points and player dimensions must be valid.') from error
    if any(len(point) != 3 or not all(isfinite(value) for value in point) for point in points):
        raise ValueError('Route points and player dimensions must be valid.')
    if len(points) < 2:
        raise ValueError('Pick at least two distinct route points.')

    spacing_m = max(.11, min(.28, width_m * .35))
    legs = []
    for start, end in pairwise(points):
        horizontal = end - start
        horizontal.z = 0
        length_m = horizontal.length * scale
        if length_m > .001:
            legs.append((start, end, horizontal.normalized(), length_m, ceil(length_m / spacing_m)))
    if not legs:
        raise ValueError('Pick at least two distinct route points.')
    if 1 + sum(divisions for _, _, _, _, divisions in legs) > _MAX_SAMPLES:
        raise ValueError('This route is too long to check at walking resolution. Split it into shorter sections.')

    distance_m = 0
    stations = [_Station(legs[0][0], legs[0][2], 0, True)]
    for start, end, direction, length_m, divisions in legs:
        for index in range(1, divisions + 1):
            fraction = index / divisions
            stations.append(_Station(start.lerp(end, fraction), direction,
                                     distance_m + fraction * length_m, index == divisions))
        distance_m += length_m
    return stations


def _gradient(normal, direction):
    return -normal.dot(direction) / max(normal.z, .10)


def _station_floor(probe, station, previous, step_m):
    # Follow the preceding surface across normal terrain. Explicit waypoints
    # identify the intended level at ramps, bridges, and stacked geometry.
    z = station.point.z if previous is None or station.waypoint else previous.point.z
    rise_m = max(.48, step_m + .22)
    drop_m = max(.74, step_m + .38)
    hit = probe.floor(station.point, z, rise_m=rise_m, drop_m=drop_m)
    if not hit and abs(z - station.point.z) * probe.scale > .12:
        hit = probe.floor(station.point, station.point.z, rise_m=.32, drop_m=.45)
    if hit is None:
        # Exact polygon seams can miss a ray on both road pieces. Tolerate a
        # centimetre around a sample while still exposing genuine missing floor.
        edge = station.direction * (.01 / probe.scale)
        for side in (-edge, edge):
            if candidate := probe.floor(station.point + side, z, rise_m=rise_m, drop_m=drop_m):
                if candidate.kind == 'solid':
                    hit = candidate
                    break
    return hit if hit and hit.kind == 'solid' else None


def _side_span(probe, floor, side, half_width_m, height_m, step_m):
    scale = probe.scale
    slope = _gradient(floor.normal, side)
    # Check height-dependent side collisions before looking down for support.
    limit = half_width_m
    for height in {min(height_m * .46, step_m + .10), height_m * .82}:
        origin = floor.point + _UP * (height / scale)
        heading = (side + _UP * max(-.7, min(.7, slope))).normalized()
        reach = limit / scale / max(.7, heading.xy.length)
        hit = probe.ray(origin, heading, reach)
        if hit and abs(hit.normal.z) < .68:
            limit = min(limit, (hit.point - origin).xy.length * scale)

    def supported(distance_m):
        position = floor.point + side * (distance_m / scale)
        expected_z = floor.point.z + slope * distance_m / scale
        margin = step_m + .035
        hit = probe.floor(position, expected_z, rise_m=margin + .04, drop_m=margin)
        return hit and hit.kind == 'solid' and abs(hit.point.z - expected_z) * scale <= margin

    if limit < .005 or supported(max(.001, limit - .003)):
        return limit
    low, high = 0, limit
    for _ in range(4):
        midpoint = (low + high) * .5
        if supported(midpoint):
            low = midpoint
        else:
            high = midpoint
    return low


def _headroom(probe, floor, height_m):
    origin = floor.point + _UP * (.025 / probe.scale)
    hit = probe.ray(origin, _UP, max(.001, height_m - .025) / probe.scale)
    return (hit.point.z - floor.point.z) * probe.scale if hit else None


def _forward_obstruction(probe, previous, current, height_m, step_m):
    motion = current.point - previous.point
    if not motion.length_squared:
        return False
    # Starting above the permitted step avoids mistaking a small threshold for
    # a wall. This also catches a thin obstacle between the station samples.
    clearance = min(height_m * .50, step_m + .10)
    origin = previous.point + _UP * (clearance / probe.scale)
    hit = probe.ray(origin, motion.normalized(), motion.length)
    return bool(hit and abs(hit.normal.z) < .65)


def _merge_issues(by_kind, stations):
    issues = []
    for kind, markers in by_kind.items():
        for index, (station, current, previous, value) in enumerate(markers):
            # End the highlighted interval at a picked bend. Joining points
            # across the bend could move the marker off the tested route.
            follows_bend = station > 1 and stations[station - 1].waypoint
            consecutive = index > 0 and markers[index - 1][0] + 1 == station and not follows_bend
            if consecutive:
                old = issues[-1]
                if old.value is None or value is None:
                    merged = None
                elif kind in {_NARROW, _CLEARANCE}:
                    merged = min(old.value, value)
                else:
                    merged = max(old.value, value)
                issues[-1] = Issue(kind, old.start, current[0], old.start_m, current[1], merged)
            else:
                start = previous if previous is not None else current
                issues.append(Issue(kind, start[0], current[0], start[1], current[1], value))
    return tuple(sorted(issues, key=lambda issue: (issue.start_m, issue.kind)))


def analyze(context, points, *, width_m=.8, height_m=1.7, step_m=.25, slope_deg=35.0):
    """Inspect a clicked polyline. All dimension options are in metres/degrees."""
    if not (all(isfinite(value) for value in (width_m, height_m, step_m, slope_deg))
            and width_m > 0 and height_m > .05 and step_m >= 0 and 0 < slope_deg < 90):
        raise ValueError('Route points and player dimensions must be valid.')
    probe = _Probe(context)
    stations = _stations(points, probe.scale, width_m)
    markers = {kind: [] for kind in (_GAP, _NARROW, _SLOPE, _STEP, _CLEARANCE)}
    previous = None
    for index, station in enumerate(stations):
        floor = _station_floor(probe, station, previous, step_m)
        if floor is None:
            markers[_GAP].append((index, (station.point, station.distance_m), None, None))
            previous = None
            continue
        mark = (floor.point, station.distance_m)
        side = Vector((-station.direction.y, station.direction.x, 0))
        room = sum(_side_span(probe, floor, direction, width_m * .5, height_m, step_m)
                   for direction in (side, -side))
        blocked = previous is not None and _forward_obstruction(probe, previous, floor, height_m, step_m)
        if room + .012 < width_m or blocked:
            markers[_NARROW].append((index, mark, None, room if room + .012 < width_m else None))
        if (headroom := _headroom(probe, floor, height_m)) is not None:
            markers[_CLEARANCE].append((index, mark, None, headroom))

        tilt = degrees(acos(max(0.0, min(1.0, floor.normal.z))))
        if tilt > slope_deg:
            markers[_SLOPE].append((index, mark, None, tilt))
        if previous is not None:
            delta_m = abs(floor.point.z - previous.point.z) * probe.scale
            distance_m = station.distance_m - stations[index - 1].distance_m
            expected = max(abs(_gradient(hit.normal, station.direction))
                           for hit in (previous, floor)) * distance_m
            if delta_m > max(.012, step_m + .007) and delta_m - expected > step_m + .007:
                markers[_STEP].append((index, mark, (previous.point, stations[index - 1].distance_m), delta_m))
        previous = floor

    return Result(stations[-1].distance_m, len(stations), _merge_issues(markers, stations))
