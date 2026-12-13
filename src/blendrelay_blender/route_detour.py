# SPDX-License-Identifier: GPL-3.0-or-later
"""Find a short, supported local bypass without moving the road or its obstacles."""

from bisect import bisect_right
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import pairwise
from math import ceil, cos, hypot, radians

from mathutils import Vector

from . import route_probe


_MAX_BLOCK_M = 9.0
_MAX_OFFSET_M = 5.0
_MAX_VISITS = 3600
_MARGIN_M = .10
_NEIGHBORS = ((1, 0), (1, 1), (1, -1), (0, 1), (0, -1), (-1, 0), (-1, 1), (-1, -1))


@dataclass(frozen=True)
class Detour:
    points: tuple
    original_span: tuple
    bypass: tuple
    result: route_probe.Result
    width_m: float
    issue: route_probe.Issue
    road_names: tuple

    @property
    def obstacle(self):
        return self.issue.obstacle


def _slice(stations, distances, start, end):
    def at(distance):
        left = max(0, bisect_right(distances, distance) - 1)
        if left == len(stations) - 1:
            return stations[left].point.copy()
        fraction = (distance - distances[left]) / (distances[left + 1] - distances[left])
        return stations[left].point.lerp(stations[left + 1].point, fraction)

    if end - start < 1e-5:
        return (at(start),)
    return (at(start), *(station.point.copy() for station in stations
                         if station.waypoint and start < station.distance_m < end), at(end))


def _near(point, chain):
    """Return the nearest horizontal distance and a height reference at that position."""
    best = float('inf'), point.z
    flat = point.xy
    for a, b in pairwise(chain):
        along = (b - a).xy
        if along.length_squared < 1e-12:
            continue
        fraction = max(0., min(1., (flat - a.xy).dot(along) / along.length_squared))
        reference = a.lerp(b, fraction)
        distance = (flat - reference.xy).length_squared
        if distance < best[0]:
            best = distance, reference.z
    return best


class _Search:
    def __init__(self, probe, original, width, height, step, slope, road_names, road_contains):
        self.probe = probe
        self.scale = probe.scale
        self.width = width
        self.height = height
        self.step = step
        self.min_normal = cos(radians(slope))
        self.original = original
        self.road_names = set(road_names)
        self.road_contains = road_contains
        self.origin = original[0]
        self.heading = original[-1] - self.origin
        self.heading.z = 0
        self.length_m = self.heading.length * self.scale
        self.heading.normalize()
        self.across = Vector((-self.heading.y, self.heading.x, 0))
        self.spacing = max(.19, min(.39, width * .34))
        self.goal = ceil(self.length_m / self.spacing), 0
        self.stride = self.length_m / self.goal[0]
        self.max_side = ceil(_MAX_OFFSET_M / self.spacing)
        self.nodes = {}
        self.edges = {}
        self.sections = {}

    def _floor(self, position, z, rise, fall):
        hit = self.probe.floor(position, z, rise_m=rise, drop_m=fall)
        if hit and hit.kind == 'solid' and hit.normal.z >= self.min_normal:
            return hit
        return None

    def _node(self, cell):
        if cell not in self.nodes:
            u, v = cell
            position = (self.origin + self.heading * (u * self.stride / self.scale)
                        + self.across * (v * self.spacing / self.scale))
            distance2, z = _near(position, self.original)
            hit = None
            if distance2 * self.scale ** 2 <= _MAX_OFFSET_M ** 2:
                hit = self._floor(position, z, max(.55, self.step + .23), max(.90, self.step + .36))
            road = bool(hit and (self.road_contains(hit.point) if self.road_contains is not None
                                else hit.name in self.road_names))
            self.nodes[cell] = (hit, road)
        return self.nodes[cell]

    def _section(self, floor, side):
        """Sample both shoulders and the centre of the character's footprint."""
        gradient = route_probe._gradient(floor.normal, side)
        hits = []
        margin = self.step + .022
        for fraction in (-.5, -.25, 0., .25, .5):
            if not fraction:
                hit = floor
            else:
                distance = self.width * fraction / self.scale
                position = floor.point + side * distance
                expected = floor.point.z + gradient * distance
                hit = self._floor(position, expected, margin + .023, margin)
            if not hit or route_probe._headroom(self.probe, hit, self.height) is not None:
                return ()
            hits.append(hit)
        return tuple(hits)

    def _safe_move(self, first, second, heading, distance_m):
        # Use the signed slope to separate a gentle ramp from a sudden step.
        for a, b in zip(first, second):
            rise = (b.point.z - a.point.z) * self.scale
            first_grade = route_probe._gradient(a.normal, heading)
            second_grade = route_probe._gradient(b.normal, heading)
            expected = (first_grade + second_grade) * .5 * distance_m
            if abs(rise - expected) > self.step + .012:
                return False
            if route_probe._forward_obstruction(self.probe, a, b, self.height, self.step):
                return False
        return True

    def _edge(self, first, second):
        if (key := tuple(sorted((first, second)))) in self.edges:
            return self.edges[key]
        a, ar = self._node(key[0])
        b, br = self._node(key[1])
        weight = None
        if a and b:
            du, dv = key[1][0] - key[0][0], key[1][1] - key[0][1]
            size = hypot(du * self.stride, dv * self.spacing)
            direction = self.heading * (du * self.stride / size) + self.across * (dv * self.spacing / size)
            side = Vector((-direction.y, direction.x, 0))
            for cell, hit in zip(key, (a, b)):
                section_key = cell, du, dv
                if section_key not in self.sections:
                    self.sections[section_key] = self._section(hit, side)
            start = self.sections[key[0], du, dv]
            end = self.sections[key[1], du, dv]
            if start and end and self._safe_move(start, end, direction, size):
                off_road = (2 - ar - br) if self.road_names or self.road_contains is not None else 0
                weight = size * (1 + .25 * off_road) + .10 * abs(a.point.z - b.point.z) * self.scale
        self.edges[key] = weight
        return weight

    def _estimate(self, cell):
        return hypot((self.goal[0] - cell[0]) * self.stride, cell[1] * self.spacing)

    def _line(self, first, second):
        """Check a short cut along its whole width before dropping grid turns."""
        heading = second - first
        heading.z = 0
        distance_m = heading.length * self.scale
        if distance_m < .001:
            return False
        heading.normalize()
        cross = Vector((-heading.y, heading.x, 0))
        count = ceil(distance_m / min(.20, self.spacing))
        previous = ()
        for index in range(count + 1):
            point = first.lerp(second, index / count)
            hit = self._floor(point, point.z, max(.48, self.step + .22), max(.74, self.step + .38))
            current = self._section(hit, cross) if hit else ()
            if not current or (previous and not self._safe_move(previous, current, heading, distance_m / count)):
                return False
            previous = current
        return True

    def _shape(self, cells):
        points = [self._node(cell)[0].point for cell in cells]
        points[0], points[-1] = self.original[0], self.original[-1]
        # Merge collinear cell runs, then drop short intermediate corners when
        # the replacement segment still clears the obstacle along both edges.
        turns = [points[0]]
        for index in range(1, len(cells) - 1):
            a, b, c = cells[index - 1:index + 2]
            if (b[0] - a[0], b[1] - a[1]) != (c[0] - b[0], c[1] - b[1]):
                turns.append(points[index])
        turns.append(points[-1])
        path = [turns[0]]
        for index, point in enumerate(turns[1:-1], 1):
            if not self._line(path[-1], turns[index + 1]):
                path.append(point)
        path.append(turns[-1])
        rounded = [path[0]]
        for before, corner, after in zip(path, path[1:], path[2:]):
            incoming = (corner - before).xy.length
            outgoing = (after - corner).xy.length
            trim = min(incoming * .36, outgoing * .36, self.width * .7 / self.scale)
            if trim * self.scale < .06:
                rounded.append(corner)
                continue
            first = corner.lerp(before, trim / incoming)
            last = corner.lerp(after, trim / outgoing)
            bend = tuple(first.lerp(corner, t).lerp(corner.lerp(last, t), t)
                         for t in (0., .33, .67, 1.))
            # Rounding cuts inside the turn. Keep the original corner if a
            # fence, drop, or other obstruction occupies that cut.
            if all(self._line(a, b) for a, b in pairwise(bend)):
                rounded.extend(bend)
            else:
                rounded.append(corner)
        return tuple((*rounded, path[-1]))

    def run(self):
        start = (0, 0)
        if not self._node(start)[0] or not self._node(self.goal)[0]:
            return None
        open_cells = [(self._estimate(start), 0., start)]
        costs = {start: 0.}
        parents = {}
        # The rectangle is local to the blocked span. The visit cap bounds
        # work even if a wall separates both anchors.
        limit = 2 + ceil(self.width / self.stride)
        visited = 0
        while open_cells and visited < _MAX_VISITS:
            _, cost, cell = heappop(open_cells)
            if cost > costs[cell]:
                continue
            if cell == self.goal:
                path = [cell]
                while cell != start:
                    cell = parents[cell]
                    path.append(cell)
                return self._shape(tuple(reversed(path)))
            visited += 1
            for dx, dy in _NEIGHBORS:
                adjacent = cell[0] + dx, cell[1] + dy
                if not (-limit <= adjacent[0] <= self.goal[0] + limit and abs(adjacent[1]) <= self.max_side):
                    continue
                weight = self._edge(cell, adjacent)
                if weight is None or cost + weight >= costs.get(adjacent, float('inf')):
                    continue
                costs[adjacent] = cost + weight
                parents[adjacent] = cell
                heappush(open_cells, (cost + weight + self._estimate(adjacent), cost + weight, adjacent))
        return None


def plan(context, points, result=None, *, target=None, road_names=(), road_contains=None,
         width_m=.8, height_m=1.7, step_m=.25, slope_deg=35.):
    """Replace the blocked part of a checked route, or return None if no local detour is safe.

    Supply recognized road names or a point predicate to favor existing paving.
    The replacement accommodates a small margin beyond the given character width.
    Select an issue with target to work on one named obstruction at a time.
    Other issues on the unchanged parts still appear in the returned report.
    """
    limits = dict(width_m=width_m, height_m=height_m, step_m=step_m, slope_deg=slope_deg)
    points = tuple(Vector(point) for point in points)
    result = result or route_probe.analyze(context, points, **limits)
    blocked = [issue for issue in result.issues if issue.kind in ('narrow', 'clearance')]
    if not blocked or (target is not None and target not in blocked):
        return None
    obstacle = target or next((issue for issue in blocked if issue.obstacle), blocked[0])
    start, end = obstacle.start_m, obstacle.end_m
    for issue in blocked:
        if issue.obstacle and obstacle.obstacle and issue.obstacle != obstacle.obstacle:
            continue
        if max(start - issue.end_m, issue.start_m - end) < max(.38, width_m * .75):
            start, end = min(start, issue.start_m), max(end, issue.end_m)
    if end - start > _MAX_BLOCK_M:
        return None
    probe = route_probe._Probe(context)
    stations = route_probe._stations(points, probe.scale, width_m)
    distances = tuple(station.distance_m for station in stations)
    length = distances[-1]
    checked_width = width_m + _MARGIN_M
    road_names = tuple(road_names)
    for pad in (max(.72, width_m * .8), max(1.45, width_m * 1.35)):
        left, right = max(0., start - pad), min(length, end + pad)
        original = _slice(stations, distances, left, right)
        if (original[-1] - original[0]).xy.length * probe.scale < .25:
            continue
        search = _Search(probe, original, checked_width, height_m, step_m, slope_deg, road_names, road_contains)
        bypass = search.run()
        if not bypass:
            continue
        verified = route_probe.analyze(context, bypass, **dict(limits, width_m=checked_width))
        if verified.issues:
            continue
        prefix = _slice(stations, distances, 0., left)
        suffix = _slice(stations, distances, right, length)
        proposed = (*prefix[:-1], *bypass, *suffix[1:])
        review = route_probe.analyze(context, proposed, **limits)
        if any(issue.start_m < left + verified.length_m + .02 and issue.end_m > left - .02
               for issue in review.issues):
            continue
        return Detour(proposed, original, bypass, review, checked_width, obstacle, road_names)
    return None
