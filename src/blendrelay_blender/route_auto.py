# SPDX-License-Identifier: GPL-3.0-or-later
"""Find an unambiguous crossing between an existing road and a fence."""

from math import atan2, ceil, cos, sin
import re

from mathutils import Vector

from . import road_detour_surface, route_probe, scatter_ground

FENCE_NAME = re.compile(
    r'篱笆|木篱|竹篱|围栏|栅栏|栅门|护栏|栏杆|\b(?:fence|railing|palisade|guardrail)\b', re.I)


def _section(samples, base, scale):
    middle = sum(samples, Vector((0, 0, 0))) / len(samples)
    xy = [(point.x - middle.x, point.y - middle.y) for point in samples]
    angle = .5 * atan2(2 * sum(x * y for x, y in xy), sum(x * x - y * y for x, y in xy))
    along = Vector((cos(angle), sin(angle), 0))
    across = Vector((-along.y, along.x, 0))
    offsets = [point - middle for point in samples]
    low, high = min(point.dot(along) for point in offsets), max(point.dot(along) for point in offsets)
    side_low = min(point.dot(across) for point in offsets)
    side_high = max(point.dot(across) for point in offsets)
    length, thickness = high - low, side_high - side_low
    if length * scale < .30 or thickness > length * .65 or thickness * scale > 1.5:
        return None
    middle += along * ((low + high) / 2) + across * ((side_low + side_high) / 2)
    middle.z = max(base, middle.z - .78 / scale)
    return middle, along, across, length, thickness


def _fence_sections(obj, probe):
    evaluated = obj.evaluated_get(probe.depsgraph)
    mesh = evaluated.data
    if not 3 <= len(mesh.vertices) <= 20_000:
        return ()
    matrix = evaluated.matrix_world
    points = [matrix @ vertex.co for vertex in mesh.vertices]
    base = min((matrix @ Vector(corner)).z for corner in evaluated.bound_box)
    whole = _section(points[::max(1, ceil(len(points) / 160))], base, probe.scale)
    if whole is not None:
        return (whole,)
    # An L-shaped fence has no single across direction. Try its own rails.
    rails = []
    for island in scatter_ground._islands(mesh):
        if len(island) < 4:
            continue
        samples = [points[index] for index in island[::max(1, ceil(len(island) / 160))]]
        section = _section(samples, base, probe.scale)
        if section and section[3] * probe.scale >= .48:
            rails.append(section)
    return tuple(sorted(rails, key=lambda section: section[3], reverse=True)[:16])


def _trial_pairs(context, probe, section, width_m, step_m):
    middle, along, across, length, thickness = section
    count = max(1, min(12, ceil(length * probe.scale / .55)))
    spacing = length / (count + 1)
    offsets = sorted(((index + 1) * spacing - length / 2 for index in range(count)), key=abs)
    for offset in offsets:
        center = middle + along * offset
        hit = probe.floor(center, center.z, rise_m=.45, drop_m=.8)
        if not hit or hit.kind != 'solid':
            continue
        center = hit.point
        source = road_detour_surface.recognize(context, (center,))
        if source is None or not source.contains(center):
            continue
        # Both ends must land on the same real road, with the obstruction in
        # between. A fence running along the road's edge fails this test.
        for metres in (max(.78, width_m * .87), max(1.24, width_m * 1.30), max(1.85, width_m * 1.70)):
            for angle in (0., .47, -.47, .85, -.85):
                direction = across * cos(angle) + along * sin(angle)
                distance = thickness / (2 * cos(angle)) + metres / probe.scale
                ends = [probe.floor(center + direction * (distance * sign), center.z,
                                    rise_m=max(.40, step_m + .10), drop_m=max(.50, step_m + .17))
                        for sign in (-1, 1)]
                if all(hit and hit.kind == 'solid' and source.contains(hit.point) for hit in ends):
                    yield ends[0].point, ends[1].point


def seed(context, limits):
    """Check an explicitly selected fence. A selected road alone has no route direction."""
    active = context.active_object
    if (active is None or active.type != 'MESH' or not FENCE_NAME.search(active.name.replace('_', ' '))
            or active not in tuple(getattr(context, 'selected_objects', ()) or ())):
        return None
    probe = route_probe._Probe(context)
    for section in _fence_sections(active, probe):
        for pair in _trial_pairs(context, probe, section, limits['width_m'], limits['step_m']):
            result = route_probe.analyze(context, pair, **limits)
            if any(issue.kind in {'narrow', 'clearance'} and issue.obstacle == active.name
                   for issue in result.issues):
                return pair
    return None
