# SPDX-License-Identifier: GPL-3.0-or-later
"""Ground separate mesh units while preserving clear and ambiguous assemblies."""

from collections import Counter
from dataclasses import dataclass
import re

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import asset_check, game_assets, scatter_ground

# A named assembly has an existing intentional rigid placement path.
_ASSEMBLY = re.compile(
    r'房屋|屋顶|屋面|屋脊|建筑|民居|驿舍|牌楼|城墙|楼阁|地基|石基|房基|围墙|桥|台阶|门阶|楼梯|道路|地形|河床|水面|'
    r'\b(?:assembly|building|house|roof|foundation|wall|bridge|stairs?|steps?|road|terrain|landscape|water)\b',
    re.I,
)
_GROUND = re.compile(r'地形|地面|地表|岩地|土路|路面|场地|\b(?:terrain|ground|landscape|plane|floor|road)\b', re.I)
_NOT_GROUND = re.compile(
    r'屋顶|屋面|屋脊|墙壁|地板|楼板|房屋|民居|屋瓦|楼梯|脚手架|水面|水路|河流|备份|'
    r'\b(?:roof|wall|house|scaffold|water|river|backup)\b', re.I,
)
_Z = Vector((0, 0, 1))
_MAX_ISLANDS = 1800
_CONTACT_M = .035
_GROUND_TOLERANCE_M = .03


@dataclass(frozen=True)
class Move:
    indices: tuple
    delta_z: float
    base: Vector
    target: Vector


@dataclass(frozen=True)
class Issue:
    indices: tuple
    reason: str
    base: Vector


@dataclass(frozen=True)
class Plan:
    source: bpy.types.Object
    ground: tuple | None
    excluded: tuple
    items: tuple
    issues: tuple
    total: int
    already: int
    skipped: int
    skip_reasons: tuple
    signature: tuple

    @property
    def segments(self):
        return tuple((item.base, item.target) for item in self.items)


@dataclass
class _Island:
    indices: tuple
    low: Vector
    high: Vector
    faces: list


def is_candidate(obj):
    if obj is None or obj.type != 'MESH' or obj.data is None:
        return False
    owner = obj.parent or game_assets.asset_root(obj)
    return (owner is None and not obj.children and not game_assets.is_generated_helper(obj)
            and not asset_check.is_stair(obj) and not scatter_ground.is_scatter_batch(obj)
            and not _ASSEMBLY.search(obj.name.replace('_', ' ')))


def _parts(obj):
    coords = tuple(obj.matrix_world @ vertex.co for vertex in obj.data.vertices)
    parts = []
    vertex_part = [-1] * len(coords)
    for indices in scatter_ground._islands(obj.data):
        low = Vector(min(coords[index][axis] for index in indices) for axis in range(3))
        high = Vector(max(coords[index][axis] for index in indices) for axis in range(3))
        for index in indices:
            vertex_part[index] = len(parts)
        parts.append(_Island(indices, low, high, []))
    for face in obj.data.polygons:
        parts[vertex_part[face.vertices[0]]].faces.append(tuple(face.vertices))
    return coords, parts


def _extent(part, axis):
    return max(part.high[axis] - part.low[axis], 1e-8)


def _ownership(parts, units):
    """Join touching groups and hold back units whose projected sites conflict."""
    contact = _CONTACT_M / units
    parent = list(range(len(parts)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    possible = []
    supporting = {}
    by_x = sorted(range(len(parts)), key=lambda i: parts[i].low.x)
    for position, index in enumerate(by_x):
        a = parts[index]
        for cursor in range(position + 1, len(by_x)):
            other = by_x[cursor]
            b = parts[other]
            if b.low.x > a.high.x + contact:
                break
            xy = [min(a.high[axis], b.high[axis]) - max(a.low[axis], b.low[axis]) for axis in range(2)]
            if min(xy) < -contact:
                continue
            ratios = [xy[axis] / min(_extent(a, axis), _extent(b, axis)) for axis in range(2)]
            low_gap = min(a.high.z, b.high.z) - max(a.low.z, b.low.z)
            projected_conflict = min(ratios) >= .20
            side_contact = max(ratios) >= .25 and low_gap >= contact
            # Touching shells with narrow side faces and stack members both
            # stay together. A gap over a possible lower unit needs review.
            similar_neighbors = (side_contact and not projected_conflict
                                 and abs(a.low.z - b.low.z) <= contact
                                 and all(.80 <= _extent(a, axis) / _extent(b, axis) <= 1.25 for axis in range(3)))
            if similar_neighbors:
                possible.append((index, other))
            elif (a.faces and b.faces and low_gap >= -contact
                  and (projected_conflict or side_contact)):
                parent[root(other)] = root(index)
                if projected_conflict and abs(a.low.z - b.low.z) > 2 * contact:
                    lo, hi = (index, other) if a.low.z < b.low.z else (other, index)
                    supporting.setdefault(hi, []).append(lo)
            elif projected_conflict:
                possible.append((index, other))

    groups = {}
    for index in range(len(parts)):
        groups.setdefault(root(index), []).append(parts[index])
    ambiguous = {root(index) for first, second in possible if root(first) != root(second)
                 for index in (first, second)}
    # Distinct lower footholds may share a canopy or deck. Keep their geometry
    # together but don't pick a winning foothold on the user's behalf.
    for upper, lower in supporting.items():
        if len(lower) > 1 and not any(
            min(parts[a].high.x, parts[b].high.x) + contact >= max(parts[a].low.x, parts[b].low.x)
            and min(parts[a].high.y, parts[b].high.y) + contact >= max(parts[a].low.y, parts[b].low.y)
            for a in lower for b in lower if a != b
        ):
            ambiguous.add(root(upper))
    return tuple((tuple(group), index in ambiguous) for index, group in groups.items())


def _unit(group):
    ids = tuple(sorted(index for part in group for index in part.indices))
    low = Vector(min(part.low[axis] for part in group) for axis in range(3))
    high = Vector(max(part.high[axis] for part in group) for axis in range(3))
    return _Island(ids, low, high, [face for part in group for face in part.faces])


def _foot_samples(coords, unit, units):
    if not unit.faces:
        return []
    band = .05 / units
    bottom = tuple(coords[index] for index in unit.indices if coords[index].z <= unit.low.z + band)
    if not bottom:
        return []
    # The underside bounds, unlike the whole box, work for trees with broad
    # overhanging crowns and for rotated narrow pieces.
    low = [min(point[axis] for point in bottom) for axis in range(2)]
    high = [max(point[axis] for point in bottom) for axis in range(2)]
    faces = []
    index_map = {index: i for i, index in enumerate(unit.indices)}
    for face in unit.faces:
        faces.append(tuple(index_map[index] for index in face))
    bvh = BVHTree.FromPolygons([coords[index] for index in unit.indices], faces)
    samples = []
    for i in range(5):
        for j in range(5):
            x = low[0] + (high[0] - low[0]) * (i + .5) / 5
            y = low[1] + (high[1] - low[1]) * (j + .5) / 5
            origin = Vector((x, y, unit.low.z - band))
            hit = bvh.ray_cast(origin, _Z, 2 * band)[0]
            if hit is not None:
                samples.append(hit)
    if len(samples) >= 2:
        return samples
    # Open-bottom props and pointed rocks may expose no underside polygons.
    # Use actual low vertices, never the center of a hollow footprint.
    return bottom[::max(1, (len(bottom) + 11) // 12)]


def is_ground_surface(obj):
    name = obj.name.replace('_', ' ')
    return obj.type == 'MESH' and bool(_GROUND.search(name)) and not _NOT_GROUND.search(name)


def _floor_selection(context, explicit_ground, excluded):
    if explicit_ground is not None:
        return tuple(obj for obj in explicit_ground if obj not in excluded)
    return tuple(obj for obj in context.view_layer.objects
                 if obj not in excluded and is_ground_surface(obj))


def _change(coords, unit, soil, water, units, *, explicit=False):
    samples = _foot_samples(coords, unit, units)
    if not samples:
        return 0, 'no_footing'
    depth = scatter_ground.EXPLICIT_DOWNWARD_REACH_M if explicit else scatter_ground._MAX_SHIFT_M
    rise = scatter_ground.EXPLICIT_UPWARD_REACH_M if explicit else scatter_ground._MAX_SHIFT_M
    hits = [scatter_ground._terrain_height(soil, water, point, units, depth_m=depth, rise_m=rise) for point in samples]
    # Terrain ambiguities, water and steep ramps are kept for manual review.
    differences = [(z - point.z, reason) for point, (z, reason) in zip(samples, hits) if z is not None]
    if len(differences) < max(1, len(samples) * .70):
        missing = Counter(reason for z, reason in hits if z is None)
        return 0, missing.most_common(1)[0][0] if missing else 'no_ground'
    for rejected in ('submerged', 'ambiguous_ground', 'overhang'):
        if any(reason == rejected for _, reason in hits):
            return 0, rejected
    heights = [height for height, _ in differences]
    delta = max(heights)
    remain = sum(abs(height - delta) * units <= _GROUND_TOLERANCE_M for height in heights)
    if ((delta - min(heights)) * units > .065 or remain < len(samples) * .8):
        return 0, 'uneven_ground'
    if abs(delta) * units <= _GROUND_TOLERANCE_M:
        contact = sum(abs(height) * units <= _GROUND_TOLERANCE_M for height in heights)
        return (0, '') if contact >= len(samples) * .8 else (0, 'uneven_ground')
    if any(reason == 'steep' for _, reason in differences):
        return 0, 'steep'
    if not -depth <= delta * units <= rise:
        return 0, 'excess_shift'
    return delta, ''


def _make_plan(obj, ground, excluded, items, issues, total, already):
    reasons = tuple(sorted(Counter(issue.reason for issue in issues).items()))
    signature = (scatter_ground._mesh_signature(obj),
                 tuple((move.indices, round(move.delta_z, 6)) for move in items),
                 tuple((issue.indices, issue.reason) for issue in issues), total, already)
    return Plan(obj, ground, excluded, tuple(items), tuple(issues), total, already, len(issues), reasons, signature)


def plan(context, obj, *, ground=None, excluded=(), update=True):
    """Return a separate-unit plan, or None for intentional rigid placement."""
    if not is_candidate(obj):
        return None
    if not obj.visible_get(view_layer=context.view_layer):
        return None
    if update:
        context.view_layer.update()
    coords, parts = _parts(obj)
    if len(parts) < 2:
        return None
    explicit = (ground,) if isinstance(ground, bpy.types.Object) else tuple(ground) if ground is not None else None
    if len(parts) > _MAX_ISLANDS:
        base = obj.matrix_world.translation.copy()
        issue = Issue((), 'too_many_parts', base)
        return _make_plan(obj, explicit, tuple(excluded), (), (issue,), 1, 0)
    units = (max(context.scene.unit_settings.scale_length, 1e-6)
             if context.scene.unit_settings.system != 'NONE' else 1.0)
    groups = _ownership(parts, units)
    if len(groups) == 1 and not groups[0][1]:
        return None
    unsafe = (not scatter_ground._safe_mesh(obj) or any(obj.lock_location)
              or obj.rigid_body or obj.instance_type != 'NONE')
    exclude = {obj, *excluded}
    targets = _floor_selection(context, explicit, exclude)
    try:
        soil, water = scatter_ground._surfaces(context, targets, exclude) if targets and not unsafe else ((), ())
    except ValueError:
        soil, water = (), ()
    items, issues = [], []
    already = 0
    for group, ambiguous in groups:
        unit = _unit(group)
        base = (unit.high + unit.low) * .5
        base.z = unit.low.z
        if unsafe:
            delta, reason = 0, 'unsupported_mesh'
        elif ambiguous:
            delta, reason = 0, 'ambiguous_ownership'
        elif not soil:
            delta, reason = 0, 'no_ground'
        else:
            delta, reason = _change(coords, unit, soil, water, units, explicit=explicit is not None)
        if reason:
            issues.append(Issue(unit.indices, reason, base))
        elif delta:
            items.append(Move(unit.indices, delta, base, base + _Z * delta))
        else:
            already += 1
    return _make_plan(obj, explicit, tuple(excluded), items, issues, len(groups), already)


def apply(context, proposed):
    """Validate the preview and atomically apply its world-Z moves."""
    checked = plan(context, proposed.source, ground=proposed.ground, excluded=proposed.excluded)
    if checked is None or proposed.signature != checked.signature:
        raise ValueError('The ground changed after preview. Run the tool again.')
    if not checked.items:
        return 0
    obj = checked.source
    original = obj.data
    mesh = original.copy() if original.users > 1 or not original.is_editable else original
    before = {}
    try:
        inverse = obj.matrix_world.to_3x3().inverted()
        for move in checked.items:
            shift = inverse @ (_Z * move.delta_z)
            for index in move.indices:
                vertex = mesh.vertices[index]
                if mesh == original:
                    before[index] = vertex.co.copy()
                vertex.co += shift
        mesh.update()
        if mesh != original:
            obj.data = mesh
        context.view_layer.update()
    except Exception:
        if mesh == original:
            for index, coord in before.items():
                mesh.vertices[index].co = coord
            mesh.update()
        else:
            if obj.data == mesh:
                obj.data = original
            bpy.data.meshes.remove(mesh)
        raise
    return len(checked.items)
