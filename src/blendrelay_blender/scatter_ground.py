# SPDX-License-Identifier: GPL-3.0-or-later
"""Ground the independently planted trees inside a baked scatter mesh."""

from array import array
from collections import Counter
from dataclasses import dataclass
from hashlib import blake2s
from itertools import chain
import re

import bpy
from mathutils import Vector
from mathutils.kdtree import KDTree

from . import game_assets

_BATCH_NAME = re.compile(r'^(?:散植批次|scatter batch)\s*([0-5])(?:\.\d{3,})?$', re.I)
_TERRAIN_NAME = re.compile(r'^(?:地形|山体地形|Terrain\b|Landscape\b)', re.I)
_WATER_NAME = re.compile(r'水面|水路|主河|支溪|溪水|\b(?:river|lake|water|pond)\b', re.I)
_WATER_DECORATION = re.compile(r'水面细流|水纹|水花|浪花|白沫|\b(?:foam|ripples?)\b', re.I)
_BACKUP_NAME = re.compile(r'备份|修整前|\b(?:backup|archive)\b', re.I)
_Z = Vector((0, 0, 1))
_CROWN_LEVELS = ((.23, .73), (.41, .86), (.58, 1.0))
_MAX_SHIFT_M = 2.5
_ROOT_EMBED_M = .16
EXPLICIT_DOWNWARD_REACH_M = 20.0
EXPLICIT_UPWARD_REACH_M = .12
_PLANTED_SUPPORT_RISE_M = .44


@dataclass(frozen=True)
class MeshMove:
    source: bpy.types.Object
    indices: tuple
    delta_z: float


@dataclass(frozen=True)
class TreeMove:
    moves: tuple
    base: Vector
    target: Vector


@dataclass(frozen=True)
class Issue:
    reason: str
    base: Vector


@dataclass(frozen=True)
class Plan:
    source: bpy.types.Object
    ground: tuple | None
    items: tuple
    total: int
    already: int
    skipped: int
    willow: int
    skip_reasons: tuple
    signature: tuple
    issues: tuple = ()

    @property
    def segments(self):
        return tuple((item.base, item.target) for item in self.items)


@dataclass(frozen=True)
class _Stem:
    indices: tuple
    base: Vector
    height: float
    lean: Vector
    footing: tuple


@dataclass(frozen=True)
class _Ring:
    indices: tuple
    center: Vector
    rim_z: float
    tip: float


def _batch_index(obj):
    match = _BATCH_NAME.fullmatch(obj.name) if obj and obj.type == 'MESH' else None
    return int(match[1]) if match else None


def is_scatter_batch(obj):
    return _batch_index(obj) is not None


def _family(obj, view):
    candidates = {}
    for member in set(chain.from_iterable(collection.objects for collection in obj.users_collection)):
        if (index := _batch_index(member)) is None or view.objects.get(member.name) != member:
            continue
        if index in candidates:
            raise ValueError('Multiple scatter meshes share a batch number.')
        candidates[index] = member
    if set(candidates) != set(range(6)):
        raise ValueError('The linked trunk and crown batches could not be identified.')
    return candidates


def _safe_mesh(obj):
    return (obj.data and obj.is_editable and obj.mode == 'OBJECT' and not obj.modifiers
            and not obj.data.shape_keys and not obj.constraints and not obj.animation_data
            and abs(obj.matrix_world.to_3x3().determinant()) > 1e-12)


def _islands(mesh):
    parent = list(range(len(mesh.vertices)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for edge in mesh.edges:
        first, second = edge.vertices
        parent[root(second)] = root(first)
    groups = {}
    for index in range(len(parent)):
        groups.setdefault(root(index), []).append(index)
    return tuple(tuple(indices) for indices in groups.values())


def _stems(obj, units, issues=None):
    points = tuple(obj.matrix_world @ vert.co for vert in obj.data.vertices)
    islands = _islands(obj.data)
    stems = []
    for indices in islands:
        if len(indices) == 10:
            levels = sorted((points[index] for index in indices), key=lambda value: value.z)
            bottom = sum(levels[:5], Vector()) / 5
            top = sum(levels[5:], Vector()) / 5
            height = top.z - bottom.z
            if (max(abs(point.z - bottom.z) for point in levels[:5]) * units <= .004
                    and max(abs(point.z - top.z) for point in levels[5:]) * units <= .004
                    and .5 <= height * units <= 12):
                lean = (top.xy - bottom.xy) / height
                if lean.length <= .2:
                    footing = tuple(bottom.lerp(point, .5) for point in levels[:5])
                    stems.append(_Stem(indices, bottom, height / .88, lean, footing))
                    continue
        if issues is not None:
            base = min((points[index] for index in indices), key=lambda point: point.z)
            issues.append(Issue('unrecognized_stem', base))
    return stems, len(islands)


def _cross(a, b):
    return a.x * b.y - a.y * b.x


def _rings(obj, units):
    points = tuple(obj.matrix_world @ vert.co for vert in obj.data.vertices)
    octagons = {min(poly.vertices): tuple(poly.vertices) for poly in obj.data.polygons if len(poly.vertices) == 8}
    for indices in _islands(obj.data):
        if len(indices) != 9:
            continue
        face = next((octagons[index] for index in indices if index in octagons), None)
        if face is None:
            continue
        tip, = set(indices) - set(face)
        rim = [points[index].xy for index in face]
        # Opposite pairs share the center even when each radius has been
        # randomized. Using the centroid would introduce a lateral bias.
        p, q = rim[0], rim[2]
        a, b = rim[4] - p, rim[6] - q
        determinant = _cross(a, b)
        if abs(determinant) * units ** 2 < 1e-6:
            continue
        center = p + a * (_cross(q - p, b) / determinant)
        if any(abs(_cross(center - rim[i], rim[i + 4] - rim[i])) * units
               > .05 * (rim[i + 4] - rim[i]).length for i in range(4)):
            continue
        yield _Ring(indices, center, sum(points[index].z for index in face) / len(face), points[tip].z)


def _ring_base(ring, stem, base_fraction, tip_fraction, units):
    base = ring.tip - stem.height * tip_fraction
    if abs(base - stem.base.z) * units > _MAX_SHIFT_M:
        return None
    if abs((ring.rim_z - base) / stem.height - base_fraction) > .05:
        return None
    # The saved meshes can be sheared with elevation. Compare the canopy
    # center against the stem axis at the ring's own height.
    projected_center = stem.base.xy + stem.lean * (ring.rim_z - base)
    if (projected_center - ring.center).length * units > .11:
        return None
    return base


def _crown_matches(family, stems, units):
    tree = KDTree(len(stems))
    for index, stem in enumerate(stems):
        tree.insert((stem.base.x, stem.base.y, 0), index)
    tree.balance()
    groups = [{} for _ in stems]
    ambiguous = set()
    for batch in range(5):
        for ring in _rings(family[batch], units):
            nearby = tree.find_range((ring.center.x, ring.center.y, 0), 1.3 / units)
            candidates = [index for _, index, _ in nearby
                          if any(_ring_base(ring, stems[index], rim, tip, units) is not None
                                 for rim, tip in _CROWN_LEVELS)]
            if len(candidates) > 1:
                ambiguous.update(candidates)
            elif candidates:
                groups[candidates[0]].setdefault(batch, []).append(ring)
    return groups, ambiguous


def is_water_surface(obj):
    return bool(_WATER_NAME.search(obj.name) and not _WATER_DECORATION.search(obj.name))


def _surface_targets(context, explicit_ground, exclusions):
    layer = context.view_layer
    depsgraph = context.evaluated_depsgraph_get()
    soil, water = [], []
    for obj in layer.objects:
        if (obj.type != 'MESH' or obj in exclusions or _BACKUP_NAME.search(obj.name)
                or _WATER_DECORATION.search(obj.name) or game_assets.is_generated_helper(obj)):
            continue
        if is_water_surface(obj):
            surfaces = water
        elif (_TERRAIN_NAME.search(obj.name) if explicit_ground is None else obj in explicit_ground):
            surfaces = soil
        else:
            continue
        if not obj.visible_get(view_layer=layer):
            continue
        evaluated = obj.evaluated_get(depsgraph)
        if not evaluated.data.polygons:
            continue
        matrix = evaluated.matrix_world.copy()
        if abs(matrix.to_3x3().determinant()) < 1e-12:
            continue
        inverse = matrix.inverted()
        local_down = inverse.to_3x3() @ -_Z
        corners = tuple(matrix @ Vector(corner) for corner in evaluated.bound_box)
        low = tuple(min(corner[axis] for corner in corners) for axis in range(3))
        high = tuple(max(corner[axis] for corner in corners) for axis in range(3))
        surfaces.append((evaluated, matrix, inverse, local_down, low, high))
    return soil, water


def _surfaces(context, explicit_ground, exclusions):
    soil, water = _surface_targets(context, explicit_ground, exclusions)
    if not soil:
        raise ValueError('Choose a visible terrain mesh for scatter grounding.')
    return soil, water


def water_surfaces(context, exclusions):
    return _surface_targets(context, (), exclusions)[1]


def _hits(surfaces, point, units, *, depth_m=_MAX_SHIFT_M, rise_m=_MAX_SHIFT_M, layers=False):
    start = point + _Z * (rise_m / units)
    distance = (rise_m + depth_m) / units
    for obj, matrix, inverse, down, low, high in surfaces:
        if not (low[0] <= point.x <= high[0] and low[1] <= point.y <= high[1]):
            continue
        origin = inverse @ start
        direction = down.normalized()
        remaining = distance * down.length
        step = .0005 * down.length / units
        transform_normal = inverse.to_3x3().transposed()
        tops = 0
        for _ in range(12 if layers else 1):
            hit, local, normal, _ = obj.ray_cast(origin, direction, distance=remaining)
            if not hit:
                break
            normal_z = (transform_normal @ normal).normalized().z
            yield (matrix @ local).z, normal_z
            if normal_z > .008:
                tops += 1
                if tops == 2:
                    break
            remaining -= (local - origin).length + step
            if remaining <= 0:
                break
            origin = local + direction * step


def _terrain_height(soil, water, base, units, *, depth_m=_MAX_SHIFT_M, rise_m=_MAX_SHIFT_M):
    # Classify any soil faces before choosing a contact. A closed surface can
    # have a bottom face below a valid top, while an underside above the first
    # usable top signals an overhang that a falling object could intersect.
    hits = tuple(_hits(soil, base, units, depth_m=depth_m, rise_m=rise_m, layers=True))
    heights = [(z, normal) for z, normal in hits if normal > .008]
    undersides = [z for z, normal in hits if normal < -.008]
    if not heights:
        return None, 'overhang' if any(z < base.z for z in undersides) else 'no_ground'
    height, normal_z = max(heights)
    if (height - min(z for z, _ in heights)) * units > .08:
        return None, 'ambiguous_ground'
    if any(height + .035 / units < ceiling < base.z for ceiling in undersides):
        return None, 'overhang'
    if submerged(water, Vector((base.x, base.y, height)), units):
        return None, 'submerged'
    return height, 'steep' if normal_z < .32 else ''


def submerged(water, point, units):
    """Check water all the way above a proposed contact, independent of soil search depth."""
    for surface in water:
        *_, high = surface
        rise = (high[2] - point.z) * units
        if rise > .02 and any((height - point.z) * units > .02 for height, _ in _hits(
                (surface,), point, units, depth_m=0, rise_m=rise + .001)):
            return True
    return False


def _root_height(soil, water, point, units, depth_m, rise_m):
    height, reason = _terrain_height(soil, water, point, units, rise_m=rise_m)
    if reason == 'no_ground' and depth_m > _MAX_SHIFT_M:
        return _terrain_height(soil, water, point, units, depth_m=depth_m, rise_m=rise_m)
    return height, reason


def _verified_footing(stem, soil_z, soil, water, units, depth_m, rise_m, *, steep=False):
    """Seat the inner cap on continuous ground and leave uncertain roots visible."""
    hits = [_root_height(soil, water, point, units, depth_m, rise_m) for point in stem.footing]
    for unsafe in ('submerged', 'ambiguous_ground', 'overhang'):
        if any(reason == unsafe for _, reason in hits):
            return None, unsafe
    if any(z is None for z, _ in hits):
        return None, 'uneven_ground'
    heights = [soil_z, *(z for z, _ in hits)]
    spread = (max(heights) - min(heights)) * units
    if spread > .40:
        return None, 'uneven_ground'
    current = stem.base.z
    # A tree already on the slope needs support at its core, not one high corner.
    contacts = sum(-.025 <= (z - current) * units <= .43 for z in heights)
    if contacts >= 4 and -.025 <= (soil_z - current) * units <= .35:
        return current, ''
    # Seat the whole, already matched tree without deeply embedding its uphill
    # side or moving it sideways. Only an even footprint can lift a buried stem.
    target = min(soil_z - _ROOT_EMBED_M / units, min(heights) - .035 / units)
    if (max(heights) - target) * units > .43 or (soil_z - target) * units > .35:
        return None, 'uneven_ground'
    shift = (target - current) * units
    if abs(shift) <= .025 or (shift > 0 and (steep or spread > .15)):
        return None, 'uneven_ground'
    return target, ''


def _mesh_signature(obj):
    locations = array('f', (0.0,)) * (len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get('co', locations)
    return (obj.as_pointer(), obj.data.as_pointer(), tuple(tuple(row) for row in obj.matrix_world),
            len(obj.data.edges), len(obj.data.polygons), blake2s(locations).digest())


def plan(context, obj, *, ground=None):
    """Preview independent stem/crown displacement without modifying the scene."""
    batch = _batch_index(obj)
    if batch is None or not obj.visible_get(view_layer=context.view_layer):
        raise ValueError('Select a visible scatter batch.')
    if batch == 4:
        raise ValueError('Elevated willow branches should stay attached to the main willow trunk.')
    family = _family(obj, context.view_layer)
    if any(not _safe_mesh(member) for member in family.values()):
        raise ValueError('Scatter grounding needs editable meshes without modifiers or shape keys.')
    context.view_layer.update()
    units = (max(context.scene.unit_settings.scale_length, 1e-6)
             if context.scene.unit_settings.system != 'NONE' else 1.0)
    explicit = (ground,) if isinstance(ground, bpy.types.Object) else tuple(ground) if ground is not None else None
    soil, water = _surfaces(context, explicit, set(family.values()))
    trunk = family[5]
    issues = []
    stems, island_count = _stems(trunk, units, issues if batch == 5 else None)
    if not stems and batch != 5:
        raise ValueError('No recognizable separate stems were found in this scatter batch.')
    matches, ambiguous = _crown_matches(family, stems, units) if stems else ((), set())

    items = []
    total = island_count - len(stems) if batch == 5 else 0
    depth_m = EXPLICIT_DOWNWARD_REACH_M if explicit is not None else _MAX_SHIFT_M
    lift_m = EXPLICIT_UPWARD_REACH_M if explicit is not None else _MAX_SHIFT_M
    # Read soil above a buried root, but cap any upward displacement separately.
    rise_m = _PLANTED_SUPPORT_RISE_M if explicit is not None else _MAX_SHIFT_M
    already, willow = 0, 0
    for index, (stem, crowns) in enumerate(zip(stems, matches)):
        if batch != 5 and batch not in crowns:
            continue
        total += 1
        if set(crowns) == {4} and index not in ambiguous:
            willow += 1
            continue
        if len(crowns) != 1 or index in ambiguous:
            issues.append(Issue('unmatched_crown', stem.base))
            continue
        kind, rings = next(iter(crowns.items()))
        if len(rings) != 3:
            issues.append(Issue('unmatched_crown', stem.base))
            continue
        bases = [_ring_base(ring, stem, rim, tip, units) for ring, (rim, tip) in
                 zip(sorted(rings, key=lambda ring: ring.tip), _CROWN_LEVELS)]
        if any(base is None for base in bases) or (max(bases) - min(bases)) * units > .035:
            issues.append(Issue('unmatched_crown', stem.base))
            continue
        crown_base = sum(bases) / 3
        soil_z, reason = _root_height(soil, water, stem.base, units, depth_m, rise_m)
        if soil_z is None:
            issues.append(Issue(reason, stem.base))
            continue
        new_z, footing_issue = _verified_footing(stem, soil_z, soil, water, units, depth_m, rise_m,
                                                steep=(reason == 'steep'))
        if new_z is None:
            issues.append(Issue(reason if footing_issue == 'uneven_ground' and reason else footing_issue, stem.base))
            continue
        stem_delta, crown_delta = new_z - stem.base.z, new_z - crown_base
        if not all(-depth_m <= delta * units <= lift_m for delta in (stem_delta, crown_delta)):
            issues.append(Issue('excess_shift', stem.base))
            continue
        moves = tuple(move for move in (
            MeshMove(trunk, stem.indices, stem_delta),
            MeshMove(family[kind], tuple(chain.from_iterable(ring.indices for ring in rings)), crown_delta),
        ) if abs(move.delta_z) * units > .025)
        if not moves:
            already += 1
            continue
        base = stem.base.copy()
        if moves[0].source != trunk:
            base.z = crown_base
        items.append(TreeMove(moves, base, Vector((base.x, base.y, new_z))))

    skip_reasons = tuple(sorted(Counter(issue.reason for issue in issues).items()))
    skipped = len(issues)
    signature = (tuple(_mesh_signature(family[index]) for index in range(6)),
                 tuple(tuple((move.source.as_pointer(), move.indices, round(move.delta_z, 6)) for move in item.moves)
                       for item in items), total, already, skip_reasons, willow,
                 tuple((issue.reason, tuple(round(value, 6) for value in issue.base)) for issue in issues))
    return Plan(obj, explicit, tuple(items), total, already, skipped, willow, skip_reasons, signature, tuple(issues))


def apply(context, proposed):
    """Verify the preview, then shift vertices in place or copy shared data."""
    checked = plan(context, proposed.source, ground=proposed.ground)
    if checked.signature != proposed.signature:
        raise ValueError('Scatter geometry or terrain changed after the preview. Run the tool again.')

    offsets_by_object = {}
    for item in checked.items:
        for move in item.moves:
            offsets_by_object.setdefault(move.source, []).append(move)

    touched = []
    try:
        for obj, moves in offsets_by_object.items():
            original = obj.data
            mesh = original.copy() if original.users > 1 or not original.is_editable else original
            before = {}
            touched.append((obj, original, mesh, before))
            inverse = obj.matrix_world.to_3x3().inverted()
            for move in moves:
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
        for obj, original, mesh, before in reversed(touched):
            if mesh == original:
                for index, original_coord in before.items():
                    mesh.vertices[index].co = original_coord
                mesh.update()
            else:
                if obj.data == mesh:
                    obj.data = original
                bpy.data.meshes.remove(mesh)
        raise
    return len(checked.items)
