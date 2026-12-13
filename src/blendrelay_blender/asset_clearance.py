# SPDX-License-Identifier: GPL-3.0-or-later
"""Remove objects and crop geometry occupying a selected building footprint."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import chain
import re

import bmesh
import bpy
from mathutils import Vector, geometry

from . import asset_placement, asset_selection, footprint_clip, game_assets, scatter_ground
from .localization import tr

_TERRAIN = re.compile(
    r'^(?:地形|山体|地表|地面(?:$|[ ·_.-])|terrain\b|landscape\b|'
    r'ground(?:$|[ ._-]*(?:plane|mesh|surface|base|\d+)(?:$|[ ._-])))', re.I)
_HOUSE_ATTACHMENT = re.compile(r'^(?:前门|后门|正门|门槛|门轴|门前石踏步|后门石踏步|front door|back door)', re.I)
_RENDERABLE = {'MESH', 'CURVE', 'SURFACE', 'FONT', 'META', 'CURVES', 'POINTCLOUD', 'VOLUME', 'GREASEPENCIL'}
_MAX_DETAIL = 6


@dataclass
class Clearance:
    scene: bpy.types.Scene
    layer: bpy.types.ViewLayer
    seed: bpy.types.Object
    foundation: bpy.types.Object
    hull: tuple
    min_z: float
    whole: list
    partial: dict
    trees: list
    trims: list
    review: list
    signature: tuple
    applied_trims: int = 0

    @property
    def has_changes(self):
        return bool(self.whole or self.partial or self.trims)


def _bounds(obj):
    corners = [obj.matrix_world @ Vector(co) for co in obj.bound_box]
    return tuple(Vector(extreme(co[i] for co in corners) for i in range(3)) for extreme in (min, max))


def _surface(obj):
    if obj.type != 'MESH' or not obj.data.polygons or abs(obj.matrix_world.to_3x3().determinant()) < 1e-12:
        return None
    matrix = obj.matrix_world
    inverse = matrix.inverted()
    direction = (inverse.to_3x3() @ Vector((0, 0, -1))).normalized()
    low, high = _bounds(obj)
    return obj, matrix, inverse, direction, low, high


def _project(surface, x, y):
    evaluated, matrix, inverse, down, low, high = surface
    if not (low.x <= x <= high.x and low.y <= y <= high.y):
        return None
    origin = inverse @ Vector((x, y, high.z + 1))
    hit, point, _, _ = evaluated.ray_cast(origin, down)
    return (matrix @ point).z if hit else None


def _building(context, seed):
    if root := game_assets.asset_root(seed):
        members = set(root.children_recursive)
        meshes = [obj for obj in members if obj.type == 'MESH' and not game_assets.is_generated_helper(obj)]
        foundation = game_assets.find_foundation(root, meshes)
        members.add(root)
    elif game_assets.eligible(seed):
        building = game_assets.infer(context, seed)
        foundation = building.foundation
        members = {part.object for part in building.members}
        members.update(candidate.object for candidate, _ in building.review if candidate.family == building.seed.family)
    else:
        raise ValueError('Select a building with an identifiable foundation.')
    if not foundation:
        raise ValueError('Select a building with an identifiable foundation.')
    family = foundation.family.casefold()
    for obj in context.view_layer.objects:
        if family and obj.name.casefold().startswith(family):
            tail = obj.name[len(family):].lstrip(' ·_.-')
            if _HOUSE_ATTACHMENT.match(tail):
                members.update((obj, *obj.children_recursive))
    return foundation.object, members


def _editable(obj):
    return obj.is_editable and not obj.library and not obj.override_library and len(obj.users_scene) == 1


def _trimmable(obj):
    return (obj.type == 'MESH' and _editable(obj) and not obj.particle_systems
            and not obj.animation_data and not obj.rigid_body and obj.instance_type == 'NONE'
            and not obj.modifiers and not obj.data.shape_keys
            and abs(obj.matrix_world.to_3x3().determinant()) > 1e-12
            and footprint_clip.supports_trimming(obj))


def _overlaps_bounds(low, high, footprint, min_z):
    base, top = footprint[-2:]
    return high.z >= min_z and all(low[i] <= top[i] and high[i] >= base[i] for i in (0, 1))


def _footprint_samples(footprint):
    low, high = footprint[-2:]
    return [(x, y) for i in range(11) for j in range(11)
            if _project(footprint, x := low.x + (high.x - low.x) * (i + .5) / 11,
                        y := low.y + (high.y - low.y) * (j + .5) / 11) is not None]


def _convex_outline(footprint):
    evaluated, matrix, *_ = footprint
    points = [(matrix @ vertex.co).xy for vertex in evaluated.data.vertices]
    hull = tuple(points[index] for index in geometry.convex_hull_2d(points))
    if len(hull) < 3:
        return ()
    hull_area = sum(a.cross(b) for a, b in zip(hull, hull[1:] + hull[:1]))
    if hull_area < 0:
        hull = hull[::-1]
        hull_area = -hull_area
    evaluated.data.calc_loop_triangles()
    projected = 0.0
    for triangle in evaluated.data.loop_triangles:
        a, b, c = (points[index] for index in triangle.vertices)
        projected += max(0, (b - a).cross(c - a))
    # A convex cutter would cover the courtyard of a concave foundation.
    return hull if abs(projected - hull_area) <= max(1e-6, hull_area * .002) else ()


def _inside(hull, point):
    point = point.xy
    return all((b - a).cross(point - a) >= -1e-6 for a, b in zip(hull, hull[1:] + hull[:1]))


def _verified_crown(stem, rings, units):
    if not 1 <= len(rings) <= len(scatter_ground._CROWN_LEVELS):
        return False
    ordered = sorted(rings, key=lambda ring: ring.tip)
    for levels in combinations(scatter_ground._CROWN_LEVELS, len(rings)):
        bases = [scatter_ground._ring_base(ring, stem, rim, tip, units)
                 for ring, (rim, tip) in zip(ordered, levels)]
        if all(z is not None for z in bases) and (max(bases) - min(bases)) * units <= .035:
            return True
    return False


def _grounded_trees(family, footprint, min_z, units):
    trunk = family[5]
    stems, _ = scatter_ground._stems(trunk, units)
    if not stems:
        return (), {}
    groups, ambiguous = scatter_ground._crown_matches(family, stems, units)
    matched, pieces = [], defaultdict(list)
    for index, stem in enumerate(stems):
        base = stem.base
        if (base.z + stem.height < min_z or _project(footprint, base.x, base.y) is None
                or index in ambiguous or len(groups[index]) != 1):
            continue
        kind, rings = next(iter(groups[index].items()))
        if kind == 4 or not _verified_crown(stem, rings, units):
            continue
        matched.append(base)
        pieces[trunk].append(stem.indices)
        pieces[family[kind]].extend(ring.indices for ring in rings)
    return matched, pieces


def inspect(context, seed):
    if seed is None or context.view_layer.objects.get(seed.name) != seed:
        raise ValueError('Select a building with an identifiable foundation.')
    context.view_layer.update()
    foundation, house = _building(context, seed)
    graph = context.evaluated_depsgraph_get()
    footprint = _surface(foundation.evaluated_get(graph))
    if not footprint:
        raise ValueError('Select a building with an identifiable foundation.')
    hull = _convex_outline(footprint)
    units = asset_placement.metres_per_unit(context.scene)
    visible = sorted((obj for obj in context.view_layer.objects if obj.visible_get(view_layer=context.view_layer)),
                     key=lambda obj: obj.name)
    protected_ground = [surface for obj in visible if _TERRAIN.search(obj.name.replace('_', ' '))
                        and (surface := _surface(obj.evaluated_get(graph)))]
    ground = [z for x, y in _footprint_samples(footprint)
              for surface in protected_ground if (z := _project(surface, x, y)) is not None]
    min_z = min(footprint[-2].z, min(ground, default=footprint[-2].z)) - .45 / units
    whole, trees, trims, review = [], [], [], []
    partial = defaultdict(list)
    seen_batches = set()
    for obj in visible:
        if (obj in house or game_assets.is_generated_helper(obj)
                or _TERRAIN.search(obj.name.replace('_', ' '))):
            continue
        instancer = obj.instance_type == 'COLLECTION' and obj.instance_collection is not None
        if obj.type not in _RENDERABLE and not instancer:
            continue
        evaluated = obj.evaluated_get(graph)
        if evaluated.type == 'MESH' and not evaluated.data.polygons:
            continue
        low, high = _bounds(evaluated)
        if instancer:
            # A collection instance has no base mesh to crop.
            points = [obj.matrix_world @ (member.matrix_world @ Vector(corner) - obj.instance_collection.instance_offset)
                      for member in obj.instance_collection.all_objects if member.type in _RENDERABLE
                      for corner in member.bound_box]
            if not points:
                continue
            low, high = (Vector(extreme(point[i] for point in points) for i in range(3))
                         for extreme in (min, max))
        if not _overlaps_bounds(low, high, footprint, min_z):
            continue
        can_trim = _trimmable(obj)
        if can_trim and scatter_ground.is_scatter_batch(obj) and obj not in seen_batches:
            try:
                family = scatter_ground._family(obj, context.view_layer)
            except ValueError:
                family = {}
            seen_batches.update(family.values())
            if family and all(_trimmable(member) and member not in house for member in family.values()):
                found, pieces = _grounded_trees(family, footprint, min_z, units)
                trees.extend(found)
                for member, islands in pieces.items():
                    partial[member].extend(islands)
        corners = [Vector((x, y)) for x in (low.x, high.x) for y in (low.y, high.y)]
        if hull and all(_inside(hull, point) for point in corners) and _editable(obj):
            whole.append(obj)
        elif hull and evaluated.type == 'MESH' and evaluated.data.polygons:
            if footprint_clip.crosses(evaluated, hull, min_z, high.z + 1):
                if can_trim:
                    trims.append((obj, high.z + 1))
                else:
                    review.append(obj.name)
        else:
            review.append(obj.name)
    for obj in whole:
        partial.pop(obj, None)
    signature = (
        scatter_ground._mesh_signature(foundation), tuple(tuple(point) for point in hull), min_z,
        tuple((obj.as_pointer(), tuple(tuple(row) for row in obj.matrix_world)) for obj in whole),
        tuple((scatter_ground._mesh_signature(obj), tuple(islands)) for obj, islands in partial.items()),
        tuple((scatter_ground._mesh_signature(obj), high_z) for obj, high_z in trims),
        tuple(review),
    )
    return Clearance(context.scene, context.view_layer, seed, foundation, hull, min_z, whole,
                     dict(partial), trees, trims, review, signature)


def _remove_islands(obj, islands):
    mesh = obj.data.copy()
    editable = bmesh.new()
    try:
        editable.from_mesh(mesh)
        editable.verts.ensure_lookup_table()
        vertices = [editable.verts[index] for index in chain.from_iterable(islands)]
        bmesh.ops.delete(editable, geom=vertices, context='VERTS')
        editable.to_mesh(mesh)
        mesh.update()
    except (RuntimeError, ValueError, TypeError, IndexError):
        bpy.data.meshes.remove(mesh)
        raise
    finally:
        editable.free()
    return mesh


def apply(context, preview):
    if context.scene != preview.scene or context.view_layer != preview.layer:
        raise ValueError('The footprint or nearby objects changed. Preview the clearance again.')
    plan = inspect(context, preview.seed)
    if plan.signature != preview.signature:
        raise ValueError('The footprint or nearby objects changed. Preview the clearance again.')
    copies = {}
    originals = {obj: obj.data for obj in (*plan.partial, *(obj for obj, _ in plan.trims))}
    hide = list(plan.whole)
    visibility = {obj: (obj.hide_viewport, obj.hide_render) for obj in (*hide, *originals)}
    removed = set()
    try:
        for obj, islands in plan.partial.items():
            copies[obj] = _remove_islands(obj, islands)
        for obj, high_z in plan.trims:
            source = copies.get(obj)
            if source is not None and not footprint_clip.crosses(obj, plan.hull, plan.min_z, high_z, mesh=source):
                continue
            clipped = footprint_clip.cut(obj, plan.hull, plan.min_z, high_z, mesh=source)
            if source is not None:
                removed.add(copies.pop(obj))
            if clipped is None:
                hide.append(obj)
            else:
                copies[obj] = clipped
            plan.applied_trims += 1
        for obj, mesh in copies.items():
            obj.data = mesh
        for obj in hide:
            obj.hide_viewport = True
            obj.hide_render = True
        context.view_layer.update()
    except (RuntimeError, ReferenceError, ValueError, TypeError, IndexError):
        for obj, original in originals.items():
            obj.data = original
        for obj, settings in visibility.items():
            obj.hide_viewport, obj.hide_render = settings
        removed.update(copies.values())
        raise
    finally:
        for mesh in removed:
            bpy.data.meshes.remove(mesh)
    return plan


class BR_OT_ClearAssetFootprint(bpy.types.Operator):
    bl_idname = 'blendrelay.clear_asset_footprint'
    bl_label = 'Clear Building Footprint'
    bl_description = 'Preview clearing other objects within the selected building foundation'
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        if context.mode == 'OBJECT' and asset_selection.selection_seed(context):
            return True
        cls.poll_message_set(tr('Select a building with an identifiable foundation.'))
        return False

    def invoke(self, context, _event):
        try:
            self._plan = inspect(context, asset_selection.selection_seed(context))
        except (ReferenceError, RuntimeError, ValueError) as error:
            game_assets.tool_report(self, context, tr(str(error)), 'WARNING')
            return {'CANCELLED'}
        plan = self._plan
        if not plan.has_changes and not plan.review:
            game_assets.tool_report(self, context, tr('The building footprint is clear.'))
            return {'FINISHED'}
        area = game_assets.asset_viewport(context)
        if area:
            graph = context.evaluated_depsgraph_get()
            bounds = asset_placement.preview_bounds(graph, (plan.foundation, *plan.whole))
            size = .22 / asset_placement.metres_per_unit(context.scene)
            markers = [(base - delta, base + delta) for base in plan.trees
                       for delta in (Vector((size, 0, 0)), Vector((0, size, 0)))]
            self._handle = bpy.types.SpaceView3D.draw_handler_add(
                asset_placement.draw_preview, (area.as_pointer(), context.scene.as_pointer(),
                                               markers, bounds, (Vector((0, 0, 0)),)), 'WINDOW', 'POST_VIEW')
            asset_placement._previews.add(self._handle)
            area.tag_redraw()
        return context.window_manager.invoke_props_dialog(
            self, width=450, title=tr(self.bl_label), confirm_text=tr('Apply Footprint Clearance'), translate=False)

    def draw(self, _context):
        plan = self._plan
        self.layout.label(text=plan.foundation.name, icon='OBJECT_DATA')
        if plan.whole:
            self.layout.label(text=tr('Will clear {count} objects wholly inside the footprint', count=len(plan.whole)))
        if plan.trees:
            self.layout.label(text=tr('Will clear {count} trees rooted inside the footprint', count=len(plan.trees)))
        if plan.trims:
            self.layout.label(text=tr('Will trim {count} meshes across the footprint boundary', count=len(plan.trims)))
        if plan.review:
            self.layout.label(text=tr('{count} overlaps need manual review', count=len(plan.review)), icon='INFO')
            for name in plan.review[:_MAX_DETAIL]:
                self.layout.label(text=name)
            if len(plan.review) > _MAX_DETAIL:
                self.layout.label(text=tr('And {count} more overlaps', count=len(plan.review) - _MAX_DETAIL))
        if not plan.has_changes:
            self.layout.label(text=tr('No objects are selected for clearance.'), icon='INFO')
        self.layout.label(text=tr('Keep the selected building, terrain and geometry outside the foundation.'))

    def cancel(self, context):
        asset_placement.remove_preview(getattr(self, '_handle', None))
        self._handle = None
        game_assets.redraw_review(self, context)

    def execute(self, context):
        self.cancel(context)
        preview = getattr(self, '_plan', None)
        if not preview:
            game_assets.tool_report(self, context, tr('Open the footprint clearance preview first.'), 'WARNING')
            return {'CANCELLED'}
        if not preview.has_changes:
            game_assets.tool_report(self, context, tr('No objects are selected for clearance.'), 'INFO')
            return {'CANCELLED'}
        try:
            plan = apply(context, preview)
        except (RuntimeError, ReferenceError, ValueError, TypeError, IndexError) as error:
            game_assets.tool_report(self, context, tr(str(error)), 'WARNING')
            return {'CANCELLED'}
        parts = [tr('Footprint cleared')]
        if plan.whole:
            parts.append(tr('Cleared {count} whole objects', count=len(plan.whole)))
        if plan.trees:
            parts.append(tr('Cleared {count} rooted trees', count=len(plan.trees)))
        if plan.applied_trims:
            parts.append(tr('Trimmed {count} intersecting meshes', count=plan.applied_trims))
        if plan.review:
            parts.append(tr('{count} overlaps need manual review', count=len(plan.review)))
        game_assets.tool_report(self, context, ' · '.join(parts))
        return {'FINISHED'}


def register():
    bpy.utils.register_class(BR_OT_ClearAssetFootprint)


def unregister():
    bpy.utils.unregister_class(BR_OT_ClearAssetFootprint)
