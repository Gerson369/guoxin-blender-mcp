# SPDX-License-Identifier: GPL-3.0-or-later
"""Preview and clear decoration inside the selected building's footprint."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import chain
import re

import bmesh
import bpy
from mathutils import Vector

from . import asset_placement, asset_selection, game_assets, scatter_ground
from .localization import tr

_DECORATION = re.compile(
    r'草丛|草簇|杂草|灌木|矮树|松树|杉树|碎石|碎岩|小石块|'
    r'\b(?:grass|weeds?|shrub|bush|sapling|pine|pebbles?|debris)\b', re.I)
_ATTACHMENT = re.compile(r'树冠|树干|树枝|枝干|河柳|柳树|'
                         r'\b(?:trunk|crown|branch|willow)\b', re.I)
_TERRAIN = re.compile(r'^地形|^山体|^地表|\b(?:terrain|landscape|ground)\b', re.I)
_MAX_DETAIL = 6


@dataclass
class Clearance:
    scene: bpy.types.Scene
    layer: bpy.types.ViewLayer
    seed: bpy.types.Object
    foundation: bpy.types.Object
    whole: list
    partial: dict
    trees: list
    review: list
    signature: tuple

    @property
    def pieces(self):
        per_tree = 1 + len(scatter_ground._CROWN_LEVELS)
        return sum(len(islands) for islands in self.partial.values()) - len(self.trees) * per_tree


def _bounds(obj):
    corners = [obj.matrix_world @ Vector(co) for co in obj.bound_box]
    return tuple(Vector(extreme(co[i] for co in corners) for i in range(3)) for extreme in (min, max))


def _surface(obj, depsgraph):
    evaluated = obj.evaluated_get(depsgraph)
    if not evaluated.data.polygons or abs(evaluated.matrix_world.to_3x3().determinant()) < 1e-12:
        return None
    matrix = evaluated.matrix_world
    inverse = matrix.inverted()
    direction = (inverse.to_3x3() @ Vector((0, 0, -1))).normalized()
    low, high = _bounds(evaluated)
    return evaluated, matrix, inverse, direction, low, high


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
        meshes = [part.object for part in building.members]
        members = set(meshes)
        members.update(candidate.object for candidate, _ in building.review if candidate.family == building.seed.family)
    else:
        raise ValueError('Select a building with an identifiable foundation.')
    if not foundation:
        raise ValueError('Select a building with an identifiable foundation.')
    return foundation.object, members, max(_bounds(obj)[1].z for obj in meshes)


def _safe(obj):
    return (obj.is_editable and not obj.library and not obj.override_library and len(obj.users_scene) == 1
            and not obj.animation_data and not obj.constraints and not obj.rigid_body and not obj.particle_systems
            and not obj.children and not obj.parent and obj.instance_type == 'NONE'
            and scatter_ground._safe_mesh(obj))


def _intersects(low, high, footprint, ceiling, contact):
    base, top = footprint[-2:]
    return (high.z >= base.z - contact and low.z <= ceiling
            and all(low[i] <= top[i] and high[i] >= base[i] for i in (0, 1)))


def _footprint_samples(footprint):
    low, high = footprint[-2:]
    return [(x, y) for i in range(11) for j in range(11)
            if _project(footprint, x := low.x + (high.x - low.x) * (i + .5) / 11,
                        y := low.y + (high.y - low.y) * (j + .5) / 11) is not None]


def _overlapping_surface(obj, samples, footprint, ceiling, contact, depsgraph):
    surface = _surface(obj, depsgraph)
    if not surface or not _intersects(*surface[-2:], footprint, ceiling, contact):
        return False
    for x, y in samples:
        if (height := _project(surface, x, y)) is not None and footprint[-2].z - contact <= height <= ceiling:
            return True
    # Samples across the whole foundation can miss a slender object.
    center = (surface[-2] + surface[-1]) * .5
    return (_project(footprint, center.x, center.y) is not None
            and _project(surface, center.x, center.y) is not None)


def _scatter_parts(family, footprint, ceiling, units, contact):
    trunk = family[5]
    stems, _ = scatter_ground._stems(trunk, units)
    if not stems:
        return (), (), {}
    groups, ambiguous = scatter_ground._crown_matches(family, stems, units)
    matched, review, pieces = [], [], defaultdict(list)
    for index, stem in enumerate(stems):
        base = stem.base
        if (base.z > ceiling or base.z + stem.height < footprint[-2].z - contact
                or _project(footprint, base.x, base.y) is None):
            continue
        crowns = groups[index]
        if index in ambiguous or len(crowns) != 1:
            review.append(base)
            continue
        kind, rings = next(iter(crowns.items()))
        if kind == 4 or len(rings) != 3:
            review.append(base)
            continue
        ordered = sorted(rings, key=lambda ring: ring.tip)
        bases = [scatter_ground._ring_base(ring, stem, rim, tip, units)
                 for ring, (rim, tip) in zip(ordered, scatter_ground._CROWN_LEVELS)]
        if any(z is None for z in bases) or (max(bases) - min(bases)) * units > .035:
            review.append(base)
            continue
        matched.append(base)
        pieces[trunk].append(stem.indices)
        pieces[family[kind]].extend(ring.indices for ring in ordered)
    return matched, review, pieces


def inspect(context, seed):
    if seed is None or context.view_layer.objects.get(seed.name) != seed:
        raise ValueError('Select a building with an identifiable foundation.')
    context.view_layer.update()
    foundation, members, ceiling = _building(context, seed)
    graph = context.evaluated_depsgraph_get()
    footprint = _surface(foundation, graph)
    if not footprint:
        raise ValueError('Select a building with an identifiable foundation.')
    units = asset_placement.metres_per_unit(context.scene)
    contact = .45 / units
    samples = _footprint_samples(footprint)
    whole, trees, review = [], [], []
    partial = defaultdict(list)
    selectable = sorted(game_assets.selectable_asset_objects(context), key=lambda obj: obj.name)
    visited = set()
    for obj in selectable:
        if (obj in members or obj in visited or obj.type != 'MESH' or not obj.data.polygons
                or game_assets.is_generated_helper(obj) or _TERRAIN.search(obj.name)):
            continue
        if not _intersects(*_bounds(obj.evaluated_get(graph)), footprint, ceiling, contact):
            continue
        if scatter_ground.is_scatter_batch(obj):
            try:
                family = scatter_ground._family(obj, context.view_layer)
            except ValueError:
                review.append(obj.name)
                continue
            visited.update(family.values())
            if not all(_safe(member) for member in family.values()):
                review.append(obj.name)
                continue
            found, uncertain, pieces = _scatter_parts(family, footprint, ceiling, units, contact)
            trees.extend(found)
            for member, islands in pieces.items():
                partial[member].extend(islands)
            if uncertain:
                review.append(tr('{count} scatter trees need review', count=len(uncertain)))
            continue
        name = obj.name.replace('_', ' ')
        if (_DECORATION.search(name) and not _ATTACHMENT.search(name) and _safe(obj)
                and not game_assets.part_name(name)[1]):
            islands = scatter_ground._islands(obj.data)
            hits = []
            edge = False
            max_span = max((footprint[-1] - footprint[-2])[:2]) * .55
            for indices in islands:
                points = [obj.matrix_world @ obj.data.vertices[index].co for index in indices]
                low = Vector(tuple(min(point[i] for point in points) for i in range(3)))
                high = Vector(tuple(max(point[i] for point in points) for i in range(3)))
                center = (low + high) * .5
                if not _intersects(low, high, footprint, ceiling, contact):
                    continue
                if (max((high - low)[:2]) <= max_span
                        and _project(footprint, center.x, center.y) is not None):
                    hits.append(indices)
                else:
                    edge = True
            if hits and len(hits) == len(islands):
                whole.append(obj)
            elif hits:
                partial[obj].extend(hits)
            if edge and _overlapping_surface(obj, samples, footprint, ceiling, contact, graph):
                review.append(obj.name)
            continue
        if _overlapping_surface(obj, samples, footprint, ceiling, contact, graph):
            anchor = game_assets.asset_root(obj) or obj
            if anchor.name not in review:
                review.append(anchor.name)
            if anchor != obj:
                visited.update(anchor.children_recursive)
    signature = (
        scatter_ground._mesh_signature(foundation),
        tuple(scatter_ground._mesh_signature(obj) for obj in whole),
        tuple((scatter_ground._mesh_signature(obj), tuple(islands)) for obj, islands in partial.items()),
        tuple(review),
    )
    return Clearance(context.scene, context.view_layer, seed, foundation, whole, dict(partial), trees, review, signature)


def apply(context, preview):
    if context.scene != preview.scene or context.view_layer != preview.layer:
        raise ValueError('The footprint or nearby objects changed. Preview the clearance again.')
    plan = inspect(context, preview.seed)
    if plan.signature != preview.signature:
        raise ValueError('The footprint or nearby objects changed. Preview the clearance again.')
    copies = {}
    originals = {obj: obj.data for obj in plan.partial}
    visibility = {obj: (obj.hide_viewport, obj.hide_render) for obj in plan.whole}
    try:
        for obj, islands in plan.partial.items():
            mesh = obj.data.copy()
            copies[obj] = mesh
            editable = bmesh.new()
            try:
                editable.from_mesh(mesh)
                editable.verts.ensure_lookup_table()
                vertices = [editable.verts[index] for index in chain.from_iterable(islands)]
                bmesh.ops.delete(editable, geom=vertices, context='VERTS')
                editable.to_mesh(mesh)
                mesh.update()
            finally:
                editable.free()
        for obj, mesh in copies.items():
            obj.data = mesh
        for obj in plan.whole:
            obj.hide_viewport = True
            obj.hide_render = True
        context.view_layer.update()
    except (RuntimeError, ReferenceError, ValueError, TypeError, IndexError):
        for obj, original in originals.items():
            obj.data = original
        for obj, settings in visibility.items():
            obj.hide_viewport, obj.hide_render = settings
        for mesh in copies.values():
            bpy.data.meshes.remove(mesh)
        raise
    return plan


class BR_OT_ClearAssetFootprint(bpy.types.Operator):
    bl_idname = 'blendrelay.clear_asset_footprint'
    bl_label = 'Clear Building Footprint'
    bl_description = 'Preview removal of overlapping vegetation and loose decorations inside the building foundation'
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
        except (RuntimeError, ValueError) as error:
            game_assets.tool_report(self, context, tr(str(error)), 'WARNING')
            return {'CANCELLED'}
        plan = self._plan
        if not plan.whole and not plan.partial and not plan.review:
            game_assets.tool_report(self, context, tr('The building footprint is clear.'))
            return {'FINISHED'}
        area = game_assets.asset_viewport(context)
        if area:
            points = asset_placement.preview_bounds(context.evaluated_depsgraph_get(),
                                                    (plan.foundation, *plan.whole))
            size = .22 / asset_placement.metres_per_unit(context.scene)
            markers = [(base - delta, base + delta) for base in plan.trees
                       for delta in (Vector((size, 0, 0)), Vector((0, size, 0)))]
            self._handle = bpy.types.SpaceView3D.draw_handler_add(
                asset_placement.draw_preview, (area.as_pointer(), context.scene.as_pointer(),
                                               markers, points, (Vector((0, 0, 0)),)), 'WINDOW', 'POST_VIEW')
            asset_placement._previews.add(self._handle)
            area.tag_redraw()
        return context.window_manager.invoke_props_dialog(
            self, width=450, title=tr(self.bl_label), confirm_text=tr('Apply Footprint Clearance'), translate=False)

    def draw(self, _context):
        plan = self._plan
        self.layout.label(text=plan.foundation.name, icon='OBJECT_DATA')
        self.layout.label(text=tr('Will clear {objects} objects and {trees} scattered trees',
                                  objects=len(plan.whole), trees=len(plan.trees)))
        if plan.pieces:
            self.layout.label(text=tr('Will clear {count} connected vegetation pieces', count=plan.pieces))
        if plan.review:
            self.layout.label(text=tr('{count} overlaps need manual review', count=len(plan.review)), icon='INFO')
            for name in plan.review[:_MAX_DETAIL]:
                self.layout.label(text=name)
        self.layout.label(text=tr('Protected overlaps and the terrain stay in place.'))

    def cancel(self, context):
        asset_placement.remove_preview(getattr(self, '_handle', None))
        game_assets.redraw_review(self, context)

    def execute(self, context):
        self.cancel(context)
        preview = getattr(self, '_plan', None)
        if not preview:
            game_assets.tool_report(self, context, tr('Open the footprint clearance preview first.'), 'WARNING')
            return {'CANCELLED'}
        if not preview.whole and not preview.partial:
            game_assets.tool_report(self, context, tr('No removable decoration found. {count} overlaps need review.',
                                                     count=len(preview.review)), 'WARNING')
            return {'CANCELLED'}
        try:
            plan = apply(context, preview)
        except (RuntimeError, ReferenceError, ValueError, TypeError, IndexError) as error:
            game_assets.tool_report(self, context, tr(str(error)), 'WARNING')
            return {'CANCELLED'}
        game_assets.tool_report(self, context, tr('Footprint cleared · {objects} objects · {trees} scattered trees',
                                                 objects=len(plan.whole) + plan.pieces,
                                                 trees=len(plan.trees))
                               + (' · ' + tr('{count} overlaps need manual review', count=len(plan.review))
                                  if plan.review else ''), 'INFO')
        return {'FINISHED'}


def register():
    bpy.utils.register_class(BR_OT_ClearAssetFootprint)


def unregister():
    bpy.utils.unregister_class(BR_OT_ClearAssetFootprint)
