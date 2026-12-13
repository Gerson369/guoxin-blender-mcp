# SPDX-License-Identifier: GPL-3.0-or-later
"""Preview and generate independent collision proxies and reduced mesh variants."""

from dataclasses import dataclass
from math import cos, radians, sin, tau
import re

import bmesh
import bpy
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector

from . import game_assets
from .localization import tr

MESH_KIND = game_assets.GENERATED_MESH_KIND
SOURCE_KEY = 'blendrelay_generated_from'
LOD_COLLECTION = 'BlendRelay LOD'
MAX_SOURCES = 120
MAX_TRIANGLES = 500_000
SMART_STATIC_TRIANGLES = 20_000
SMART_FITTED_PER_MESH = 6_000
MAX_CONVEX_VERTICES = 96
MIN_LOD_TRIANGLES = 48
PREVIEW_EDGES = 10_000
TRUNK = re.compile(r'树干|树身|河柳|松树|木棉|\b(?:tree|trunk|willow|pine)\b', re.IGNORECASE)
BOX_PROP = re.compile(r'木箱|板条箱|货箱|纸箱|\b(?:box|crate)\b', re.IGNORECASE)
FITTED = re.compile(r'坡道|道路|入户路|路面|岸路|接路|小径|栈道|码头|桥|楼梯|木梯|石阶|踏步|台阶|'
                    r'建筑|民居|驿舍|围墙|拱门|门框|楼板|'
                    r'\b(?:road|path|ramp|bridge|pier|boardwalk|walkway|stairs?|building|arch|doorway)\b',
                    re.IGNORECASE)

LANDSCAPE = re.compile(r'地形|山崖|山脊|断崖|\b(?:terrain|landscape|cliff)\b', re.IGNORECASE)
SCATTER = re.compile(r'散植批次|植被散布|\b(?:scatter(?:ed)?|foliage batch)\b', re.IGNORECASE)
NON_COLLIDING = re.compile(r'水面|水纹|水流|河水|主河|支溪|树冠|树叶|草丛|草贴片|逐列瓦垄|'
                           r'\b(?:water|river|foliage|grass)\b', re.IGNORECASE)

BOX_FACES = ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4),
             (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5))

_preview_handle = None
_preview_owner = None


@dataclass
class Generated:
    source: bpy.types.Object
    mesh: bpy.types.Mesh
    original_triangles: int
    triangles: int
    kind: str


def selected_meshes(context, *, selection=None, expand_parts=False):
    layer_objects = set(context.view_layer.objects)
    area = game_assets.asset_viewport(context)
    viewport = area.spaces.active if area else None
    sources = set()
    selected = getattr(context, 'selected_objects', ()) if selection is None else selection
    for obj in selected:
        if obj not in layer_objects:
            continue
        root = game_assets.asset_root(obj) if expand_parts else None
        if root and game_assets.part_name(obj.name)[1] not in {'movable', 'accessory'}:
            sources.update(root.children_recursive)
        elif obj.get(game_assets.ROOT_KEY) or obj.type == 'EMPTY':
            sources.update(obj.children_recursive)
        sources.add(obj)
    return tuple(sorted(
        (obj for obj in sources if obj in layer_objects and obj.type == 'MESH'
         and obj.data is not None and not obj.get(MESH_KIND)
         and obj.visible_get(view_layer=context.view_layer, viewport=viewport)),
        key=lambda obj: obj.name.casefold(),
    ))


def _bounds(coords):
    low = Vector(tuple(min(co[axis] for co in coords) for axis in range(3)))
    high = Vector(tuple(max(co[axis] for co in coords) for axis in range(3)))
    return low, high


def _box(coords):
    low, high = _bounds(coords)
    pad = max(.0001, max(high - low) * .0001)
    for axis in range(3):
        if high[axis] - low[axis] < pad:
            low[axis] -= pad * .5
            high[axis] += pad * .5
    vertices = [(high.x if bit & 1 else low.x,
                 high.y if bit & 2 else low.y,
                 high.z if bit & 4 else low.z) for bit in range(8)]
    return vertices, BOX_FACES


def _face_vertices(mesh):
    return {index for polygon in mesh.polygons for index in polygon.vertices}


def _separated_islands(mesh, indices):
    """Reject a single convex proxy when detached clusters would be filled in."""
    parents = {index: index for index in indices}

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for edge in mesh.edges:
        a, b = edge.vertices
        if a in parents and b in parents:
            parents[find(b)] = find(a)
    groups = {}
    for index in indices:
        groups.setdefault(find(index), []).append(mesh.vertices[index].co)
    if len(groups) < 2:
        return False
    if len(groups) > 16:
        return True
    bounds = [_bounds(coords) for coords in groups.values()]
    low, high = _bounds([co for pair in bounds for co in pair])
    margin = max(high - low) * .02
    touching = {0}
    frontier = [0]
    while frontier:
        i = frontier.pop()
        a, b = bounds[i]
        for j, (c, d) in enumerate(bounds):
            if j not in touching and all(a[k] <= d[k] + margin and c[k] <= b[k] + margin for k in range(3)):
                touching.add(j)
                frontier.append(j)
    return len(touching) != len(bounds)


def _box_like(points):
    if len(points) != 8:
        return False
    low, high = _bounds(points)
    tolerance = max(high - low) * .0001
    return len({tuple(abs(point[i] - high[i]) <= tolerance for i in range(3)) for point in points}) == 8 and all(
        all(min(abs(point[i] - low[i]), abs(point[i] - high[i])) <= tolerance for i in range(3)) for point in points
    )


def _convex(coords):
    bm = bmesh.new()
    try:
        for coord in coords:
            bm.verts.new(coord)
        low, high = _bounds(coords)
        tolerance = max(1e-7, max(high - low) * 1e-6)
        if min(high - low) <= tolerance:
            return _box(coords)
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=tolerance)
        if len(bm.verts) < 4:
            return _box(coords)
        hull = bmesh.ops.convex_hull(bm, input=list(bm.verts), use_existing_faces=False)
        faces = [element for element in hull['geom'] if isinstance(element, bmesh.types.BMFace)]
        used = {vertex for face in faces for vertex in face.verts}
        if not 4 <= len(used) <= MAX_CONVEX_VERTICES or not faces:
            return None
        ordered = sorted(used, key=lambda vertex: tuple(vertex.co))
        indices = {vertex: index for index, vertex in enumerate(ordered)}
        local_faces = [tuple(indices[vertex] for vertex in face.verts) for face in faces]
        if len(faces) < 4 or any(not edge.is_manifold for face in faces for edge in face.edges):
            return _box(coords)
        return [tuple(vertex.co) for vertex in ordered], local_faces
    finally:
        bm.free()


def _trunk(coords):
    low, high = _bounds(coords)
    height = high.z - low.z
    if height < .001:
        return _box(coords)
    base = [co for co in coords if co.z <= low.z + height * .22]
    base_low, base_high = _bounds(base)
    center = (base_high + base_low) * .5
    radius_x = max((base_high.x - base_low.x) * .5, height * .025)
    radius_y = max((base_high.y - base_low.y) * .5, height * .025)
    # A recognisable trunk mesh gets its full height. On a complete tree the
    # proxy covers the lower stem instead of blocking the canopy.
    top = min(high.z, low.z + height * .58) if (
        high.x - low.x > radius_x * 4 or high.y - low.y > radius_y * 4
    ) else high.z
    sides = 6
    vertices = [(center.x + radius_x * cos(i * tau / sides),
                 center.y + radius_y * sin(i * tau / sides), z)
                for z in (low.z, top) for i in range(sides)]
    faces = [tuple(reversed(range(sides))), tuple(range(sides, 2 * sides))]
    faces += [(i, (i + 1) % sides, sides + (i + 1) % sides, sides + i) for i in range(sides)]
    return vertices, faces


def _mode_for(obj, mode):
    if mode != 'AUTO':
        return mode
    name = obj.name.replace('_', ' ')
    if TRUNK.search(name):
        return 'TRUNK'
    if game_assets.asset_root(obj) or FITTED.search(name) or game_assets.part_name(obj.name)[1]:
        return 'FITTED'
    if BOX_PROP.search(name):
        return 'BOX'
    return 'CONVEX'


def _deforming(obj):
    return obj.data.shape_keys is not None or obj.find_armature() is not None


def _remove_mesh(mesh):
    if mesh and mesh.users == 0:
        bpy.data.meshes.remove(mesh)


def _remove_prepared(prepared):
    for result in prepared:
        _remove_mesh(result.mesh)


def _make_collision(context, source, kind, budget):
    evaluated = source.evaluated_get(context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        if not mesh or not mesh.polygons:
            return None
        mesh.calc_loop_triangles()
        count = len(mesh.loop_triangles)
        if count > budget:
            return None
        if kind == 'FITTED':
            vertices = [vertex.co.copy() for vertex in mesh.vertices]
            faces = [tuple(tri.vertices) for tri in mesh.loop_triangles]
        else:
            indices = _face_vertices(mesh)
            if _separated_islands(mesh, indices):
                return None
            points = [mesh.vertices[index].co.copy() for index in sorted(indices)]
            if kind != 'TRUNK' and _box_like(points):
                kind = 'BOX'
            if kind == 'TRUNK':
                vertices, faces = _trunk(points)
            elif kind == 'CONVEX':
                geometry = _convex(points)
                if geometry is None:
                    return None
                vertices, faces = geometry
            else:
                vertices, faces = _box(points)
    finally:
        evaluated.to_mesh_clear()
    proxy = bpy.data.meshes.new('BlendRelay collision')
    try:
        proxy.from_pydata(vertices, [], faces)
        proxy.update()
        proxy.calc_loop_triangles()
        return Generated(source, proxy, count, len(proxy.loop_triangles), kind)
    except Exception:
        _remove_mesh(proxy)
        raise


def _keeps_outline(source_mesh, lod_mesh):
    low, high = _bounds([vertex.co for vertex in source_mesh.vertices])
    other_low, other_high = _bounds([vertex.co for vertex in lod_mesh.vertices])
    span = high - low
    return all(max(abs(low[axis] - other_low[axis]), abs(high[axis] - other_high[axis]))
               <= max(span[axis] * .04, max(span) * .008, 1e-6) for axis in range(3))


def _make_lod(context, source, ratio, budget, *, smart):
    graph = context.evaluated_depsgraph_get()
    evaluated = source.evaluated_get(graph)
    evaluated.data.calc_loop_triangles()
    count = len(evaluated.data.loop_triangles)
    if count < (MIN_LOD_TRIANGLES if smart else 8) or count > budget:
        return None, 0
    structural = smart and _mode_for(source, 'AUTO') == 'FITTED'
    if smart and not structural and _separated_islands(evaluated.data, _face_vertices(evaluated.data)):
        return None, count
    work_mesh = bpy.data.meshes.new_from_object(evaluated, preserve_all_data_layers=True, depsgraph=graph)
    work = None
    lod = None
    try:
        for index, slot in enumerate(evaluated.material_slots):
            if index < len(work_mesh.materials) and slot.link == 'OBJECT':
                work_mesh.materials[index] = slot.material.original if slot.material else None
        work = bpy.data.objects.new('BlendRelay temporary LOD mesh', work_mesh)
        context.scene.collection.objects.link(work)
        modifier = work.modifiers.new('BlendRelay reduction', 'DECIMATE')
        if structural:
            # Keep openings, hard corners and UV/material borders on walls and walkways.
            modifier.decimate_type = 'DISSOLVE'
            modifier.angle_limit = radians(4)
            modifier.delimit = {'NORMAL', 'MATERIAL', 'SEAM', 'SHARP', 'UV'}
        else:
            floor = .68 if count < 400 else .55 if count < 2000 else .40
            modifier.ratio = max(ratio, floor) if smart else ratio
            modifier.use_collapse_triangulate = True
        context.view_layer.update()
        graph = context.evaluated_depsgraph_get()
        lod = bpy.data.meshes.new_from_object(work.evaluated_get(graph), preserve_all_data_layers=True, depsgraph=graph)
        lod.calc_loop_triangles()
        triangles = len(lod.loop_triangles)
        worthwhile = count - triangles >= max(12, count * .12) if smart else triangles < count
        if triangles and worthwhile and (not smart or _keeps_outline(work_mesh, lod)):
            result = Generated(source, lod, count, triangles, 'LOD')
            lod = None
            return result, count
        return None, count
    finally:
        if work:
            bpy.data.objects.remove(work, do_unlink=True)
        _remove_mesh(work_mesh)
        _remove_mesh(lod)


def prepare(context, sources, *, mode=None, include_doors=False, ratio=.45, smart=False):
    if not sources:
        raise ValueError(tr('Select one or more visible meshes or an asset root.'))
    if len(sources) > MAX_SOURCES:
        raise ValueError(tr('Too many objects selected. Generate meshes in smaller batches.'))
    prepared, skipped = [], 0
    budget = SMART_STATIC_TRIANGLES if mode == 'AUTO' else MAX_TRIANGLES
    try:
        for source in sources:
            name = source.name.replace('_', ' ')
            landscape = LANDSCAPE.search(name)
            movable = game_assets.part_name(source.name)[1] == 'movable'
            if _deforming(source) or SCATTER.search(name):
                skipped += 1
                continue
            if mode is None:
                if movable or source.animation_data or source.constraints or (
                    smart and (landscape or NON_COLLIDING.search(name))
                ):
                    skipped += 1
                    continue
                result, cost = _make_lod(context, source, ratio, budget, smart=smart)
                budget -= cost
            else:
                if (any(child.get(MESH_KIND) == 'COLLISION' for child in source.children)
                        or (landscape and mode != 'FITTED')
                        or (mode == 'AUTO' and NON_COLLIDING.search(name))
                        or (not include_doors and movable)):
                    skipped += 1
                    continue
                kind = _mode_for(source, mode)
                limit = min(budget, SMART_FITTED_PER_MESH) if mode == 'AUTO' and kind == 'FITTED' else (
                    budget if kind == 'FITTED' else MAX_TRIANGLES)
                result = _make_collision(context, source, kind, limit)
            if result is None:
                skipped += 1
                continue
            prepared.append(result)
            if result.kind == 'FITTED':
                budget -= result.triangles
        return prepared, skipped
    except Exception:
        _remove_prepared(prepared)
        raise


def _safe_name(base, suffix):
    number = 1
    while True:
        ending = suffix if number == 1 else f'_{number}{suffix}'
        budget = 63 - len(ending.encode('utf-8'))
        name = base.encode('utf-8')[:budget].decode('utf-8', errors='ignore') + ending
        if bpy.data.objects.get(name) is None:
            return name
        number += 1


def _visible_collections(root):
    if root.visible_get():
        yield root.collection
        for child in root.children:
            yield from _visible_collections(child)


def create_helpers(context, prepared, *, ratio=.45):
    visible = set(_visible_collections(context.view_layer.layer_collection))
    created = []
    lods = []
    lod_collection = None
    new_collection = False
    try:
        for result in prepared:
            source = result.source
            if result.kind == 'LOD':
                if lod_collection is None:
                    lod_collection = next((c for c in context.scene.collection.children
                                           if c.get(MESH_KIND) == 'LOD_COLLECTION' and c.is_editable), None)
                    if lod_collection is None:
                        lod_collection = bpy.data.collections.new(LOD_COLLECTION)
                        new_collection = True
                        lod_collection[MESH_KIND] = 'LOD_COLLECTION'
                        context.scene.collection.children.link(lod_collection)
                fraction = ratio if ratio is not None else result.triangles / result.original_triangles
                suffix = f'_LOD_{round(fraction * 100)}'
                destination = lod_collection
            else:
                # Godot GLB import uses the final node-name token to replace
                # collision-only meshes with static collision nodes.
                suffix = '_collision-colonly' if result.kind == 'FITTED' else '_collision-convcolonly'
                destination = next((c for c in source.users_collection if c.is_editable and c in visible),
                                   context.scene.collection)
            name = _safe_name(source.name, suffix)
            obj = bpy.data.objects.new(name, result.mesh)
            created.append(obj)
            obj.data.name = name
            obj[MESH_KIND] = 'LOD' if result.kind == 'LOD' else 'COLLISION'
            obj[SOURCE_KEY] = source.name
            obj.display_type = 'WIRE'
            obj.hide_render = True
            destination.objects.link(obj)
            if result.kind == 'LOD':
                obj.matrix_world = source.matrix_world.copy()
                lods.append(obj)
            else:
                obj.parent = source
                obj.matrix_parent_inverse = Matrix.Identity(4)
                obj.matrix_basis = Matrix.Identity(4)
                obj.show_in_front = True
        context.view_layer.update()
        for obj in lods:
            if context.view_layer.objects.get(obj.name) is not None:
                obj.hide_set(True, view_layer=context.view_layer)
        return created
    except Exception:
        for obj in reversed(created):
            bpy.data.objects.remove(obj, do_unlink=True)
        if new_collection and lod_collection is not None:
            bpy.data.collections.remove(lod_collection)
        raise


def _preview_lines(prepared):
    edges = sum(len(result.mesh.edges) for result in prepared)
    step = max(1, (edges + PREVIEW_EDGES - 1) // PREVIEW_EDGES)
    lines = []
    for result in prepared:
        matrix = result.source.matrix_world
        vertices = result.mesh.vertices
        for edge_index in range(0, len(result.mesh.edges), step):
            edge = result.mesh.edges[edge_index]
            lines.extend(matrix @ vertices[index].co for index in edge.vertices)
    return lines


def _render_preview(operator, area_id, scene):
    context = bpy.context
    if not context.area or context.area.as_pointer() != area_id or context.scene != scene:
        return
    lines = getattr(operator, '_lines', ())
    if not lines:
        return
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    depth = gpu.state.depth_test_get()
    gpu.state.depth_test_set('NONE')
    try:
        shader.bind()
        shader.uniform_float('color', (.33, .86, 1, .85))
        batch_for_shader(shader, 'LINES', {'pos': lines}).draw(shader)
    finally:
        gpu.state.depth_test_set(depth)


@bpy.app.handlers.persistent
def stop_preview(*_args):
    global _preview_handle, _preview_owner
    if _preview_handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_preview_handle, 'WINDOW')
        _preview_handle = None
    _preview_owner = None


def _refresh(operator, context):
    if not hasattr(operator, '_source_refs'):
        return
    operator._refresh_preview(context)
    game_assets.redraw_review(operator, context)


class _GenerateMesh:
    bl_options = {'UNDO'}
    is_lod = False

    @classmethod
    def poll(cls, context):
        if context.mode != 'OBJECT' or not getattr(context, 'selected_objects', ()):
            cls.poll_message_set(tr('Select one or more visible meshes or an asset root.'))
            return False
        return True

    def _smart_lod(self):
        # Previously saved scripts may supply only a triangle ratio.
        return self.adaptive and (self.properties.is_property_set('adaptive')
                                  or not self.properties.is_property_set('ratio'))

    def _selected(self, context):
        expand = self._smart_lod() if self.is_lod else self.mode == 'AUTO'
        return selected_meshes(context, selection=getattr(self, '_source_refs', None), expand_parts=expand)

    def _prepare(self, context, sources):
        if self.is_lod:
            return prepare(context, sources, ratio=self.ratio, smart=self._smart_lod())
        return prepare(context, sources, mode=self.mode, include_doors=self.include_doors)

    def _empty_result_message(self, sources):
        if self.is_lod and self._smart_lod():
            return tr('Smart LOD found no mesh it could simplify safely. The originals are unchanged.')
        if not self.is_lod and sources and all(
            any(child.get(MESH_KIND) == 'COLLISION' for child in source.children)
            for source in sources
        ):
            return tr('The selected meshes already have generated collision.')
        return tr('No eligible mesh could be generated.')

    def _refresh_preview(self, context):
        self._lines = []
        self._skipped = self._old = self._new = self._count = 0
        self._warning = ''
        prepared = ()
        try:
            sources = self._selected(context)
            prepared, self._skipped = self._prepare(context, sources)
            self._count = len(prepared)
            if not self._count:
                self._warning = self._empty_result_message(sources)
            self._old = sum(result.original_triangles for result in prepared)
            self._new = sum(result.triangles for result in prepared)
            self._lines = _preview_lines(prepared)
        except (RuntimeError, ValueError, TypeError, ReferenceError) as error:
            self._warning = str(error)
        finally:
            _remove_prepared(prepared)

    def invoke(self, context, _event):
        global _preview_handle, _preview_owner
        self._source_refs = tuple(context.selected_objects)
        if not self._selected(context):
            game_assets.tool_report(self, context, tr('Select one or more visible meshes or an asset root.'), 'WARNING')
            return {'CANCELLED'}
        stop_preview()
        self._refresh_preview(context)
        if area := game_assets.asset_viewport(context):
            _preview_handle = bpy.types.SpaceView3D.draw_handler_add(
                _render_preview, (self, area.as_pointer(), context.scene), 'WINDOW', 'POST_VIEW')
            _preview_owner = self
            area.tag_redraw()
        return context.window_manager.invoke_props_dialog(
            self, width=475, title=tr(self.bl_label), confirm_text=tr('Generate Meshes'), translate=False)

    def _draw_result(self, layout):
        if self._warning:
            layout.label(text=self._warning, icon='ERROR')
        elif self._count:
            layout.label(text=tr('{count} meshes · Triangles: {before} → {after}',
                                  count=self._count, before=self._old, after=self._new), icon='MESH_DATA')
            layout.label(text=tr('Blue wireframe previews the generated geometry.'), icon='INFO')
        else:
            layout.label(text=tr('No eligible mesh could be generated.'), icon='INFO')
        if self._skipped:
            layout.label(text=tr('{count} objects skipped', count=self._skipped), icon='INFO')

    def cancel(self, context):
        if _preview_owner == self:
            stop_preview()
            game_assets.redraw_review(self, context)

    def execute(self, context):
        self.cancel(context)
        prepared = ()
        try:
            sources = self._selected(context)
            prepared, skipped = self._prepare(context, sources)
            if not prepared:
                game_assets.tool_report(self, context, self._empty_result_message(sources), 'WARNING')
                return {'CANCELLED'}
            if self.is_lod:
                generated = create_helpers(context, prepared, ratio=None if self._smart_lod() else self.ratio)
            else:
                generated = create_helpers(context, prepared)
        except (RuntimeError, ValueError, TypeError, ReferenceError) as error:
            game_assets.tool_report(self, context, str(error), 'ERROR')
            return {'CANCELLED'}
        finally:
            _remove_prepared(prepared)
        message = tr('Generated {count} meshes', count=len(generated))
        if skipped:
            message += ' · ' + tr('{count} objects skipped', count=skipped)
        game_assets.tool_report(self, context, message)
        return {'FINISHED'}


class BR_OT_GenerateCollision(_GenerateMesh, bpy.types.Operator):
    bl_idname = 'blendrelay.generate_collision'
    bl_label = 'Generate Collision'
    bl_description = 'Preview a separate Godot collision mesh for the selected game assets'

    mode: bpy.props.EnumProperty(
        name='Collision Preset', update=_refresh, default='AUTO', options={'SKIP_SAVE'},
        items=(
            ('AUTO', 'Automatic', 'Match the selected asset to a simple or fitted collider'),
            ('BOX', 'Box Proxy', 'A simple box for crates and small props'),
            ('CONVEX', 'Convex Proxy', 'A tight hull for a single compact prop'),
            ('TRUNK', 'Trunk Proxy', 'A narrow convex proxy following the lower tree trunk'),
            ('FITTED', 'Fitted Static Mesh', 'Triangulate static walkable surfaces while keeping existing openings'),
        ),
    )
    include_doors: bpy.props.BoolProperty(name='Include Door and Window Leaves', default=False, update=_refresh,
                                        options={'SKIP_SAVE'})

    def draw(self, _context):
        layout = self.layout
        layout.prop(self, 'mode')
        layout.prop(self, 'include_doors')
        self._draw_result(layout)
        layout.label(text=tr('Openings follow the source geometry in fitted mode.'), icon='INFO')
        layout.label(text=tr('Detached parts are skipped for convex proxies.'), icon='INFO')
        if self.mode == 'AUTO':
            layout.label(text=tr('Automatic mode skips large terrain and scatter batches.'), icon='INFO')


class BR_OT_GenerateLOD(_GenerateMesh, bpy.types.Operator):
    bl_idname = 'blendrelay.generate_lod'
    bl_label = 'Generate LOD'
    bl_description = 'Preview a reduced static mesh variant and keep the original asset'
    is_lod = True

    adaptive: bpy.props.BoolProperty(name='Smart LOD Budget', default=True, update=_refresh,
                                     options={'SKIP_SAVE'})
    ratio: bpy.props.FloatProperty(name='Triangle Ratio', default=.45, min=.05, max=.95, subtype='FACTOR',
                                  update=_refresh, options={'SKIP_SAVE'})

    def draw(self, _context):
        layout = self.layout
        layout.prop(self, 'adaptive')
        if self.adaptive:
            layout.label(text=tr('Preserves structural edges and skips very simple meshes.'), icon='INFO')
        else:
            layout.prop(self, 'ratio')
        self._draw_result(layout)
        layout.label(text=tr('Saved variants appear hidden in the BlendRelay LOD collection.'),
                     icon='OUTLINER_COLLECTION')


_CLASSES = (BR_OT_GenerateCollision, BR_OT_GenerateLOD)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.app.handlers.load_pre.append(stop_preview)


def unregister():
    if stop_preview in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(stop_preview)
    stop_preview()
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
