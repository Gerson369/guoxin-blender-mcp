# SPDX-License-Identifier: GPL-3.0-or-later
"""Preview conservative vertical placement and lay out copies along a picked line."""

from dataclasses import dataclass
from statistics import mean

import bpy
import gpu
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader
from mathutils import Vector, geometry

from . import asset_check, asset_selection, game_assets as assets
from .localization import tr

UP = asset_check.UP
DOWN = asset_check.DOWN
FOOTING_KEY = "blendrelay_stair_footing"
PREVIEW_COLOR = (0.38, .94, .64, 1)
_CLOSE_RISE_M = .12
_DEFAULT_DEPTH_M = 1.5
_previews = set()
_array_pickers = {}


def metres_per_unit(scene):
    units = scene.unit_settings
    return max(units.scale_length, 1e-6) if units.system != 'NONE' else 1.0


def static_transform(obj):
    return (obj is not None and obj.is_editable and not obj.constraints and not obj.animation_data
            and obj.library is None and not obj.rigid_body and (obj.parent is None or obj.parent_type == 'OBJECT'))


def stair(obj):
    return not obj.get(FOOTING_KEY) and bool(asset_check.STAIR.search(obj.name.replace('_', ' ')))


def placement_object(context, explicit_name=''):
    if explicit_name:
        return context.view_layer.objects.get(explicit_name)
    selected = context.view_layer.objects.active
    if selected and stair(selected):
        return selected
    return assets.asset_root(selected) or selected


def meshes_under(obj):
    return [item for item in (obj, *obj.children_recursive) if item.type == 'MESH' and item.data.vertices and not assets.is_generated_helper(item)]


def preview_bounds(depsgraph, objects):
    bounds = []
    for obj in objects:
        mesh = obj.evaluated_get(depsgraph)
        low = [min(corner[axis] for corner in mesh.bound_box) for axis in range(3)]
        high = [max(corner[axis] for corner in mesh.bound_box) for axis in range(3)]
        bounds.append(tuple(mesh.matrix_world @ Vector(
            high[axis] if bit & (1 << axis) else low[axis] for axis in range(3)) for bit in range(8)))
    return bounds


def draw_preview(area_id, scene_id, segments, bounds, offsets):
    context = bpy.context
    if context.area is None or context.area.as_pointer() != area_id or context.scene.as_pointer() != scene_id:
        return
    if not offsets and not segments:
        return
    coords = [point for start, end in segments for point in (start, end)]
    coords.extend(corners[index] + offset for offset in offsets for corners in bounds
                  for edge in assets.OUTLINE_EDGES for index in edge)
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    depth = gpu.state.depth_test_get()
    gpu.state.depth_test_set('NONE')
    try:
        shader.bind()
        shader.uniform_float('color', PREVIEW_COLOR)
        batch_for_shader(shader, 'LINES', {'pos': coords}).draw(shader)
    finally:
        gpu.state.depth_test_set(depth)


def remove_preview(handle):
    if handle in _previews:
        _previews.remove(handle)
        bpy.types.SpaceView3D.draw_handler_remove(handle, 'WINDOW')


@bpy.app.handlers.persistent
def clear_previews(*_):
    for picker in tuple(_array_pickers.values()):
        picker.cancel(None)
    for handle in tuple(_previews):
        remove_preview(handle)


def support_height(supports, point, rise, reach):
    nearest = None
    origin = point + UP * rise
    for mesh, matrix, inverse, down, scale in supports:
        hit, location, normal, _ = mesh.ray_cast(inverse @ origin, down, distance=reach * scale)
        if not hit or (inverse.to_3x3().transposed() @ normal).normalized().z <= .35:
            continue
        height = (matrix @ location).z
        if nearest is None or height > nearest:
            nearest = height
    return nearest


def surfaces_available(obj, points, depsgraph, units, exclude):
    return [support for support in asset_check.supporting_meshes(obj, points, depsgraph, units)
            if support[0].original not in exclude]


def mean_position(points):
    return Vector([mean(point[i] for point in points) for i in range(3)])


def stair_landing_supported(obj, footing, dz, depsgraph, units, exclude):
    """Find the high tread's exit and test its approach after a proposed move."""
    corners, = preview_bounds(depsgraph, [obj])
    mesh = obj.evaluated_get(depsgraph)
    inverse = mesh.matrix_world.inverted_safe()
    low = Vector(min(vertex[i] for vertex in corners) for i in range(3))
    high = Vector(max(vertex[i] for vertex in corners) for i in range(3))
    down = (inverse.to_3x3() @ DOWN).normalized()

    def top_surface(x, y):
        origin = inverse @ Vector((x, y, high.z + .03 / units))
        hit, point, _, _ = mesh.ray_cast(origin, down)
        return mesh.matrix_world @ point if hit else None

    samples = [point for i in range(9) for j in range(9)
               if (point := top_surface(low.x + (high.x - low.x) * (i + .5) / 9,
                                        low.y + (high.y - low.y) * (j + .5) / 9)) is not None]
    if not samples:
        return False
    top_z = max(point.z for point in samples)
    upper = mean_position([point for point in samples if (top_z - point.z) * units < .05])
    walk = upper - mean_position(footing)
    walk.z = 0
    if walk.length * units < .05:
        return False
    walk.normalize()
    reach = (high.xy - low.xy).length
    for index in range(1, 33):
        exit_point = upper + walk * (reach * index / 32)
        tread = top_surface(exit_point.x, exit_point.y)
        if tread is None:
            break
        if (top_z - tread.z) * units > .10:
            return False
    else:
        return False
    points = [exit_point + walk * (distance / units) for distance in (.03, .09, .15)]
    supports = surfaces_available(obj, points, depsgraph, units, exclude)
    for point in points:
        height = support_height(supports, point, .18 / units, .65 / units)
        if height is not None:
            old_rise = (height - top_z) * units
            new_rise = (height - top_z - dz) * units
            if -.12 <= new_rise <= .25 and abs(old_rise) <= .30 and abs(new_rise) <= abs(old_rise) + .09:
                return True
    return False


def footing_pad(points, heights, units):
    """Fill only sampled shallow gaps with a pad below the unchanged stair."""
    sites = [(point, height) for point, height in zip(points, heights)
             if height is not None and abs(point.z - height) * units <= .15]
    if len(sites) < max(6, len(points) * .85):
        return None
    center = mean_position([point for point, _ in sites])
    outline = []
    for point, _ in sites:
        outward = point.xy - center.xy
        outline.append(point.xy + (outward.normalized() * (.002 / units) if outward.length else outward))
    coords, _edges, triangles, mapping, _, _ = geometry.delaunay_2d_cdt(outline, [], [], 0, .0001 / units)
    if not triangles:
        return None
    top = []
    bottom = []
    for xy, indices in zip(coords, mapping):
        point, height = sites[indices[0]]
        top.append(Vector((xy.x, xy.y, point.z + .008 / units)))
        bottom.append(Vector((xy.x, xy.y, min(point.z, height) - .01 / units)))
    span_x = max(point.x for point in top) - min(point.x for point in top)
    span_y = max(point.y for point in top) - min(point.y for point in top)
    max_edge = .42 * (span_x ** 2 + span_y ** 2) ** .5
    faces = []
    fence = set()
    vertex_count = len(top)
    for face in triangles:
        edges = [(face[j - 1], face[j]) for j in range(len(face))]
        if any((top[left].xy - top[right].xy).length > max_edge for left, right in edges):
            continue
        if (top[face[1]] - top[face[0]]).cross(top[face[2]] - top[face[0]]).z < 0:
            face = list(reversed(face))
            edges = [(right, left) for left, right in edges]
        faces.append(face)
        faces.append([index + vertex_count for index in reversed(face)])
        for left, right in edges:
            if (right, left) in fence:
                fence.remove((right, left))
            else:
                fence.add((left, right))
    if not faces:
        return None
    faces.extend((right, left, left + vertex_count, right + vertex_count) for left, right in sorted(fence))
    return top + bottom, faces


def create_footing(context, source, pad):
    vertices, faces = pad
    center = mean_position(vertices)
    inverse = source.matrix_world.inverted()
    collection = next((item for item in source.users_collection if item.is_editable), context.scene.collection)
    mesh = bpy.data.meshes.new(source.name + ' · ' + tr('Stair Footing'))
    obj = None
    try:
        mesh.from_pydata([point - center for point in vertices], [], faces)
        mesh.update()
        if source.data.materials and source.data.materials[0]:
            mesh.materials.append(source.data.materials[0])
        obj = bpy.data.objects.new(mesh.name, mesh)
        collection.objects.link(obj)
        obj.parent = source
        obj.matrix_parent_inverse = inverse
        obj.location = center
        obj[FOOTING_KEY] = True
    except (ReferenceError, RuntimeError, ValueError):
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(mesh)
        raise
    return obj


def mesh_segments(vertices, faces):
    edges = {tuple(sorted((face[j - 1], face[j]))) for face in faces for j in range(len(face))}
    return [(vertices[first], vertices[second]) for first, second in sorted(edges)]


@dataclass
class GroundPlan:
    obj: bpy.types.Object
    movement: Vector
    bounds: list
    pad: tuple | None = None


def rigid_terrain_surfaces(context, excluded):
    from . import scatter_ground, smart_ground

    terrain = smart_ground._floor_selection(context, None, excluded)
    return scatter_ground._surface_targets(context, terrain, excluded)


def _crosses_ground(soil, points, top, units):
    from . import scatter_ground, smart_ground

    # Keep the usual close-contact search unless the model actually crosses a
    # recognizable ground surface. A deck entirely above it is not its footing.
    return any(
        normal > .008 and _CLOSE_RISE_M < (height - point.z) * units and height <= top
        for point in points
        for height, normal in scatter_ground._hits(soil, point, units, depth_m=0,
                                                   rise_m=smart_ground.MAX_OBJECT_LIFT_M)
    )


def ground_plan(context, obj, *, extra_excluded=(), update=True, dependable_ground_only=False,
                ground=None, terrain_surfaces=None):
    from . import scatter_ground, smart_ground

    if (obj is None or not obj.visible_get(view_layer=context.view_layer)
            or (obj.type != 'MESH' and assets.asset_root(obj) != obj)):
        raise ValueError('Select a movable mesh or organized asset in Object Mode.')
    if not static_transform(obj) or any(obj.lock_location) or obj.instance_type != 'NONE':
        raise ValueError('This asset uses a locked or constrained transform.')
    meshes = meshes_under(obj)
    if not meshes:
        raise ValueError('The asset footing could not be sampled.')
    if update:
        context.view_layer.update()
    depsgraph = context.evaluated_depsgraph_get()
    units = metres_per_unit(context.scene)
    excluded = {obj, *obj.children_recursive, *extra_excluded}
    is_stair = stair(obj)
    if is_stair and any(part.get(FOOTING_KEY) for part in excluded):
        if asset_check.check_stair(obj, depsgraph, units) is None:
            raise ValueError('The selected asset is already supported.')
        raise ValueError('This stair already has a footing pad. Review its position manually.')
    foundation = assets.find_foundation(obj, meshes) if assets.asset_root(obj) == obj else None
    footing = foundation.object if foundation else min(meshes, key=lambda mesh: assets.part(mesh).low.z)
    points = asset_check.underside_samples(footing, depsgraph, units)
    if not points:
        raise ValueError('The asset footing could not be sampled.')
    bounds = preview_bounds(depsgraph, meshes)
    top = max(corner.z for corners in bounds for corner in corners)
    soil = ()
    if is_stair:
        water = scatter_ground.water_surfaces(context, excluded)
    elif ground is not None:
        soil, water = scatter_ground._surfaces(context, (ground,), excluded)
    else:
        candidates, water = (rigid_terrain_surfaces(context, excluded)
                             if terrain_surfaces is None else terrain_surfaces)
        if candidates and _crosses_ground(candidates, points, top, units):
            soil = candidates
    if soil:
        depth = scatter_ground.EXPLICIT_DOWNWARD_REACH_M if ground is not None else _DEFAULT_DEPTH_M
        hits = [scatter_ground._terrain_height(soil, water, point, units,
                                               depth_m=depth,
                                               rise_m=smart_ground.MAX_OBJECT_LIFT_M) for point in points]
        if any(reason == 'submerged' for _, reason in hits):
            raise ValueError('Chosen ground under the model is submerged.' if ground is not None else 'Under water')
        if any(reason == 'ambiguous_ground' for _, reason in hits):
            raise ValueError('Chosen ground has multiple possible support levels.' if ground is not None
                             else 'Multiple possible ground surfaces')
        if any(reason == 'overhang' for _, reason in hits):
            raise ValueError('Terrain blocks the vertical path')
        heights = [height if reason != 'steep' else None for height, reason in hits]
        if ground is None and any(height is not None and height > top for height in heights):
            raise ValueError('Terrain blocks the vertical path')
    else:
        supports = [support for support in surfaces_available(footing, points, depsgraph, units, excluded)
                    if not scatter_ground.is_water_surface(support[0].original)]
        if ground is not None:
            supports = [support for support in supports if support[0].original == ground]
        elif dependable_ground_only:
            supports = [support for support in supports if smart_ground.is_ground_surface(support[0].original)]
        heights = [support_height(supports, point, _CLOSE_RISE_M / units,
                                  (_CLOSE_RISE_M + _DEFAULT_DEPTH_M) / units) for point in points]
    deltas = [height - point.z for point, height in zip(points, heights) if height is not None]
    required_fraction = .85 if is_stair else .65
    if len(deltas) < max(1, len(points) * required_fraction):
        raise ValueError('No dependable ground was found under the selected asset.')
    dz = max(deltas)
    if any(scatter_ground.submerged(water, point + UP * dz, units) for point in points):
        raise ValueError('Chosen ground under the model is submerged.' if ground is not None else 'Under water')
    spread = (max(deltas) - min(deltas)) * units
    if is_stair:
        if min(deltas) * units >= -asset_check.SUPPORT_TOLERANCE_M:
            raise ValueError('The selected asset is already supported.')
        if (spread > asset_check.SUPPORT_TOLERANCE_M or dz * units >= -asset_check.SUPPORT_TOLERANCE_M
                or not stair_landing_supported(obj, points, dz, depsgraph, units, excluded)):
            pad = footing_pad(points, heights, units)
            if pad is None:
                raise ValueError('The upper landing could not be kept aligned. Review the stair manually.')
            return GroundPlan(obj, Vector(), [], pad)
    elif spread > .16:
        raise ValueError('The ground is uneven. Review this placement manually.')
    elif sum((dz - height) * units <= asset_check.SUPPORT_TOLERANCE_M for height in deltas) < .8 * len(points):
        raise ValueError('Only part of this footing is supported. Review the contact points.')
    if abs(dz) * units <= asset_check.SUPPORT_TOLERANCE_M:
        raise ValueError('The selected asset is already supported.')
    return GroundPlan(obj, UP * dz, bounds)



def apply_ground_movement(plan):
    source = plan.obj
    move = plan.movement
    if parent := source.parent:
        transform = parent.matrix_world @ source.matrix_parent_inverse
        move = transform.to_3x3().inverted() @ move
    source.location += move


class BR_OT_GroundAsset(bpy.types.Operator):
    bl_idname = 'blendrelay.ground_asset'
    bl_label = 'Ground Asset in One Click'
    bl_description = 'Preview ground contact for the selected mesh or whole asset'
    bl_options = {'UNDO'}

    target: bpy.props.StringProperty(options={'SKIP_SAVE', 'HIDDEN'})

    @classmethod
    def poll(cls, context):
        # An inspection result can supply an explicit target even when the
        # active selection has changed.
        return context.mode == 'OBJECT'

    def invoke(self, context, _event):
        from . import scatter_ground, smart_ground
        source = placement_object(context, self.target)
        if (scatter_ground.is_scatter_batch(source) or smart_ground.is_candidate(source)
                or (not self.target and len(context.selected_objects) > 1)):
            return bpy.ops.blendrelay.ground_selected('INVOKE_DEFAULT', target=self.target)
        area = assets.asset_viewport(context)
        if area is None:
            assets.tool_report(self, context, tr('A 3D viewport is required for the placement preview.'), 'WARNING')
            return {'CANCELLED'}
        try:
            plan = ground_plan(context, source)
        except ValueError as error:
            assets.tool_report(self, context, tr(str(error)), 'WARNING')
            return {'CANCELLED'}
        self._scene = context.scene
        self._source = plan.obj
        self._movement = plan.movement
        self._pad = plan.pad
        self._matrix = plan.obj.matrix_world.copy()
        self._handle = bpy.types.SpaceView3D.draw_handler_add(
            draw_preview, (area.as_pointer(), context.scene.as_pointer(),
                           mesh_segments(*plan.pad) if plan.pad else (), plan.bounds,
                           (plan.movement,)), 'WINDOW', 'POST_VIEW')
        _previews.add(self._handle)
        area.tag_redraw()
        return context.window_manager.invoke_props_dialog(
            self, width=350, title=tr(self.bl_label), confirm_text=tr('Apply Placement'), translate=False)

    def draw(self, context):
        move = self._movement.z * metres_per_unit(context.scene) * 100
        self.layout.label(text=self._source.name)
        if self._pad:
            self.layout.label(text=tr('Add a footing pad and keep the stair at its current height.'))
        else:
            self.layout.label(text=tr('Vertical move: {distance} cm', distance=f'{move:+.1f}'))
        self.layout.label(text=tr('The green outline shows the proposed placement.'))

    def cancel(self, context):
        remove_preview(getattr(self, '_handle', None))
        assets.redraw_review(None, context)

    def execute(self, context):
        self.cancel(context)
        source = getattr(self, '_source', None)
        if source is None or context.scene != self._scene:
            assets.tool_report(self, context, tr('Open the grounding preview first.'), 'WARNING')
            return {'CANCELLED'}
        try:
            plan = ground_plan(context, source)
        except (ReferenceError, ValueError) as error:
            assets.tool_report(self, context, tr(str(error)), 'WARNING')
            return {'CANCELLED'}
        if (source.matrix_world != self._matrix or plan.pad != self._pad
                or (plan.movement - self._movement).length > .002 / metres_per_unit(context.scene)):
            assets.tool_report(self, context, tr('The ground changed after preview. Run the tool again.'), 'WARNING')
            return {'CANCELLED'}
        try:
            if plan.pad:
                create_footing(context, source, plan.pad)
            else:
                apply_ground_movement(plan)
        except (RuntimeError, ValueError) as error:
            assets.tool_report(self, context, tr(str(error)), 'WARNING')
            return {'CANCELLED'}
        context.view_layer.update()
        if stair(source):
            asset_check.refresh_after_stair_fix(context)
        message = 'Added a stair footing for {name}.' if plan.pad else 'Adjusted ground contact for {name}.'
        assets.tool_report(self, context, tr(message, name=source.name))
        return {'FINISHED'}


def pick_ground(context, origin, direction, distance, excluded=()):
    # Portable scene picking through vegetation and the selected template.
    depsgraph = context.evaluated_depsgraph_get()
    epsilon = .001 / metres_per_unit(context.scene)
    for _ in range(24):
        hit, point, normal, _, obj, _ = context.scene.ray_cast(depsgraph, origin, direction, distance=distance)
        if not hit:
            return None
        if (obj not in excluded and normal.z > .35 and not assets.is_generated_helper(obj)
                and not asset_check.NON_SUPPORT.search(obj.name.replace('_', ' '))):
            return point
        step = (point - origin).length + epsilon
        distance -= step
        if distance <= 0:
            return None
        origin = point + direction * epsilon
    return None


def array_source(context):
    obj = context.view_layer.objects.active
    if obj not in getattr(context, 'selected_objects', ()):
        return None
    if obj and obj.type == 'EMPTY' and assets.asset_root(obj) == obj:
        members = meshes_under(obj)
        obj = members[0] if len(members) == 1 else None
    area = assets.asset_viewport(context)
    viewport = area.spaces.active if area else None
    if (static_transform(obj) and obj.type == 'MESH' and obj.data.vertices and not obj.children
            and not assets.is_generated_helper(obj) and obj.instance_type == 'NONE'
            and obj.visible_get(view_layer=context.view_layer, viewport=viewport)):
        return obj
    return None


def position_array(context, source, start, end, count):
    depsgraph = context.evaluated_depsgraph_get()
    units = metres_per_unit(context.scene)
    corners, = preview_bounds(depsgraph, [source])
    footing = asset_check.underside_samples(source, depsgraph, units)
    foot = mean_position(footing) if footing else sum(corners, Vector()) / 8
    foot.z = min(point.z for point in footing or corners)
    positions = []
    for index in range(count):
        along = start.lerp(end, index / (count - 1))
        point = pick_ground(context, along + UP * (.55 / units), DOWN, 2.0 / units, (source,))
        if point is None:
            return corners, ()
        positions.append(point - foot)
    return corners, tuple(positions)


class BR_OT_SpaceAssetEvenly(bpy.types.Operator):
    bl_idname = 'blendrelay.space_asset_evenly'
    bl_label = 'Space Copies Evenly in One Click'
    bl_description = 'Pick two ground points and preview evenly spaced copies of the selected object'
    bl_options = {'UNDO'}

    count: bpy.props.IntProperty(default=5, min=2, max=64, options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        if context.mode != 'OBJECT' or assets.asset_viewport(context) is None:
            cls.poll_message_set(tr('A 3D viewport is required for the placement preview.'))
            return False
        return True

    def _hint(self, context, message, **values):
        label = tr(message, **values)
        self._area.header_text_set(label)
        self._area.tag_redraw()
        assets.tool_report(self, context, label)

    def invoke(self, context, _event):
        self._source = array_source(context)
        if self._source is None:
            assets.tool_report(self, context, tr('Select a single mesh such as a post, rock, or lamp.'), 'WARNING')
            return {'CANCELLED'}
        self._area = assets.asset_viewport(context)
        self._window_id = context.window.as_pointer()
        previous = _array_pickers.get(self._window_id)
        if previous is not None:
            previous.cancel(context)
        self._scene = context.scene
        self._screen = context.screen
        self._points = []
        self._offsets = ()
        self._bounds = ()
        self._segments = []
        self._handle = bpy.types.SpaceView3D.draw_handler_add(
            self._draw, (), 'WINDOW', 'POST_VIEW')
        _previews.add(self._handle)
        _array_pickers[self._window_id] = self
        self._hint(context, 'Click the start point on the ground · Esc cancels')
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def _draw(self):
        draw_preview(self._area.as_pointer(), self._scene.as_pointer(), self._segments,
                     self._bounds, self._offsets)

    def _update(self, context):
        start, end = self._points
        corners, self._offsets = position_array(context, self._source, start, end, self.count)
        self._matrix = self._source.matrix_world.copy()
        self._bounds = (corners,)
        self._segments = [(start, end)]
        if self._offsets:
            self._hint(context, '{count} copies · Scroll to change count · Enter applies · Esc cancels', count=self.count)
        else:
            self._hint(context, 'Some copies have no ground support · Backspace repicks the end')

    def cancel(self, _context):
        remove_preview(getattr(self, '_handle', None))
        if _array_pickers.get(getattr(self, '_window_id', None)) != self:
            return
        _array_pickers.pop(self._window_id)
        if hasattr(self, '_area'):
            try:
                self._area.header_text_set(None)
                self._area.tag_redraw()
            except ReferenceError:
                pass

    def modal(self, context, event):
        if context.scene != self._scene or context.screen != self._screen or self._handle not in _previews:
            self.cancel(context)
            return {'CANCELLED'}
        if event.value != 'PRESS':
            return {'PASS_THROUGH'}
        if event.type == 'ESC':
            self.cancel(context)
            assets.tool_report(self, context, tr('Placement canceled.'))
            return {'CANCELLED'}
        hit = None
        if event.type in {'LEFTMOUSE', 'RIGHTMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE'}:
            hit = asset_selection.viewport_region(self._screen, event.mouse_x, event.mouse_y)
            if not hit or hit[0] != self._area:
                return {'PASS_THROUGH'}
            if event.type == 'RIGHTMOUSE':
                self.cancel(context)
                assets.tool_report(self, context, tr('Placement canceled.'))
                return {'CANCELLED'}
        if len(self._points) == 2:
            if event.type in {'RET', 'NUMPAD_ENTER'}:
                if self._offsets:
                    return self.execute(context)
                self._hint(context, 'Some copies have no ground support · Backspace repicks the end')
                return {'RUNNING_MODAL'}
            if event.type in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'EQUAL', 'MINUS', 'NUMPAD_PLUS', 'NUMPAD_MINUS'}:
                count = min(64, max(2, self.count + (
                    1 if event.type in {'WHEELUPMOUSE', 'EQUAL', 'NUMPAD_PLUS'} else -1)))
                if count != self.count:
                    self.count = count
                    self._update(context)
                return {'RUNNING_MODAL'}
        if event.type == 'BACK_SPACE' and self._points:
            self._points.pop()
            self._offsets = ()
            self._show_start()
            self._hint(context, 'Click the end point on the ground · Esc cancels' if self._points
                       else 'Click the start point on the ground · Esc cancels')
            return {'RUNNING_MODAL'}
        if event.type != 'LEFTMOUSE' or len(self._points) == 2:
            return {'PASS_THROUGH'}
        area, region = hit
        space = area.spaces.active
        view = space.region_3d
        if view is None:
            return {'RUNNING_MODAL'}
        coords = event.mouse_x - region.x, event.mouse_y - region.y
        origin = view3d_utils.region_2d_to_origin_3d(region, view, coords, clamp=space.clip_end)
        direction = view3d_utils.region_2d_to_vector_3d(region, view, coords)
        point = pick_ground(context, origin, direction, space.clip_end, (self._source,))
        if point is None or self._points and (point.xy - self._points[0].xy).length * metres_per_unit(context.scene) < .05:
            self._hint(context, 'Choose a visible ground point farther along the line.')
            return {'RUNNING_MODAL'}
        self._points.append(point)
        if len(self._points) == 1:
            self._show_start()
            self._hint(context, 'Click the end point on the ground · Esc cancels')
        else:
            self._update(context)
        return {'RUNNING_MODAL'}

    def _show_start(self):
        self._segments = []
        if self._points:
            start = self._points[0]
            radius = .12 / metres_per_unit(self._scene)
            for axis in (Vector((radius, 0, 0)), Vector((0, radius, 0))):
                self._segments.append((start - axis, start + axis))

    def execute(self, context):
        if not getattr(self, '_offsets', ()):
            assets.tool_report(self, context, tr('Start the preview and pick two ground points before applying placement.'),
                               'WARNING')
            return {'CANCELLED'}
        try:
            source = self._source
            _, offsets = position_array(context, source, *self._points, self.count)
            if source.matrix_world != self._matrix or len(offsets) != len(self._offsets) or any(
                (after - before).length > .002 / metres_per_unit(context.scene)
                for after, before in zip(offsets, self._offsets)
            ):
                raise ValueError('The ground changed after preview. Run the tool again.')
        except (ReferenceError, ValueError) as error:
            self.cancel(context)
            assets.tool_report(self, context, tr(str(error)), 'WARNING')
            return {'CANCELLED'}

        self.cancel(context)
        collection = next((item for item in source.users_collection if item.is_editable), context.scene.collection)
        created = []
        try:
            for offset in offsets:
                copy = source.copy()
                created.append(copy)
                copy.parent = None
                matrix = source.matrix_world.copy()
                matrix.translation += offset
                collection.objects.link(copy)
                copy.matrix_world = matrix
        except (ReferenceError, RuntimeError, ValueError) as error:
            for copy in created:
                bpy.data.objects.remove(copy, do_unlink=True)
            assets.tool_report(self, context, str(error), 'WARNING')
            return {'CANCELLED'}
        assets.tool_report(self, context, tr('Placed {count} copies', count=len(created)))
        return {'FINISHED'}


CLASSES = (BR_OT_GroundAsset, BR_OT_SpaceAssetEvenly)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.app.handlers.load_pre.append(clear_previews)


def unregister():
    bpy.app.handlers.load_pre.remove(clear_previews)
    clear_previews()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
