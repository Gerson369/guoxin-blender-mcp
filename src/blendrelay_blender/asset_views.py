# SPDX-License-Identifier: GPL-3.0-or-later
"""Render three reference angles from the selected evaluated asset."""

from pathlib import Path
from uuid import uuid4

import bpy
from mathutils import Quaternion, Vector

from . import asset_delivery, bridge_ui, game_assets
from .localization import tr

VIEWS = (
    ('01-top', (0, 0, -1)),
    ('02-front', (0, 1, 0)),
    ('03-oblique', (-1, 1, -.8)),
)
GEOMETRY_TYPES = {'MESH', 'CURVE', 'SURFACE', 'FONT', 'META'}
COLLISION_SUFFIXES = ('-colonly', '-convcolonly', '_colonly', '_convcolonly', '$colonly', '$convcolonly')


def reference_targets(context):
    anchor, objects = asset_delivery.export_targets(context)
    area = game_assets.asset_viewport(context)
    space = area.spaces.active if area else None
    visible = {obj for obj in objects if obj.visible_get(view_layer=context.view_layer, viewport=space)
               and not game_assets.is_generated_helper(obj)
               and not obj.name.casefold().endswith(COLLISION_SUFFIXES)}
    if not visible:
        raise ValueError('Select visible geometry for the reference views.')
    return anchor, visible


def _output_root(context):
    if bpy.data.filepath:
        builds = asset_delivery.project_builds(Path(bpy.data.filepath).parent)
        return builds.parent / 'Screenshots' / 'BlendRelay'
    return bridge_ui._viewport_attachment_folder(context.scene)


def _render_geometry(context, targets, staging, meshes, objects):
    depsgraph = context.evaluated_depsgraph_get()
    points = []
    cache = {}
    for instance in depsgraph.object_instances:
        evaluated = instance.object
        if evaluated.type not in GEOMETRY_TYPES:
            continue
        owner = instance.parent.original if instance.is_instance and instance.parent else evaluated.original
        if owner not in targets:
            continue
        transform = instance.matrix_world.copy()
        key = evaluated.as_pointer()
        if key not in cache:
            mesh = bpy.data.meshes.new_from_object(evaluated, preserve_all_data_layers=False, depsgraph=depsgraph)
            meshes.append(mesh)
            if not mesh.vertices:
                cache[key] = None
                continue
            for index, slot in enumerate(evaluated.material_slots):
                if index < len(mesh.materials):
                    mesh.materials[index] = slot.material.original if slot.material else None
            cache[key] = mesh, tuple(Vector(corner) for corner in evaluated.bound_box)
        if cache[key] is None:
            continue
        mesh, corners = cache[key]
        clone = bpy.data.objects.new(evaluated.original.name + ' · View', mesh)
        objects.append(clone)
        staging.collection.objects.link(clone)
        clone.matrix_world = transform
        clone.color = evaluated.color
        points.extend(transform @ corner for corner in corners)
    if not points:
        raise ValueError('The selected objects have no renderable surface.')
    return points


def _frame(camera, points, rotation):
    inverse = rotation.inverted()
    local = [inverse @ point for point in points]
    low = Vector(min(point[axis] for point in local) for axis in range(3))
    high = Vector(max(point[axis] for point in local) for axis in range(3))
    extents = high - low
    # Position the camera in its own projected bounding rectangle, so skewed
    # assets are centered in the oblique view as well.
    distance = max(extents.length, .25)
    position = (low + high) * .5
    position.z = high.z + distance
    camera.location = rotation @ position
    camera.rotation_mode = 'QUATERNION'
    camera.rotation_quaternion = rotation
    camera.data.ortho_scale = max(extents.x, extents.y, .05) * 1.18
    camera.data.clip_start = max(.0001, distance * .001)
    camera.data.clip_end = distance * 4


def render_reference_views(context, output_root):
    anchor, targets = reference_targets(context)
    folder = Path(output_root) / f'asset-views-{uuid4().hex[:10]}'
    images = tuple(folder / (name + '.png') for name, _ in VIEWS)
    meshes, objects = [], []
    folder.mkdir(parents=True, exist_ok=False)
    staging = None
    camera_data = None
    world = None
    completed = False
    try:
        staging = bpy.data.scenes.new('BlendRelay Reference Views')
        points = _render_geometry(context, targets, staging, meshes, objects)
        camera_data = bpy.data.cameras.new('BlendRelay Reference Camera')
        camera = bpy.data.objects.new(camera_data.name, camera_data)
        objects.append(camera)
        staging.collection.objects.link(camera)
        staging.camera = camera
        camera_data.type = 'ORTHO'
        staging.render.engine = 'BLENDER_WORKBENCH'
        staging.render.resolution_x = staging.render.resolution_y = 960
        staging.render.resolution_percentage = 100
        staging.render.image_settings.file_format = 'PNG'
        staging.display.shading.light = 'STUDIO'
        staging.display.shading.color_type = 'MATERIAL'
        world = bpy.data.worlds.new('BlendRelay Reference Background')
        world.color = (.09, .105, .125)
        staging.world = world
        staging.display.shading.background_type = 'WORLD'
        staging.display.shading.show_cavity = True

        root = game_assets.asset_root(anchor)
        yaw = root.matrix_world.to_euler().z if root else 0.0
        alignment = Quaternion((0, 0, 1), yaw)
        for filename, (name, direction) in zip(images, VIEWS):
            rotation = Quaternion() if name == '01-top' else Vector(direction).to_track_quat('-Z', 'Y')
            _frame(camera, points, alignment @ rotation)
            staging.render.filepath = str(filename)
            status = bpy.ops.render.render(write_still=True, scene=staging.name)
            if 'FINISHED' not in status or not filename.is_file() or not filename.stat().st_size:
                raise RuntimeError('Blender did not render all three views.')
        completed = True
        return images
    finally:
        for obj in reversed(objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        if camera_data:
            bpy.data.cameras.remove(camera_data)
        for mesh in meshes:
            if mesh:
                bpy.data.meshes.remove(mesh)
        if staging:
            bpy.data.scenes.remove(staging)
        if world:
            bpy.data.worlds.remove(world)
        if not completed:
            for image in images:
                image.unlink(missing_ok=True)
            folder.rmdir()


class BR_OT_GenerateAssetViews(bpy.types.Operator):
    bl_idname = 'blendrelay.generate_asset_views'
    bl_label = 'Generate Three Asset Views'
    bl_description = 'Render top, front and oblique asset views and attach them to the chat draft'

    @classmethod
    def poll(cls, context):
        return asset_delivery.output_selection_poll(cls, context, 'Select visible geometry for the reference views.')

    def execute(self, context):
        try:
            images = render_reference_views(context, _output_root(context))
        except (ValueError, RuntimeError, OSError) as error:
            game_assets.tool_report(self, context, tr(str(error)), 'WARNING')
            return {'CANCELLED'}
        added = 0
        if context.scene.is_editable:
            try:
                added, _ = bridge_ui.add_reference_images(context, images)
            except (AttributeError, RuntimeError, OSError, TypeError):
                pass  # The three PNGs are usable even if the draft could not be changed.
        if added == len(images):
            game_assets.tool_report(self, context, tr('Added {count} reference views to the chat draft.', count=added))
        else:
            game_assets.tool_report(self, context, tr('Reference views saved: {path}. Attached {count} of {total}.',
                                                     path=str(images[0].parent), count=added, total=len(images)), 'WARNING')
        return {'FINISHED'}


def register():
    bpy.utils.register_class(BR_OT_GenerateAssetViews)


def unregister():
    bpy.utils.unregister_class(BR_OT_GenerateAssetViews)
