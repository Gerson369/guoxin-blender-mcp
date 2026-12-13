# SPDX-License-Identifier: GPL-3.0-or-later
"""Update a bound Godot GLB and publish a native reusable Blender collection."""

import os
from pathlib import Path
import shutil
import stat
import struct
import tempfile

import bpy

from . import asset_delivery, game_assets
from .localization import tr


def source_identity():
    # Save As creates a different asset editing context. Do not carry a live
    # Godot target into a test copy that retains this scene's properties.
    if not bpy.data.filepath:
        raise ValueError('Save the Blender file before binding a Godot asset.')
    return str(Path(bpy.data.filepath).resolve())


def find_binding(scene, anchor, source):
    return next((entry for entry in scene.blendrelay_godot_bindings
                 if entry.object == anchor and entry.source == source), None)


def _glb_fingerprint(path):
    if path.suffix.casefold() != '.glb' or path.is_symlink() or not path.is_file():
        raise ValueError('Choose an existing Godot GLB file.')
    with path.open('rb') as handle:
        attrs = os.fstat(handle.fileno())
        header = handle.read(asset_delivery.GLB_HEADER.size)
        first_chunk = handle.read(asset_delivery.GLB_CHUNK.size)
        if len(header) != asset_delivery.GLB_HEADER.size or len(first_chunk) != asset_delivery.GLB_CHUNK.size:
            raise ValueError('Choose an existing valid GLB file.')
        magic, version, size = asset_delivery.GLB_HEADER.unpack(header)
        length, kind = asset_delivery.GLB_CHUNK.unpack(first_chunk)
        if (magic != b'glTF' or version != 2 or size != attrs.st_size or kind != b'JSON'
                or not length or length % 4 or handle.tell() + length > size):
            raise ValueError('Choose an existing valid GLB file.')
    return attrs.st_dev, attrs.st_ino, attrs.st_size, attrs.st_mtime_ns


def replace_godot_asset(context, anchor, destination, builds):
    """Write a canonical export, then replace a single existing GLB atomically."""
    fingerprint = _glb_fingerprint(destination)
    # Update this asset only, even when the operator was called with extra
    # unrelated objects in the selection.
    with context.temp_override(selected_objects=[anchor], active_object=anchor):
        release = asset_delivery.export_godot(context, builds / 'Godot')
    replaced = False
    backup_staging = None
    try:
        with tempfile.TemporaryDirectory(prefix='.blendrelay-update-', dir=destination.parent,
                                         ignore_cleanup_errors=True) as folder:
            incoming = Path(folder) / destination.name
            shutil.copyfile(release, incoming)
            _glb_fingerprint(incoming)
            incoming.chmod(stat.S_IMODE(destination.stat().st_mode))
            backup = asset_delivery._new_path(builds / 'Godot' / 'Previous', destination.stem, '.glb')
            backup_staging = backup.with_name('.' + backup.stem + '.staging.glb')
            shutil.copy2(destination, backup_staging)
            if _glb_fingerprint(destination) != fingerprint:
                raise RuntimeError('The Godot GLB changed during export. Try again.')
            _glb_fingerprint(backup_staging)
            backup_staging.replace(backup)
            incoming.replace(destination)
            replaced = True
    finally:
        if backup_staging is not None:
            backup_staging.unlink(missing_ok=True)
        if not replaced:
            release.unlink(missing_ok=True)
    return backup


def publish_collection(context, directory):
    anchor, targets = asset_delivery.export_targets(context)
    label = anchor.name.removeprefix('Asset · ')
    destination = asset_delivery._new_path(directory, label, '.blend')
    # Keep the staging file alongside its final name so relative dependencies
    # resolve to the same files after the atomic publish.
    staging = destination.with_name('.' + destination.stem + '.staging.blend')
    collection = bpy.data.collections.new(label)
    try:
        context.view_layer.update()
        for item in sorted(targets, key=lambda obj: obj.name):
            collection.objects.link(item)
        collection.instance_offset = anchor.matrix_world.translation
        collection.asset_mark()
        collection.asset_data.description = tr('Reusable asset saved by BlendRelay.')
        bpy.data.libraries.write(str(staging), {collection}, path_remap='RELATIVE_ALL',
                                 fake_user=True, compress=True)
        with bpy.data.libraries.load(str(staging), assets_only=True) as (source, _):
            if collection.name not in source.collections:
                raise RuntimeError('Blender could not publish the reusable asset.')
        staging.replace(destination)
    finally:
        bpy.data.collections.remove(collection)
        staging.unlink(missing_ok=True)
    return destination


def add_native_asset_library(context, directory):
    """Expose the published file in the Asset Browser without saving preferences."""
    directory = directory.resolve()
    libraries = context.preferences.filepaths.asset_libraries

    def library_at_directory():
        return next((entry for entry in libraries
                     if entry.path and Path(bpy.path.abspath(entry.path)).resolve() == directory), None)

    if library_at_directory() is not None:
        return True
    add = bpy.ops.preferences.asset_library_add
    if not add.poll() or 'FINISHED' not in add(directory=str(directory)):
        return False
    new_library = library_at_directory()
    if new_library is None:
        return False
    project_name = directory.parents[2].name
    label = f'BlendRelay · {project_name}'
    if not any(existing.name == label for existing in libraries):
        new_library.name = label
    return True


class BR_PG_GodotAssetBinding(bpy.types.PropertyGroup):
    object: bpy.props.PointerProperty(type=bpy.types.Object)
    source: bpy.props.StringProperty(subtype='FILE_PATH')
    target: bpy.props.StringProperty(subtype='FILE_PATH')


class BR_OT_UpdateAssetGodot(bpy.types.Operator):
    bl_idname = 'blendrelay.update_asset_godot'
    bl_label = 'Update Existing Godot Asset'
    bl_description = 'Bind to an existing GLB and replace that file from the selected asset'

    filepath: bpy.props.StringProperty(subtype='FILE_PATH', options={'SKIP_SAVE'})
    filter_glob: bpy.props.StringProperty(default='*.glb', options={'HIDDEN', 'SKIP_SAVE'})
    choose_file: bpy.props.BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        if not asset_delivery.output_selection_poll(cls, context):
            return False
        active = context.view_layer.objects.active
        if (active is not None and active in context.selected_objects
                and active.type in asset_delivery.NON_ASSET_TYPES):
            cls.poll_message_set(tr('Select an asset or an object to export.'))
            return False
        if not context.scene.is_editable:
            cls.poll_message_set(tr('The scene must be editable to bind a Godot asset.'))
            return False
        return True

    def invoke(self, context, _event):
        try:
            anchor, _ = asset_delivery.export_targets(context)
            source = source_identity()
            binding = find_binding(context.scene, anchor, source)
        except (ValueError, OSError) as error:
            game_assets.tool_report(self, context, tr(str(error)), 'ERROR')
            return {'CANCELLED'}
        if binding and Path(binding.target).is_file() and not self.choose_file:
            self.filepath = binding.target
            return self.execute(context)
        self.filepath = binding.target if binding else ''
        self._picker_asset = (context.scene, anchor, source)
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        try:
            anchor, _ = asset_delivery.export_targets(context)
            source = source_identity()
            chosen_for = getattr(self, '_picker_asset', (context.scene, anchor, source))
            if chosen_for != (context.scene, anchor, source):
                raise ValueError('The selected asset changed while choosing the GLB.')
            binding = find_binding(context.scene, anchor, source)
            filename = self.filepath or (binding.target if binding else '')
            if not filename:
                raise ValueError('Choose an existing Godot GLB file.')
            destination = Path(bpy.path.abspath(filename)).absolute()
            builds = asset_delivery.project_builds(Path(source).parent)
            backup = replace_godot_asset(context, anchor, destination, builds)
            if binding is None:
                binding = context.scene.blendrelay_godot_bindings.add()
                binding.object = anchor
                binding.source = source
            binding.target = str(destination)
        except (AttributeError, KeyError, OSError, RuntimeError, ValueError, struct.error) as error:
            game_assets.tool_report(self, context, tr(str(error)), 'ERROR')
            return {'CANCELLED'}
        game_assets.tool_report(self, context, tr('Godot GLB updated on disk: {filename}. Previous version: {backup}',
                                                 filename=destination.name, backup=backup.name))
        return {'FINISHED'}


class BR_OT_PublishBlenderAsset(asset_delivery.ProjectDestination, bpy.types.Operator):
    bl_idname = 'blendrelay.publish_blender_asset'
    bl_label = 'Publish Reusable Blender Asset'
    bl_description = 'Save the selected asset as a reusable Blender collection with its materials and origin'

    @classmethod
    def poll(cls, context):
        return asset_delivery.output_selection_poll(cls, context, 'Select an asset to save to the library.')

    def execute(self, context):
        try:
            path = publish_collection(context, self.build_directory('BlendRelay Asset Library'))
        except (AttributeError, OSError, RuntimeError, ValueError) as error:
            game_assets.tool_report(self, context, tr(str(error)), 'ERROR')
            return {'CANCELLED'}
        try:
            linked = add_native_asset_library(context, path.parent)
        except (OSError, RuntimeError, ValueError):
            linked = False
        if linked:
            game_assets.tool_report(self, context, tr('Reusable Blender asset saved: {path}', path=str(path)))
        else:
            game_assets.tool_report(self, context, tr('Asset saved: {path}. Add its folder in Blender Asset Libraries.',
                                                     path=str(path)), 'WARNING')
        return {'FINISHED'}


CLASSES = (BR_PG_GodotAssetBinding, BR_OT_UpdateAssetGodot, BR_OT_PublishBlenderAsset)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.blendrelay_godot_bindings = bpy.props.CollectionProperty(type=BR_PG_GodotAssetBinding)


def unregister():
    del bpy.types.Scene.blendrelay_godot_bindings
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
