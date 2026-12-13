# SPDX-License-Identifier: GPL-3.0-or-later
"""Save an independent BlendRelay test file and export an asset-centred Godot GLB."""

from datetime import datetime
import json
from pathlib import Path
import re
import shutil
import struct
import tempfile
from uuid import uuid4

import bpy

from . import game_assets, general
from .localization import tr


GLB_HEADER = struct.Struct('<4sII')
GLB_CHUNK = struct.Struct('<I4s')
PROJECT_MARKERS = ('.git', 'project.godot')
NON_ASSET_TYPES = {'CAMERA', 'LIGHT', 'LIGHT_PROBE', 'SPEAKER'}


def project_builds(directory):
    """Follow an existing project output root, even when a test copy is open."""
    directory = Path(directory).expanduser().absolute()
    volume = Path(*directory.parts[:3]) if directory.parts[:2] == ('/', 'Volumes') else None
    if volume and not volume.is_mount():
        raise RuntimeError('EXTERNAL_PROJECT_VOLUME_NOT_AVAILABLE')
    for ancestor in (directory, *directory.parents):
        if ancestor.name == '_Codex_Output':
            return ancestor / 'Builds'
        output = ancestor / '_Codex_Output'
        if output.is_dir() or any((ancestor / marker).exists() for marker in PROJECT_MARKERS):
            return output / 'Builds'
        if ancestor == volume:
            break
    return directory / '_Codex_Output' / 'Builds'


def _safe_filename(text):
    clean = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '-', text).strip(' .')
    # Leave room for the suffix on filesystems with a 255-byte name limit.
    return clean.encode('utf-8')[:120].decode('utf-8', errors='ignore').rstrip(' .') or 'BlendRelay'


def _new_path(directory, label, suffix):
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    return directory / f'{_safe_filename(label)}-{stamp}-{uuid4().hex[:8]}{suffix}'


def save_test_copy(directory, scene):
    name = Path(bpy.data.filepath).stem if bpy.data.filepath else scene.name
    filename = _new_path(directory, f'{tr("Test Copy")}-{name}', '.blend')
    # Chat checkpoints belong to a specific file. Give the test copy new identities
    # so that its undo history cannot select a checkpoint from the source file.
    identities = [(item, item[general.ID_KEY]) for item in bpy.data.scenes
                  if item.is_editable and general.ID_KEY in item]
    saved = False
    try:
        for item, _ in identities:
            item[general.ID_KEY] = uuid4().hex
        result = bpy.ops.wm.save_as_mainfile(
            filepath=str(filename), copy=False, check_existing=False, relative_remap=True)
        saved = 'FINISHED' in result and Path(bpy.data.filepath) == filename and filename.is_file()
        if not saved:
            raise RuntimeError('Could not save the test copy.')
    finally:
        if not saved:
            for item, original in identities:
                item[general.ID_KEY] = original
    return filename


def export_targets(context):
    selected = tuple(obj for obj in context.selected_objects if obj.type not in NON_ASSET_TYPES)
    if not selected:
        raise ValueError('Select an asset or an object to export.')
    active = context.view_layer.objects.active
    anchor = active if active in selected else selected[0]
    anchor = game_assets.asset_root(anchor) or anchor

    layer_objects = set(context.view_layer.objects)
    targets = set()
    for root in {game_assets.asset_root(item) or item for item in selected}:
        targets.update(obj for obj in (root, *root.children_recursive)
                       if obj in layer_objects and obj.type not in NON_ASSET_TYPES)
    if anchor not in targets:
        raise ValueError('Select an asset or an object to export.')
    # A mesh's rig can be a sibling linked from another collection.
    armatures = {obj.find_armature() for obj in targets if obj.type == 'MESH'}
    targets.update(armatures.intersection(layer_objects))
    return anchor, targets


def output_selection_poll(operator, context, empty='Select an asset or an object to export.'):
    if context.mode != 'OBJECT':
        operator.poll_message_set(tr('Switch to Object Mode to use asset tools.'))
        return False
    if not any(obj.type not in NON_ASSET_TYPES for obj in (getattr(context, 'selected_objects', ()) or ())):
        operator.poll_message_set(tr(empty))
        return False
    return True


def _shift_export_roots(data, anchor, offset, expected_names):
    """Put the origin at the selected anchor while preserving the exporter hierarchy."""
    if not data.get('meshes') or not data.get('nodes') or not data.get('scenes'):
        raise ValueError('The selected asset has no exportable geometry.')
    nodes = data['nodes']
    scene = data['scenes'][data.get('scene', 0)]
    roots = scene['nodes']
    if not roots:
        raise ValueError('The selected asset has no exportable geometry.')
    missing = expected_names.difference(node.get('name') for node in nodes)
    if missing:
        raise ValueError(tr('Some selected objects could not be exported: {name}', name=sorted(missing)[0]))

    # Root translations written into animation channels must stay relative to
    # the original exported root. Insert a translated parent just for those nodes.
    animated_roots = {channel['target'].get('node') for animation in data.get('animations', ())
                      for channel in animation['channels'] if channel['target']['path'] == 'translation'}
    for position, index in enumerate(roots):
        node = nodes[index]
        if index in animated_roots and any(offset):
            roots[position] = len(nodes)
            nodes.append({'name': f'{anchor} Origin', 'translation': [-value for value in offset],
                          'children': [index]})
        elif 'matrix' in node:
            for axis in range(3):
                node['matrix'][12 + axis] -= offset[axis]
        else:
            location = node.get('translation', (0.0, 0.0, 0.0))
            shifted = [value - origin for value, origin in zip(location, offset)]
            if any(abs(value) > 1e-7 for value in shifted):
                node['translation'] = shifted
            else:
                node.pop('translation', None)


def _rebase_glb(source, destination, anchor, offset, expected_names):
    """Rewrite only the JSON chunk. Copy mesh buffers and textures as-is."""
    with source.open('rb') as raw:
        magic, version, size = GLB_HEADER.unpack(raw.read(GLB_HEADER.size))
        json_length, chunk_type = GLB_CHUNK.unpack(raw.read(GLB_CHUNK.size))
        if (magic != b'glTF' or version != 2 or chunk_type != b'JSON'
                or size != source.stat().st_size or json_length > size - raw.tell()):
            raise ValueError('Blender did not produce a valid GLB file.')
        document = json.loads(raw.read(json_length).decode('utf-8'))
        _shift_export_roots(document, anchor, offset, expected_names)
        encoded = json.dumps(document, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        encoded += b' ' * (-len(encoded) % 4)
        new_size = size - json_length + len(encoded)
        with destination.open('wb') as output:
            output.write(GLB_HEADER.pack(magic, version, new_size))
            output.write(GLB_CHUNK.pack(len(encoded), b'JSON'))
            output.write(encoded)
            shutil.copyfileobj(raw, output, length=1024 * 1024)


def export_godot(context, directory):
    anchor, targets = export_targets(context)
    filename = _new_path(directory, anchor.name.removeprefix('Asset · '), '.glb')
    view = context.view_layer
    view.update()
    x, y, z = anchor.matrix_world.translation
    origin = (x, z, -y)  # Blender Z-up to the GLB exporter's Y-up convention.
    before = {obj for obj in view.objects if obj.select_get(view_layer=view)}
    exporter = bpy.ops.export_scene.gltf
    # Applying Blender modifiers can discard shape keys in the built-in exporter.
    has_morphs = any(getattr(obj.data, 'shape_keys', None) for obj in targets)
    with tempfile.TemporaryDirectory(prefix='.blendrelay-export-', dir=directory) as staging:
        staging = Path(staging)
        raw = staging / 'export.glb'
        centred = staging / 'centred.glb'
        try:
            for obj in before - targets:
                obj.select_set(False, view_layer=view)
            for obj in targets - before:
                obj.select_set(True, view_layer=view)
            result = exporter(filepath=str(raw), check_existing=False, export_format='GLB',
                              use_selection=True, use_active_scene=True, export_yup=True,
                              export_apply=not has_morphs, export_cameras=False, export_lights=False)
        finally:
            for obj in targets - before:
                obj.select_set(False, view_layer=view)
            for obj in before - targets:
                obj.select_set(True, view_layer=view)
        if 'FINISHED' not in result or not raw.is_file():
            raise RuntimeError('Blender could not export the GLB file.')
        _rebase_glb(raw, centred, anchor.name, origin, {item.name for item in targets})
        centred.replace(filename)
    return filename


class ProjectDestination:
    directory: bpy.props.StringProperty(
        name='Project Folder', subtype='DIR_PATH', options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context, _event):
        if not bpy.data.filepath:
            context.window_manager.fileselect_add(self)
            return {'RUNNING_MODAL'}
        return self.execute(context)

    def build_directory(self, section):
        if bpy.data.filepath:
            directory = Path(bpy.data.filepath).parent
        elif self.directory:
            directory = Path(bpy.path.abspath(self.directory))
        else:
            raise ValueError('Choose a project folder or save the scene first.')
        return project_builds(directory) / section


class BR_OT_SaveAssetTestCopy(ProjectDestination, bpy.types.Operator):
    bl_idname = 'blendrelay.save_asset_test_copy'
    bl_label = 'Save Scene Test Copy'
    bl_description = 'Save the current scene as a dated test copy and continue working in that file'

    def execute(self, context):
        from . import ai_editor
        if ai_editor._running():
            game_assets.tool_report(self, context, tr('Wait for the active task to finish before opening a test copy.'),
                                    'WARNING')
            return {'CANCELLED'}
        try:
            path = save_test_copy(self.build_directory('BlendRelay Test Copies'), context.scene)
        except (OSError, RuntimeError, ValueError) as error:
            game_assets.tool_report(self, context, tr(str(error)), 'ERROR')
            return {'CANCELLED'}
        game_assets.tool_report(self, context, tr('Now editing test copy: {filename}', filename=path.name))
        return {'FINISHED'}


class BR_OT_ExportAssetGodot(ProjectDestination, bpy.types.Operator):
    bl_idname = 'blendrelay.export_asset_godot'
    bl_label = 'Export Asset to Godot'
    bl_description = 'Export the selected asset as a GLB with its origin and object hierarchy'

    @classmethod
    def poll(cls, context):
        return output_selection_poll(cls, context)

    def execute(self, context):
        try:
            path = export_godot(context, self.build_directory('Godot'))
        except (AttributeError, KeyError, OSError, RuntimeError, ValueError, struct.error) as error:
            game_assets.tool_report(self, context, tr(str(error)), 'ERROR')
            return {'CANCELLED'}
        game_assets.tool_report(self, context, tr('Godot asset saved: {path}', path=str(path)))
        return {'FINISHED'}


CLASSES = (BR_OT_SaveAssetTestCopy, BR_OT_ExportAssetGodot)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
