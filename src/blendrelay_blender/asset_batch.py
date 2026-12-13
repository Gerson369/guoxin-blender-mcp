# SPDX-License-Identifier: GPL-3.0-or-later
"""Batch selection and naming, and non-destructive export inspection."""

from array import array
from collections import Counter
from dataclasses import dataclass
from hashlib import blake2b
import json
from math import isfinite
from pathlib import Path
import re
from uuid import uuid4

import bpy
from mathutils import Vector

from . import asset_check, asset_delivery, asset_game_meshes, asset_scope, asset_selection, game_assets
from .localization import tr

_PAGE_SIZE = 8
_NAME_BYTES = 63
_TRIANGLE_WARNING = 100_000
_PIVOT_SOURCE = 'blendrelay_asset_pivot_source'
_NUMBER_SUFFIX = re.compile(r'\.\d{3,}$')
_UNSAFE_NAME = re.compile(r'[\x00-\x1f/\\:*?"<>|]')
_GENERIC_MODEL = re.compile(
    r'^(?:cube|sphere|icosphere|uv sphere|cone|cylinder|plane|circle|torus|mesh|suzanne|立方体|球体|平面|圆柱体)$', re.I)
_reports = {}
_AUDIT_SCOPES = (
    ('VISIBLE', 'Visible Assets', 'Inspect assets visible in this viewport'),
    ('SCENE', 'Whole Scene', 'Inspect visible and hidden assets in the scene'),
    ('SELECTED', 'Selected Assets', 'Inspect the selected assets and their mesh parts'),
)
_EXCLUSION_LABELS = {
    'terrain': 'Excluded {count} terrain or helper meshes',
    'scatter': 'Excluded {count} scatter batches',
    'generated': 'Excluded {count} generated meshes',
    'linked': 'Excluded {count} linked meshes',
}
_ISSUE_FILTERS = (
    ('ALL', 'All Issues'),
    ('STRUCTURE', 'Structure'),
    ('GEOMETRY', 'Mesh and Textures'),
    ('CONVENTION', 'Name and Scale'),
)


def _model_key(obj):
    if obj.instance_type == 'COLLECTION' and obj.instance_collection:
        return 'COLLECTION', obj.instance_collection
    if obj.type == 'EMPTY' and obj.get(game_assets.ROOT_KEY):
        keys = Counter(key for part in obj.children_recursive
                       if part.data is not None and not game_assets.is_generated_helper(part)
                       and (key := _model_key(part)))
        return ('ASSEMBLY', frozenset(keys.items())) if keys else None
    if obj.type in {'MESH', 'CURVE', 'CURVES', 'SURFACE', 'FONT', 'META', 'POINTCLOUD', 'VOLUME'}:
        return obj.type, obj.data
    return None


def _mesh_counts(obj):
    mesh = obj.data
    return tuple(len(items) for items in (mesh.vertices, mesh.edges, mesh.polygons, mesh.loops))


def _mesh_shape(mesh, cache):
    if mesh in cache:
        return cache[mesh]
    coords = array('f', [0]) * (len(mesh.vertices) * 3)
    mesh.vertices.foreach_get('co', coords)
    if not coords or not all(isfinite(value) for value in coords):
        cache[mesh] = None
        return None
    # Compare actual local shape, independent of pivot rebasing and world
    # placement. Include connectivity so equal vertex counts do not match.
    first = coords[:3]
    offsets = array('d', (round(value - first[index % 3], 4) or 0.0
                          for index, value in enumerate(coords)))
    signature = blake2b(offsets.tobytes(), digest_size=16)
    for sequence, attribute, size in ((mesh.edges, 'vertices', len(mesh.edges) * 2),
                                      (mesh.loops, 'vertex_index', len(mesh.loops)),
                                      (mesh.polygons, 'loop_total', len(mesh.polygons))):
        if not size:
            continue
        values = array('i', [0]) * size
        sequence.foreach_get(attribute, values)
        signature.update(values.tobytes())
    cache[mesh] = signature.digest()
    return cache[mesh]


def _render_meshes(root):
    return tuple(obj for obj in root.children_recursive if obj.type == 'MESH'
                 and obj.data and obj.data.vertices and not game_assets.is_generated_helper(obj))


def _assembly_shape(root, meshes, cache):
    inverse = root.matrix_world.inverted_safe()
    entries = []
    for part in meshes:
        shape = _mesh_shape(part.data, cache)
        if shape is None:
            return None
        relative = inverse @ part.matrix_world
        transform = tuple(round(value, 3) for row in relative for value in row)
        entries.append((shape, transform))
    return Counter(entries) if entries else None


def _part_family(obj):
    stem = _NUMBER_SUFFIX.sub('', obj.name).strip().casefold()
    if match := asset_selection.FENCE_PART.fullmatch(obj.name):
        # A rail and a post can be members of the same fence, but they are
        # separate model types even when each was made from an ordinary cube.
        role = stem[len(match[1].casefold()):].strip(' ·_.-')
        return 'FENCE', match[1].casefold(), 'RAIL' if role.startswith(('横杆', 'rail')) else 'POST'
    return ('COPY', stem) if stem and not _GENERIC_MODEL.fullmatch(stem) else None


def _similar_dimensions(first, second):
    return all(abs(a - b) <= max(.002, max(a, b) * .30)
               for a, b in zip(sorted(first.dimensions), sorted(second.dimensions)))


def same_model_objects(context, seed):
    key = _model_key(seed)
    if key is None:
        return ()
    selectable = game_assets.selectable_asset_objects(context)
    if seed not in selectable:
        return ()
    cache = {}
    meshes = _render_meshes(seed) if key[0] == 'ASSEMBLY' else ()
    assembly_counts = Counter(map(_mesh_counts, meshes))
    family = _part_family(seed) if seed.type == 'MESH' else None
    counts = _mesh_counts(seed) if seed.type == 'MESH' else None
    matches = []
    for obj in selectable:
        if obj.type != seed.type or (game_assets.is_generated_helper(obj) and not game_assets.is_generated_helper(seed)):
            continue
        other_family = _part_family(obj) if family and obj.type == 'MESH' else None
        if family and other_family and family[0] == other_family[0] == 'FENCE' and family[2] != other_family[2]:
            continue
        if _model_key(obj) == key:
            matches.append(obj)
        elif counts is not None and obj.data and _mesh_counts(obj) == counts:
            if family is not None and other_family == family and _similar_dimensions(seed, obj):
                matches.append(obj)
            elif (shape := _mesh_shape(seed.data, cache)) is not None and _mesh_shape(obj.data, cache) == shape:
                matches.append(obj)
        elif meshes and obj.get(game_assets.ROOT_KEY):
            other_meshes = _render_meshes(obj)
            if Counter(map(_mesh_counts, other_meshes)) == assembly_counts:
                if (shape := _assembly_shape(seed, meshes, cache)) and _assembly_shape(obj, other_meshes, cache) == shape:
                    matches.append(obj)
    return tuple(matches)


class BR_OT_SelectSameModel(bpy.types.Operator):
    bl_idname = 'blendrelay.select_same_model'
    bl_label = 'Select Same Model'
    bl_description = 'Select visible copies and matching variants of the active model'
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        if context.mode != 'OBJECT':
            cls.poll_message_set(tr('Switch to Object Mode to use asset tools.'))
            return False
        if asset_selection.selection_seed(context) is None:
            cls.poll_message_set(tr('Select one model to find matching objects.'))
            return False
        return True

    def execute(self, context):
        seed = asset_selection.selection_seed(context)
        if seed is None:
            game_assets.tool_report(self, context, tr('Select one model to find matching objects.'), 'WARNING')
            return {'CANCELLED'}
        candidates = same_model_objects(context, seed)
        if seed not in candidates or len(candidates) < 2:
            game_assets.tool_report(self, context, tr('No other visible matching model. Selection kept.'))
            return {'CANCELLED'}
        layer = context.view_layer
        for obj in context.selected_objects:
            obj.select_set(False, view_layer=layer)
        for obj in candidates:
            obj.select_set(True, view_layer=layer)
        layer.objects.active = seed
        game_assets.tool_report(self, context, tr('Selected {count} matching models', count=len(candidates)))
        return {'FINISHED'}


def _natural_key(obj):
    parts = re.split(r'([0-9]+)', obj.name.casefold())
    return tuple(int(part) if index % 2 else part for index, part in enumerate(parts)), obj.name


def _is_collision(obj):
    return obj.get(asset_game_meshes.MESH_KIND) == 'COLLISION'


def _selected_objects(context):
    if getattr(context.area, 'type', None) == 'OUTLINER':
        return tuple(item for item in getattr(context, 'selected_ids', ()) if isinstance(item, bpy.types.Object))
    return tuple(context.selected_objects)


def _editable_objects(context):
    return tuple(sorted((obj for obj in _selected_objects(context)
                         if obj.is_editable and not obj.override_library and not _is_collision(obj)), key=_natural_key))


def rename_plan(objects, prefix, start, padding):
    prefix = prefix.strip()
    if not prefix or _UNSAFE_NAME.search(prefix):
        raise ValueError('Enter a name prefix without slashes or control characters.')
    occupied = {obj.name for obj in bpy.data.objects if obj.library is None}.difference(obj.name for obj in objects)
    plan = []
    number = start
    for obj in objects:
        name = f'{prefix}_{number:0{padding}d}'
        while name in occupied:
            number += 1
            name = f'{prefix}_{number:0{padding}d}'
        if len(name.encode('utf-8')) > _NAME_BYTES:
            raise ValueError('The proposed name is too long. Shorten the prefix.')
        plan.append((obj, name))
        number += 1
    return plan


def _rename_metadata(changes):
    metadata = []
    for obj in bpy.data.objects:
        if not obj.is_editable or obj.override_library:
            continue
        source = obj.get(asset_game_meshes.SOURCE_KEY)
        if isinstance(source, str) and source in changes:
            metadata.append((obj, asset_game_meshes.SOURCE_KEY, source, changes[source]))
        if obj.type != 'EMPTY' or not obj.get(game_assets.ROOT_KEY):
            continue
        record = obj.get(game_assets.MEMBERS_KEY)
        if isinstance(record, str):
            try:
                names = json.loads(record)
            except ValueError:
                names = ()
            if isinstance(names, list):
                updated = [changes.get(name, name) if isinstance(name, str) else name for name in names]
                if updated != names:
                    metadata.append((obj, game_assets.MEMBERS_KEY, record, json.dumps(updated, ensure_ascii=False)))
        old_pivot = obj.get(_PIVOT_SOURCE)
        if isinstance(old_pivot, str) and old_pivot in changes:
            metadata.append((obj, _PIVOT_SOURCE, old_pivot, changes[old_pivot]))
    return metadata


def apply_rename(plan):
    changes = [(obj, obj.name, name) for obj, name in plan if obj.name != name]
    if not changes:
        return 0
    metadata = _rename_metadata({old: new for _, old, new in changes})
    # Free all original names before assigning final names, including permutations.
    def assign(index):
        for obj, _, _ in changes:
            obj.name = f'__BR_{uuid4().hex}'
        for row in changes:
            obj, name = row[0], row[index]
            obj.name = name
            if obj.name != name:
                raise RuntimeError('Blender could not assign the proposed object names.')

    applied = []
    try:
        assign(2)
        for obj, key, previous, updated in metadata:
            obj[key] = updated
            applied.append((obj, key, previous))
    except (RuntimeError, TypeError):
        assign(1)
        for obj, key, previous in reversed(applied):
            obj[key] = previous
        raise
    return len(changes)


class BR_OT_BatchRenameAssets(bpy.types.Operator):
    bl_idname = 'blendrelay.batch_rename_assets'
    bl_label = 'Batch Rename Assets'
    bl_description = 'Preview numbered object names and apply them in a single undo step'
    bl_options = {'UNDO'}

    prefix: bpy.props.StringProperty(name='Name Prefix', maxlen=_NAME_BYTES)
    start: bpy.props.IntProperty(name='First Number', min=0, max=1_000_000, default=1)
    padding: bpy.props.IntProperty(name='Number Digits', min=1, max=6, default=2)

    @classmethod
    def poll(cls, context):
        if context.mode != 'OBJECT' or not _editable_objects(context):
            cls.poll_message_set(tr('Select editable objects to rename in Object Mode.'))
            return False
        return True

    def _plan(self, context):
        targets = getattr(self, '_targets', None)
        if targets is None:
            targets = _editable_objects(context)
        try:
            if not targets or any(not obj.is_editable or obj.override_library for obj in targets):
                raise ValueError('The editable selection has changed. Open the preview again.')
            return rename_plan(targets, self.prefix, self.start, self.padding)
        except ReferenceError as error:
            raise ValueError('The editable selection has changed. Open the preview again.') from error

    def invoke(self, context, _event):
        self._targets = _editable_objects(context)
        self._protected_count = sum(_is_collision(obj) for obj in _selected_objects(context))
        if not self.prefix:
            source = asset_selection.selection_seed(context)
            if source not in self._targets:
                source = self._targets[0]
            prefix = re.sub(r'[_. -]?\d+$', '', source.name).rstrip('_. -') or source.name
            self.prefix = prefix.encode('utf-8')[:52].decode('utf-8', 'ignore')
        return context.window_manager.invoke_props_dialog(
            self, width=440, title=tr(self.bl_label), confirm_text=tr('Rename Objects'), translate=False)

    def draw(self, context):
        layout = self.layout
        layout.prop(self, 'prefix')
        row = layout.row(align=True)
        row.prop(self, 'start')
        row.prop(self, 'padding')
        try:
            plan = self._plan(context)
        except ValueError as error:
            self._preview_plan = None
            layout.label(text=tr(str(error)), icon='ERROR')
            return
        self._preview_plan = tuple((obj.session_uid, obj.name, name) for obj, name in plan)
        preview = layout.box()
        preview.label(text=tr('{count} objects selected for renaming', count=len(plan)))
        if getattr(self, '_protected_count', 0):
            preview.label(text=tr('{count} generated collision objects will keep their names',
                                  count=self._protected_count))
        for obj, name in plan[:8]:
            row = preview.row(align=True)
            row.label(text=obj.name)
            row.label(text=name, icon='TRIA_RIGHT')
        if len(plan) > 8:
            preview.label(text=tr('And {count} more objects', count=len(plan) - 8))

    def execute(self, context):
        try:
            plan = self._plan(context)
            if getattr(self, '_preview_plan', None) is not None and self._preview_plan != tuple(
                (obj.session_uid, obj.name, name) for obj, name in plan
            ):
                raise ValueError('The proposed names changed. Open the preview again.')
            count = apply_rename(plan)
        except (RuntimeError, ValueError, TypeError) as error:
            game_assets.tool_report(self, context, tr(str(error)), 'WARNING')
            return {'CANCELLED'}
        if count:
            clear_reports()
        message = tr('Renamed {count} objects', count=count) if count else tr('The objects already have these names.')
        game_assets.tool_report(self, context, message)
        return {'FINISHED'}


@dataclass(frozen=True)
class Issue:
    target: int
    name: str
    message: str
    detail: str = ''
    category: str = 'GEOMETRY'


@dataclass
class Report:
    objects: int
    triangles: int
    uv_missing: int
    dimensions: tuple[float, ...]
    issues: tuple[Issue, ...]
    page: int = 0
    scope: str | None = None
    assets: int = 0
    excluded: dict[str, int] | None = None
    issue_filter: str = 'ALL'

    def displayed_issues(self):
        return tuple((index, issue) for index, issue in enumerate(self.issues)
                     if self.issue_filter == 'ALL' or issue.category == self.issue_filter)


def _shader_images(tree, seen):
    if tree is None or tree.as_pointer() in seen:
        return
    seen.add(tree.as_pointer())
    for node in tree.nodes:
        if node.type == 'TEX_IMAGE' and any(socket.is_linked for socket in node.outputs):
            yield node.image
        elif node.type == 'GROUP':
            yield from _shader_images(node.node_tree, seen)


def _missing_files(image):
    if image.source not in {'FILE', 'TILED', 'SEQUENCE', 'MOVIE'} or (
        image.source != 'TILED' and image.packed_file
    ):
        return False
    filepath = image.filepath
    if not filepath:
        return True
    filepath = bpy.path.abspath(filepath, library=image.library)
    if image.source == 'TILED':
        packed = {Path(item.filepath).name for item in image.packed_files}
        for tile in image.tiles:
            number = tile.number
            u, v = (number - 1001) % 10 + 1, (number - 1001) // 10 + 1
            filename = filepath.replace('<UDIM>', str(number)).replace('<UVTILE>', f'u{u}_v{v}')
            if Path(filename).name not in packed and not Path(filename).is_file():
                return True
        return False
    return not Path(filepath).is_file()


def _material_textures(material, cache):
    if material not in cache:
        images = tuple(dict.fromkeys(_shader_images(material.node_tree, set())))
        cache[material] = bool(images), tuple(
            image.name if image else tr('Unassigned Image Texture')
            for image in images if image is None or _missing_files(image)
        )
    return cache[material]


def audit_scope(context, scope='VISIBLE'):
    return asset_scope.collect(context, scope)


def _structure_issues(context, groups):
    if groups is None:
        return []
    layer = context.view_layer
    area = game_assets.asset_viewport(context)
    viewport = area.spaces.active if area else None
    issues = {}
    for asset in groups.assets:
        root = asset.root
        # Footing queries use this view layer's evaluated geometry. A hidden
        # asset can still receive export checks without guessing its support.
        if not root.get(game_assets.ROOT_KEY) or layer.objects.get(root.name) != root:
            continue
        if not all(mesh.visible_get(view_layer=layer, viewport=viewport) for mesh in asset.meshes):
            continue
        try:
            report = asset_check.inspect(context, root)
        except (TypeError, RuntimeError, ValueError):
            item = Issue(root.session_uid, root.name, tr('Asset hierarchy could not be checked'), category='STRUCTURE')
            issues[root.session_uid, item.message] = item
            continue
        for issue in report.issues:
            obj = context.scene.objects.get(issue.target)
            if obj is not None and not game_assets.is_generated_helper(obj):
                item = Issue(obj.session_uid, obj.name, issue.message, issue.detail, 'STRUCTURE')
                issues[obj.session_uid, issue.message] = item
    return list(issues.values())


def inspect_export(context, *, scope=None):
    if scope is None:
        _, targets = asset_delivery.export_targets(context)
        groups = None
    else:
        groups = audit_scope(context, scope)
        targets = groups.targets
    depsgraph = context.evaluated_depsgraph_get()
    scale = context.scene.unit_settings.scale_length if context.scene.unit_settings.system != 'NONE' else 1.0
    meshes, triangles, uv_missing = 0, 0, 0
    corners, issues, image_cache = [], [], {}
    for obj in sorted(targets, key=_natural_key):
        if _is_collision(obj):
            continue

        def warn(message, detail='', *, category='GEOMETRY'):
            issues.append(Issue(obj.session_uid, obj.name, tr(message), detail, category))

        name = obj.name
        if name.strip() != name or _NUMBER_SUFFIX.search(name) or _UNSAFE_NAME.search(name):
            warn('Review the export name', category='CONVENTION')
        if any(abs(value - 1.0) > 1e-4 for value in obj.scale):
            warn('Local scale differs from 1', ' × '.join(f'{value:.3g}' for value in obj.scale),
                 category='CONVENTION')
        if obj.type != 'MESH':
            continue

        meshes += 1
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.data
        if mesh is None or not mesh.polygons:
            warn('No mesh faces to export')
            continue
        count = sum(len(face.vertices) - 2 for face in mesh.polygons)
        triangles += count
        if count > _TRIANGLE_WARNING:
            warn('Review the triangle count', tr('{count:,} triangles', count=count))
        dimensions = tuple(value * scale for value in evaluated.dimensions)
        if any(not isfinite(value) for value in dimensions) or max(dimensions) <= 1e-5:
            warn('Review the mesh dimensions')
        else:
            corners.extend(evaluated.matrix_world @ Vector(corner) for corner in evaluated.bound_box)

        slots = tuple(slot.material for slot in evaluated.material_slots)
        used = {face.material_index for face in mesh.polygons}
        if any(index >= len(slots) or slots[index] is None for index in used):
            warn('Faces have no assigned material')
        textures = False
        missing = set()
        for index in used:
            if index < len(slots) and slots[index]:
                has_images, names = _material_textures(slots[index], image_cache)
                textures |= has_images
                missing.update(names)
        if not mesh.uv_layers:
            uv_missing += 1
            if textures:
                warn('Textured mesh has no UV map')
        for image in sorted(missing):
            warn('Missing image texture', image)

    if not meshes:
        message = ('No editable assets were found in this scope.' if groups else
                   'The selection has no mesh objects to inspect.')
        raise ValueError(message)
    dimensions = (tuple((max(vertex[axis] for vertex in corners) - min(vertex[axis] for vertex in corners)) * scale
                        for axis in range(3)) if corners else ())
    if groups is not None:
        issues = _structure_issues(context, groups) + sorted(issues, key=lambda issue: issue.category == 'CONVENTION')
    return Report(meshes, triangles, uv_missing, dimensions, tuple(issues), scope=scope,
                  assets=len(groups.assets) if groups else 0, excluded=groups.excluded if groups else None)


class BR_OT_InspectExportReadiness(bpy.types.Operator):
    bl_idname = 'blendrelay.inspect_export_readiness'
    bl_label = 'Inspect Export Readiness'
    bl_description = 'Check export names, size, scale, triangles, materials, UV maps and image paths'

    @classmethod
    def poll(cls, context):
        if context.mode != 'OBJECT' or not context.selected_objects:
            cls.poll_message_set(tr('Select one or more visible meshes or an asset root.'))
            return False
        return True

    def execute(self, context):
        try:
            report = inspect_export(context)
        except ValueError as error:
            game_assets.tool_report(self, context, tr(str(error)), 'WARNING')
            return {'CANCELLED'}
        _publish_report(context, report)
        game_assets.tool_report(self, context, tr('Export inspection found {count} items to review', count=len(report.issues)))
        return {'FINISHED'}


class BR_OT_InspectAllAssets(bpy.types.Operator):
    bl_idname = 'blendrelay.inspect_all_assets'
    bl_label = 'Inspect All Assets'
    bl_description = 'Inspect organized and independent game assets without modifying the scene'
    scope: bpy.props.EnumProperty(items=_AUDIT_SCOPES, default='VISIBLE', options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and context.scene is not None

    def execute(self, context):
        try:
            report = inspect_export(context, scope=self.scope)
        except ValueError as error:
            game_assets.tool_report(self, context, tr(str(error)), 'WARNING')
            return {'CANCELLED'}
        _publish_report(context, report)
        game_assets.tool_report(self, context, tr('Inspected {assets} assets and found {count} items to review',
                                               assets=report.assets, count=len(report.issues)))
        return {'FINISHED'}


def _publish_report(context, report):
    _reports[context.scene.as_pointer()] = report
    if context.screen:
        for area in context.screen.areas:
            area.tag_redraw()


class BR_OT_LocateExportIssue(bpy.types.Operator):
    bl_idname = 'blendrelay.locate_export_issue'
    bl_label = 'Locate Export Issue'
    bl_options = {'INTERNAL'}

    index: bpy.props.IntProperty(min=0, options={'SKIP_SAVE'})
    page_delta: bpy.props.IntProperty(min=-1, max=1, options={'SKIP_SAVE'})
    issue_filter: bpy.props.EnumProperty(
        items=[('KEEP', 'Keep current filter', ''), *((key, label, '') for key, label in _ISSUE_FILTERS)],
        default='KEEP', options={'SKIP_SAVE', 'HIDDEN'})

    def execute(self, context):
        report = _reports.get(context.scene.as_pointer())
        if report is None:
            return {'CANCELLED'}
        if self.issue_filter != 'KEEP':
            report.issue_filter, report.page = self.issue_filter, 0
            if context.area:
                context.area.tag_redraw()
            return {'FINISHED'}
        if self.page_delta:
            max_page = max(0, (len(report.displayed_issues()) - 1) // _PAGE_SIZE)
            report.page = min(max_page, max(0, report.page + self.page_delta))
            if context.area:
                context.area.tag_redraw()
            return {'FINISHED'}
        if self.index >= len(report.issues):
            return {'CANCELLED'}
        target = report.issues[self.index].target
        obj = next((item for item in context.scene.objects if item.session_uid == target), None)
        area = game_assets.asset_viewport(context)
        if not obj or not area:
            game_assets.tool_report(
                self, context, tr('The reported object is hidden or no longer in this view. Run the check again.'), 'WARNING')
            return {'CANCELLED'}
        layer = context.view_layer
        space = area.spaces.active
        if layer.objects.get(obj.name) == obj and obj.visible_get(view_layer=layer, viewport=space):
            return bpy.ops.blendrelay.locate_asset_issue(target=obj.name)

        # Frame a hidden object's recorded location without changing its
        # visibility, the current local view or the scene selection.
        view = space.region_3d
        if view is None:
            return {'CANCELLED'}
        if obj.type == 'MESH':
            corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
            view.view_location = sum(corners, Vector()) / len(corners)
        else:
            view.view_location = obj.matrix_world.translation
        view.view_distance = max(0.5, obj.dimensions.length * 1.5)
        if view.view_perspective == 'CAMERA':
            view.view_perspective = 'PERSP'
        area.tag_redraw()
        game_assets.tool_report(self, context, tr('Framed the location of a hidden object.'))
        return {'FINISHED'}


def draw_report(layout, context):
    report = _reports.get(context.scene.as_pointer())
    if not report:
        return
    box = layout.box()
    box.label(text=tr('Scene Asset Inspection' if report.scope else 'Export Inspection'), icon='VIEWZOOM')
    if report.scope:
        row = box.row(align=True)
        for scope, label, _description in _AUDIT_SCOPES:
            button = row.operator(BR_OT_InspectAllAssets.bl_idname, text=tr(label), depress=report.scope == scope)
            button.scope = scope
        box.label(text=tr('{count} asset groups inspected', count=report.assets))
        for kind, count in report.excluded.items():
            if count:
                box.label(text=tr(_EXCLUSION_LABELS[kind], count=count))
    box.label(text=tr('{objects} meshes · {triangles:,} triangles', objects=report.objects, triangles=report.triangles))
    if report.dimensions:
        size = ' × '.join(f'{value:.3g}' for value in report.dimensions)
        box.label(text=tr('Overall size {size} m', size=size))
    if report.uv_missing:
        box.label(text=tr('{count} meshes without UV maps', count=report.uv_missing))
    if not report.issues:
        box.label(text=tr('No issues found in these checks.'), icon='CHECKMARK')
        return
    if report.scope:
        row = box.row(align=True)
        for key, label in _ISSUE_FILTERS:
            button = row.operator(BR_OT_LocateExportIssue.bl_idname, text=tr(label), depress=report.issue_filter == key)
            button.issue_filter = key
    displayed = report.displayed_issues()
    if not displayed:
        box.label(text=tr('No issues of this type in the report.'), icon='CHECKMARK')
        return
    box.label(text=tr('{count} issues · Click to locate', count=len(displayed)))
    start = report.page * _PAGE_SIZE
    for index, issue in displayed[start:start + _PAGE_SIZE]:
        box.operator(BR_OT_LocateExportIssue.bl_idname, text=issue.name, icon='ZOOM_SELECTED').index = index
        box.label(text=issue.message)
        for detail in filter(None, issue.detail.split(' · ')):
            box.label(text=detail)
    if len(displayed) > _PAGE_SIZE:
        pages = (len(displayed) - 1) // _PAGE_SIZE + 1
        row = box.row(align=True)
        prev = row.row()
        prev.enabled = report.page > 0
        prev.operator(BR_OT_LocateExportIssue.bl_idname, text='', icon='TRIA_LEFT').page_delta = -1
        row.label(text=f'{report.page + 1} / {pages}')
        following = row.row()
        following.enabled = report.page < pages - 1
        following.operator(BR_OT_LocateExportIssue.bl_idname, text='', icon='TRIA_RIGHT').page_delta = 1


@bpy.app.handlers.persistent
def clear_reports(*_args):
    _reports.clear()


CLASSES = (BR_OT_SelectSameModel, BR_OT_BatchRenameAssets, BR_OT_InspectExportReadiness,
           BR_OT_InspectAllAssets, BR_OT_LocateExportIssue)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        handlers.append(clear_reports)


def unregister():
    for handlers in (bpy.app.handlers.redo_post, bpy.app.handlers.undo_post, bpy.app.handlers.load_pre):
        handlers.remove(clear_reports)
    clear_reports()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
