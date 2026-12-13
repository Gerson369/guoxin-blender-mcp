# SPDX-License-Identifier: GPL-3.0-or-later
"""Classify scene meshes without changing the view, selection or scene data."""

from dataclasses import dataclass
import re

import bpy

from . import asset_delivery, game_assets, scatter_ground

# Keep name heuristics narrow. The explicit selection and ordinary exporter still
# accept things such as terrain, water and LODs when asked to work on them.
_WORLD_MESH = re.compile(
    r'^(?:地形|地面|地表|山体地形|山脊与层崖|断崖阶岩|水路|水面|流纹|水纹|定位|参考|锁点|屋基轴|'
    r'Terrain\b|Landscape\b|Ground\b|Water(?:[ .]\d+)?$|(?:Water|River)\s+(?:surface|plane|body)\b|'
    r'Guide\b|Reference\b|Marker\b)', re.I,
)
_ARCHIVE = re.compile(r'备份|修整前|归档|\b(?:backup|archive)\b', re.I)


@dataclass(frozen=True)
class Asset:
    root: bpy.types.Object
    meshes: tuple[bpy.types.Object, ...]


@dataclass(frozen=True)
class Scope:
    assets: tuple[Asset, ...]
    scatter: tuple[bpy.types.Object, ...]
    excluded: dict[str, int]

    @property
    def targets(self):
        return frozenset(item for asset in self.assets for item in (asset.root, *asset.meshes))


def _world_mesh(obj):
    return bool(_WORLD_MESH.search(obj.name) or _ARCHIVE.search(obj.name)
                or (obj.users_collection and all(_ARCHIVE.search(item.name) for item in obj.users_collection)))


def _owned(obj):
    return obj.is_editable and not obj.override_library and not obj.library


def _render_mesh(obj):
    return obj.type == 'MESH' and obj.data is not None


def _root_for(mesh, render_meshes, assembly_roots):
    anchor = mesh
    parent = mesh.parent
    while parent:
        if parent in assembly_roots or parent in render_meshes:
            anchor = parent
        parent = parent.parent
    return anchor


def collect(context, scope='VISIBLE'):
    """Gather editable render meshes and assign each to exactly one assembly."""

    if scope == 'SELECTED':
        if not context.selected_objects:
            return Scope((), (), {})
        _, candidates = asset_delivery.export_targets(context)
    elif scope == 'SCENE':
        candidates = context.scene.objects
    elif scope == 'VISIBLE':
        area = game_assets.asset_viewport(context)
        viewport = area.spaces.active if area else None
        layer = context.view_layer
        candidates = (obj for obj in layer.objects if obj.visible_get(view_layer=layer, viewport=viewport))
    else:
        raise ValueError(scope)

    render_meshes, assembly_roots = set(), set()
    scatter = []
    excluded = dict.fromkeys(('terrain', 'scatter', 'generated', 'linked'), 0)
    for obj in candidates:
        if obj.type == 'EMPTY' and (obj.get(game_assets.ROOT_KEY) or obj.asset_data) and _owned(obj):
            assembly_roots.add(obj)
        if not _render_mesh(obj):
            continue
        if obj.get(game_assets.GENERATED_MESH_KIND) == 'COLLISION' or (
                scope != 'SELECTED' and game_assets.is_generated_helper(obj)):
            excluded['generated'] += 1
        elif scope != 'SELECTED' and scatter_ground.is_scatter_batch(obj):
            scatter.append(obj)
            excluded['scatter'] += 1
        elif scope != 'SELECTED' and (not _owned(obj) or obj.data.library):
            excluded['linked'] += 1
        elif scope != 'SELECTED' and not obj.asset_data and _world_mesh(obj):
            excluded['terrain'] += 1
        else:
            render_meshes.add(obj)

    groups = {}
    for obj in sorted(render_meshes, key=lambda item: item.name):
        anchor = _root_for(obj, render_meshes, assembly_roots)
        groups.setdefault(anchor, []).append(obj)
    return Scope(tuple(Asset(root, tuple(groups[root])) for root in sorted(groups, key=lambda item: item.name)),
                 tuple(sorted(scatter, key=lambda item: item.name)), excluded)
