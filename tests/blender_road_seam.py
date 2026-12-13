"""Run with Blender in background mode and factory settings."""

from pathlib import Path
import sys
from types import SimpleNamespace

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from blendrelay_blender import asset_road, game_assets


def road(name, west, east):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(west, -1, 0), (east, -1, 0), (east, 1, 0), (west, 1, 0)], [], [(0, 1, 2, 3)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


context = bpy.context
context.scene.unit_settings.system = 'NONE'
context.scene.unit_settings.scale_length = 2.0
left = road('Dirt Road West', -2., 0.)
right = road('Dirt Road East', .24, 2.)
for obj in context.selected_objects:
    obj.select_set(False)
left.select_set(True)
right.select_set(True)
context.view_layer.objects.active = left

left.data.materials.append(None)
left.data.materials.append(bpy.data.materials.new('Mesh material'))
left.data.polygons[0].material_index = 1
left.material_slots[1].link = 'OBJECT'
surface = bpy.data.materials.new('Visible road surface')
left.material_slots[1].material = surface
context.view_layer.update()

roads = asset_road.selected_roads(context)
assert roads == (left, right)
plan = asset_road.analyze(context, roads)
assert plan.can_apply and abs(plan.gap - .24) < 1e-5, (plan.reason, plan.gap)
patch = asset_road.apply_patch(context, roads, plan)
assert patch.data.polygons[0].material_index == 1 and patch.material_slots[1].material == surface
assert len(patch.material_slots) == 2 and patch.material_slots[0].material is None
patch.name = '補面 A'
context.view_layer.update()
assert asset_road.analyze(context, roads).reason == 'This seam already has a patch.'

left.select_set(False)
patch.select_set(True)
assert not asset_road.selected_roads(context)
operator = SimpleNamespace(report=lambda *_: None)
assert asset_road.BR_OT_RepairRoadSeam.invoke(operator, context, None) == {'CANCELLED'}
assert game_assets._tool_feedback[context.scene.as_pointer()] == (
    'WARNING', 'Select exactly two road surfaces in Object Mode.')
asset_road.register()
try:
    assert bpy.ops.blendrelay.repair_road_seam() == {'CANCELLED'}
    assert game_assets._tool_feedback[context.scene.as_pointer()] == (
        'WARNING', 'Open the road repair preview to apply a patch.')
finally:
    asset_road.unregister()
print('PASS road seam: scene units, object material override, duplicate detection and invalid-selection feedback')
