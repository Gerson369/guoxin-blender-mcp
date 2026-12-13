"""Run in Blender background mode to verify model matching and selection."""

from pathlib import Path
import sys

import bpy
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from blendrelay_blender import asset_batch, game_assets


def verify():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    game_assets.register()
    asset_batch.register()
    context = bpy.context

    bpy.ops.mesh.primitive_cube_add()
    seed = context.object
    seed.name = '低木篱0桩'
    seed.data.transform(Matrix.Diagonal((.08, .08, .70, 1)))

    def copy(name, x, *, linked=False):
        obj = seed.copy()
        if not linked:
            obj.data = seed.data.copy()
        obj.name = name
        obj.location.x = x
        context.collection.objects.link(obj)
        return obj

    variant = copy('低木篱0桩.004', 2)
    variant.data.transform(Matrix.Diagonal((1.01, .95, 1.1, 1)))
    rebased = copy('Duplicate with independent data', 4)
    rebased.data.transform(Matrix.Translation((2, 1, 3)))
    copy('低木篱0桩.005', 6, linked=True).hide_set(True)
    copy('低木篱0横杆', 8, linked=True)
    different = copy('低木篱0桩.006', 10)
    different.data.transform(Matrix.Diagonal((3, 3, .4, 1)))
    context.view_layer.update()

    assert set(asset_batch.same_model_objects(context, seed)) == {seed, variant, rebased}
    assert bpy.ops.blendrelay.select_same_model() == {'FINISHED'}
    assert set(context.selected_objects) == {seed, variant, rebased}
    assert context.view_layer.objects.active == seed

    for obj in tuple(context.selected_objects):
        obj.select_set(False)
    different.select_set(True)
    context.view_layer.objects.active = different
    assert bpy.ops.blendrelay.select_same_model() == {'CANCELLED'}
    assert context.selected_objects == [different]


if __name__ == '__main__':
    verify()
