"""Run with Blender in background mode to check selection of whole garden plots."""

from math import cos, radians, sin
from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from blendrelay_blender import game_assets


def select_part(obj):
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    return bpy.ops.blendrelay.select_whole_asset()


def verify():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    game_assets.register()
    angle = radians(41)

    def piece(name, offset, z, dimensions):
        bpy.ops.mesh.primitive_cube_add(location=(-offset * sin(angle), offset * cos(angle), z))
        obj = bpy.context.object
        obj.name = name
        obj.dimensions = dimensions
        obj.rotation_euler.z = angle
        return obj

    first = piece('菜圃土床 0', 0, 0, (8, 2, .2))
    first_rows = (piece('田畦', -.5, .15, (7, .3, .1)),
                  piece('田畦.001', .5, .15, (7, .3, .1)))
    second = piece('菜圃土床 1', 2.2, 0, (8, 2, .2))
    second_row = piece('田畦.002', 2.2, .15, (7, .3, .1))
    piece('田畦.003', 0, .15, (7, .3, .1)).hide_set(True)
    piece('低木篱0横杆', 0, .15, (7, .3, .1))
    floating = piece('田畦.004', 0, 3, (7, .3, .1))
    bpy.context.view_layer.update()

    # The two beds overlap in their world bounding boxes and all pieces share
    # one collection. Membership follows the rotated soil surface.
    for parts in ((first, *first_rows), (second, second_row)):
        for part in parts:
            assert select_part(part) == {'FINISHED'}
            assert set(bpy.context.selected_objects) == set(parts)
            assert bpy.context.view_layer.objects.active == part

    assert select_part(floating) == {'CANCELLED'}
    assert bpy.context.selected_objects == [floating]

    # Two coincident beds are ambiguous and should not absorb shared rows.
    piece('菜圃土床 2', 0, 0, (8, 2, .2))
    bpy.context.view_layer.update()
    assert select_part(first_rows[0]) == {'CANCELLED'}
    assert bpy.context.selected_objects == [first_rows[0]]


if __name__ == '__main__':
    verify()
