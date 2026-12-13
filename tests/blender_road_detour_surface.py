"""Run road surface recognition and mesh validation in Blender background mode."""
from pathlib import Path
import sys
from unittest.mock import patch

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from blendrelay_blender import road_detour_surface as surface, route_probe


def plane(name, vertices, faces, material=None):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    if material:
        mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def rectangle(name, xmin, xmax, ymin, ymax, z, material=None):
    return plane(name, ((xmin, ymin, z), (xmax, ymin, z), (xmax, ymax, z), (xmin, ymax, z)),
                 ((0, 1, 2, 3),), material)


def points(*positions):
    return tuple(Vector(position) for position in positions)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    context = bpy.context
    mat = bpy.data.materials.new('土路 · 实体显示')
    terrain = rectangle('地形', -7, 7, -5, 5, 0)
    road = rectangle('雨渡驿 · 村道夯土（可选）', -7, 7, -1, 1, .022, mat)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, .62))
    fence = context.active_object
    fence.name, fence.dimensions = '驿舍·木篱笆', (.18, 2.30, 1.24)
    context.view_layer.update()
    line = points((-3, 0, .022), (3, 0, .022))
    check = route_probe.analyze(context, line)
    assert any(issue.obstacle == fence.name for issue in check.issues), check.issues
    detected = surface.recognize(context, line)
    assert detected and detected.source == road and detected.hit(line[0]).material_index == 0
    assert not detected.contains(Vector((0, 2.00, 0)))
    assert surface.fits_existing(detected, line, .90)
    settings = dict(width_m=.90, height_m=1.70, step_m=.25, slope_deg=35)
    try:
        surface.prepare(context, detected, line, **settings)
    except ValueError:
        pass
    else:
        raise AssertionError('A strip may not run through the fence.')
    detour = points((-3, 0, .022), (-1, 1.90, 0), (1, 1.90, 0), (3, 0, .022))
    assert not surface.fits_existing(detected, detour, .90)
    source_vertices = tuple(tuple(vertex.co) for vertex in road.data.vertices)
    fence_transform = fence.matrix_world.copy()
    original_objects = set(bpy.data.objects)
    plan = surface.prepare(context, detected, detour, **settings)
    assert plan.off_road and plan.width_m >= settings['width_m']
    assert plan.preview_lines and set(bpy.data.objects) == original_objects
    strip = surface.apply(context, plan)
    assert strip.get(surface.DETOUR_MARK)
    assert len(strip.data.polygons) == len(plan.triangles)
    assert strip.data.materials[0] == mat and strip.data.uv_layers.active
    assert tuple(tuple(vertex.co) for vertex in road.data.vertices) == source_vertices
    assert fence.matrix_world == fence_transform and terrain in set(context.scene.objects)
    assert all(face.normal.z > 0 for face in strip.data.polygons)

    tight = points((3.1, 0, .022), (3.7, 0, .022), (3.75, .086, .022), (3.75, .31, .022),
                   (3.80, .40, .022), (5.7, .40, .022))
    with patch.object(surface, 'delaunay_2d_cdt', wraps=surface.delaunay_2d_cdt) as union:
        tight_plan = surface.prepare(context, detected, tight, **settings)
        assert union.called and tight_plan.triangles

    rectangle('主河', -.4, .4, 1.50, 2.50, .06)
    context.view_layer.update()
    try:
        surface.prepare(context, detected, detour, **settings)
    except ValueError:
        pass
    else:
        raise AssertionError('A strip may not be paved across water.')

    mixed = plane('地形 · 另一个场地', ((10, -1, 0), (12, -1, 0), (14, -1, 0),
                  (10, 1, 0), (12, 1, 0), (14, 1, 0)), ((0, 1, 4, 3), (1, 2, 5, 4)))
    mixed.data.materials.append(mat)
    mixed.data.materials.append(bpy.data.materials.new('草地'))
    mixed.data.polygons[1].material_index = 1
    context.view_layer.update()
    detected = surface.recognize(context, points((10.2, 0, 0), (11.8, 0, 0)))
    assert detected and detected.source == mixed and not detected.contains(Vector((13, 0, 0)))
    print('BLENDRELAY_ROAD_DETOUR_SURFACE_PASSED')


if __name__ == '__main__':
    main()
