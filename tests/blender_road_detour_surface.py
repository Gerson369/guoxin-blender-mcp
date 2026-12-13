"""Run road surface recognition and mesh validation in Blender background mode."""
from pathlib import Path
import sys
from unittest.mock import patch

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from blendrelay_blender import road_detour_surface as surface, route_auto, route_check, route_probe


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


def check_pinned_road(context, material):
    mixed = plane('村道网 · 黄色与浅侧路', ((16, -2, 0), (18, -2, 0), (20, -2, 0),
                  (16, 2, 0), (18, 2, 0), (20, 2, 0)), ((0, 1, 4, 3), (1, 2, 5, 4)))
    mixed.data.materials.append(material)
    mixed.data.materials.append(bpy.data.materials.new('支路 · 浅石'))
    mixed.data.polygons[1].material_index = 1
    old_patch = rectangle('Road detour strip', 16, 18, -1, 1, .04, material)
    old_patch[surface.DETOUR_MARK] = True
    old_patch.select_set(True)
    context.view_layer.objects.active = old_patch
    context.view_layer.update()
    assert surface.recognize(context) is None
    assert surface.recognize(context, source=old_patch) is None

    down = Vector((0, 0, -1))
    a = surface.pick(context, Vector((17, 0, 3)), down, 6)
    assert a and a.source == mixed and a.material_index == 0 and abs(a.point.z) < 1e-6
    b = surface.pick(context, Vector((19, 0, 3)), down, 6)
    assert b and b.source == mixed and b.material_index == 1
    assert surface.pick(context, Vector((19, 0, 3)), down, 6, source=a.source, material_index=a.material_index) is None

    lane = surface.recognize(context, points((16.3, 0, 0), (17.8, 0, 0)), source=a.source,
                             material_index=a.material_index)
    assert lane and lane.pinned and lane.contains(a.point) and not lane.contains(b.point)
    assert lane.bounds[1].x == 18.0
    assert surface.recognize(context, (b.point,), source=a.source, material_index=a.material_index) is None
    assert surface.recognize(context, (b.point,), source=old_patch) is None
    try:
        surface.prepare(context, lane, (a.point, b.point), width_m=.90, height_m=1.70, step_m=.25, slope_deg=35)
    except ValueError as error:
        assert 'reconnect' in str(error)
    else:
        raise AssertionError('The repair cannot reconnect to an unselected lane.')

    roof = rectangle('屋面 · 挡住下方路面', 16, 18, -1, 1, .8)
    context.view_layer.update()
    assert surface.pick(context, Vector((17, 0, 3)), down, 6) is None
    bpy.data.objects.remove(roof, do_unlink=True)


def check_obsolete_preview(context, material):
    road = rectangle('Village Road', 25, 35, -5, 5, .022, material)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(30, 0, .62))
    fence = context.active_object
    fence.name, fence.dimensions = 'Fence', (.18, 1.4, 1.24)
    line = points((27, 0, .022), (33, 0, .022))
    context.view_layer.update()
    review = route_check._store_review(context, line, road.name)
    assert route_check._preview_detour(context, review), review.detour_note
    before = set(context.scene.objects)
    fence.location.y = 4.5
    try:
        route_check._apply_detour(context, review)
    except ValueError as error:
        assert str(error) == 'The route issue changed. Recheck the route.'
    else:
        raise AssertionError('A detour was applied to an obstruction that had moved away.')
    assert review.detour is None and not review.result.issues
    assert set(context.scene.objects) == before
    for obj in (fence, road):
        bpy.data.objects.remove(obj, do_unlink=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    context = bpy.context
    mat = bpy.data.materials.new('土路 · 实体显示')
    route_check.register()
    check_obsolete_preview(context, mat)
    terrain = rectangle('地形', -7, 7, -5, 5, 0)
    road = rectangle('雨渡驿 · 村道夯土（可选）', -7, 7, -1, 1, .022, mat)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, .62))
    fence = context.active_object
    fence.name, fence.dimensions = '驿舍·木篱笆', (.18, 2.30, 1.24)
    context.view_layer.update()
    line = points((-3, 0, .022), (3, 0, .022))
    check = route_probe.analyze(context, line)
    assert any(issue.obstacle == fence.name for issue in check.issues), check.issues
    limits = dict(width_m=.80, height_m=1.70, step_m=.25, slope_deg=35)
    assert route_auto.seed(context, limits), 'explicitly selecting the fence still checks its crossing'
    fence.select_set(False)
    road.select_set(True)
    context.view_layer.objects.active = road
    assert surface.recognize(context).source == road
    assert route_auto.seed(context, limits) is None, 'selecting a road must not guess a crossing'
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
    check_pinned_road(context, mat)
    print('BLENDRELAY_ROAD_DETOUR_SURFACE_PASSED')


if __name__ == '__main__':
    main()
