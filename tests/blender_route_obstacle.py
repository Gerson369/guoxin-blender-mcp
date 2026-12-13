"""Run with Blender --background --factory-startup --python-exit-code 1 --python."""

from pathlib import Path
import sys
from unittest.mock import patch

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from blendrelay_blender import game_assets, route_obstacle, route_probe

LIMITS = dict(width_m=.8, height_m=1.7, step_m=.25, slope_deg=35.)
POINTS = ((-3.5, 0, .012), (3.5, 0, .012))


def box(name, location, size):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    obj = bpy.context.object
    obj.name = name
    obj.scale = size
    return obj


def fixture():
    context = bpy.context
    for obj in tuple(context.scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    terrain = box('Terrain', (0, 0, -.10), (16, 14, .20))
    road = box('Road', (0, 0, .006), (10, 1.8, .012))
    context.view_layer.update()
    return context, (terrain, road)


def active_issue(context, obj):
    result = route_probe.analyze(context, POINTS, **LIMITS)
    return next(issue for issue in result.issues if issue.obstacle == obj.name)


def assert_static(before):
    for obj, location, mesh in before:
        assert obj.location == location and obj.data == mesh, obj.name


def check_one(name, width):
    context, scene_objects = fixture()
    blocker = box(name, (0, 0, .63), (.27, width, 1.26))
    context.view_layer.update()
    before = tuple((obj, obj.location.copy(), obj.data) for obj in scene_objects)
    original = blocker.location.copy()
    outcome = route_obstacle.relocate(context, POINTS, active_issue(context, blocker), LIMITS)
    assert outcome.name == blocker.name and not outcome.result.issues
    assert abs((blocker.location - original).y) > .9 and abs(blocker.location.z - original.z) < 1e-6
    assert_static(before)


def check_house():
    context, scene_objects = fixture()
    root = bpy.data.objects.new('House Asset', None)
    context.scene.collection.objects.link(root)
    root[game_assets.ROOT_KEY] = True
    shell = box('House Wall', (0, 0, .95), (.30, 1.40, 1.9))
    roof = box('House Roof', (0, 0, 2.0), (.60, 1.65, .20))
    shell.parent = roof.parent = root
    context.view_layer.update()
    start_shell, start_roof = shell.matrix_world.translation.copy(), roof.matrix_world.translation.copy()
    before = tuple((obj, obj.location.copy(), obj.data) for obj in scene_objects)
    outcome = route_obstacle.relocate(context, POINTS, active_issue(context, shell), LIMITS)
    assert outcome.name == root.name and not outcome.result.issues
    assert (root.location - (shell.matrix_world.translation - start_shell)).length < 1e-5
    assert (root.location - (roof.matrix_world.translation - start_roof)).length < 1e-5
    assert_static(before)


def check_rollback():
    context, _ = fixture()
    blocker = box('Fence', (0, 0, .63), (.27, 1.2, 1.26))
    context.view_layer.update()
    issue = active_issue(context, blocker)
    original = blocker.location.copy()
    with patch.object(route_obstacle, '_resolved', return_value=False) as checked:
        try:
            route_obstacle.relocate(context, POINTS, issue, LIMITS)
        except ValueError as error:
            assert str(error) == route_obstacle._NO_PLACEMENT
        else:
            raise AssertionError('Unvalidated relocation was accepted')
        assert checked.call_count > 0
    assert blocker.location == original


def check_unsafe():
    for name in ('House Wall', '散植批次 5', '松树树干', '低木篱1桩'):
        context, _ = fixture()
        blocker = box(name, (0, 0, .63), (.27, 1.2, 1.26))
        context.view_layer.update()
        issue = active_issue(context, blocker)
        original = blocker.location.copy()
        try:
            route_obstacle.relocate(context, POINTS, issue, LIMITS)
        except ValueError as error:
            assert str(error) == route_obstacle._LOOSE
        else:
            raise AssertionError('Unconfirmed asset or scatter batch was moved')
        assert blocker.location == original


if __name__ == '__main__':
    for label, width in (('Fence', 1.6), ('Small Tree', .42), ('Tall Grass', .72)):
        check_one(label, width)
    check_house()
    check_rollback()
    check_unsafe()
    print('PASS fenced, tree, grass, whole house, exact rollback, ambiguous asset and scatter protection')
