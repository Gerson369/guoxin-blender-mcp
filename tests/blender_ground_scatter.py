"""Run with Blender in background mode and factory settings."""

from pathlib import Path
import sys
from math import cos, pi, sin

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from blendrelay_blender import scatter_ground


def mesh_object(name, pieces):
    vertices, faces = [], []
    for coords, polygons in pieces:
        offset = len(vertices)
        vertices.extend(coords)
        faces.extend(tuple(index + offset for index in polygon) for polygon in polygons)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def cap(x, z, radius, corners):
    return [(x + radius * cos(2 * pi * angle / corners),
             radius * sin(2 * pi * angle / corners), z) for angle in range(corners)]


def forest(trees):
    stems, crowns = [], []
    for x, base in trees:
        height = 3.
        stems.append((cap(x, base, .08, 5) + cap(x, base + .88 * height, .05, 5),
                      [(index, (index + 1) % 5, (index + 1) % 5 + 5, index + 5) for index in range(5)]))
        for rim, tip in scatter_ground._CROWN_LEVELS:
            crowns.append((cap(x, base + rim * height, .55, 8) + [(x, 0., base + tip * height)],
                           [tuple(reversed(range(8))), *((i, (i + 1) % 8, 8) for i in range(8))]))
    for batch in range(5):
        mesh_object(f'Scatter Batch {batch}', crowns if batch == 0 else ())
    return mesh_object('Scatter Batch 5', stems)


def patch(x, z=0, slope=0, left=-1, right=1, flipped=False):
    return ([(x + dx, y, z + slope * dx) for dx, y in
             ((left, -1), (right, -1), (right, 1), (left, 1))],
            [(3, 2, 1, 0) if flipped else (0, 1, 2, 3)])


def shifts(plan):
    return {round(move.base.x): move.target.z - move.base.z for move in plan.items}


def verify():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    context = bpy.context
    ground = mesh_object('Terrain test', [
        patch(0, flipped=True, z=-.5), patch(0),   # Bottom of solid ground is not another top.
        patch(6, slope=4.5),                      # Whole root can sit on a steep slope.
        patch(12, slope=4.5, right=.005),          # Only part of the root would have support.
        patch(18),                                # Long shaft can move with explicit target.
        patch(24), patch(24, z=4, flipped=True),  # Do not drop through the underside.
        patch(30, z=1),                           # Too high for an explicit drop.
        patch(36),                                # Near water remains protected.
        patch(42, left=-.009, right=.009),         # Center alone must not count as a supported tree.
    ])
    mesh_object('Water caution', [patch(36, z=4)])
    trunk = forest(((0, 1), (6, 1.3), (12, 1.3), (18, 7), (24, 7), (30, .6), (36, 7), (42, .01)))

    auto = scatter_ground.plan(context, trunk)
    assert set(shifts(auto)) == {0, 6, 30}, auto.skip_reasons
    explicit = scatter_ground.plan(context, trunk, ground=ground)
    assert set(shifts(explicit)) == {0, 6, 18}, explicit.skip_reasons
    assert shifts(explicit)[18] < -7
    issues = {round(issue.base.x): issue.reason for issue in explicit.issues}
    assert issues == {12: 'steep', 24: 'overhang', 30: 'excess_shift',
                      36: 'submerged', 42: 'uneven_ground'}, issues
    for item in explicit.items:
        assert len(item.moves) == 2 and item.moves[0].source == trunk
        assert abs(item.moves[0].delta_z - item.moves[1].delta_z) < .005
    before = tuple(tuple(vertex.co) for vertex in trunk.data.vertices)
    assert scatter_ground.apply(context, explicit) == 3
    after = tuple(tuple(vertex.co) for vertex in trunk.data.vertices)
    assert all(old[:2] == new[:2] for old, new in zip(before, after))
    for index in (2, 4, 5, 6, 7):
        assert before[index * 10:(index + 1) * 10] == after[index * 10:(index + 1) * 10]
    repeat = scatter_ground.plan(context, trunk, ground=ground)
    assert not repeat.items and repeat.already == 3 and repeat.skipped == 5, repeat.skip_reasons
    print('PASS scatter footprint, bounded explicit ground, matching crowns, overhang and water')


if __name__ == '__main__':
    verify()
