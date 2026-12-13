"""Run with Blender in background mode and factory settings."""

from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from blendrelay_blender import game_assets, ground_batch

FACES = ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4),
         (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


def box_mesh(name, boxes):
    vertices, faces = [], []
    for x, y, z, width, depth, height in boxes:
        offset = len(vertices)
        vertices.extend((x + dx * width, y + dy * depth, z + dz * height)
                        for dz in (0, 1) for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 1)))
        faces.extend(tuple(offset + index for index in face) for face in FACES)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def fixture():
    ground_levels = [index * .12 for index in range(10)]
    box_mesh('Terrain steps', [(index * 3, 0, ground - .4, 2, 2, .4)
                               for index, ground in enumerate(ground_levels)])
    models = box_mesh('Joined props', [(index * 3 + .4, .4, ground + (.4 if index else 0), 1, 1, .5)
                                      for index, ground in enumerate(ground_levels)])
    # Explicit geometry for one attachment and one other prop in the same mesh.
    box_mesh('Terrain attachment test', [(0, 8, -.4, 8, 3, .4)])
    stack = box_mesh('Stack and crate', [(1, 9, .4, 1, 1, .5),
                                         (1.2, 9.2, .9, .6, .6, .6),
                                         (4, 9, .15, 1, 1, .5)])
    return ground_levels, models, stack


def coords(obj):
    return tuple(tuple(v.co) for v in obj.data.vertices)


def verify_buried_objects(context):
    ground = box_mesh('Terrain buried-asset pad', [(0, 36, -.35, 16, 4, .35)])
    pole = box_mesh('Buried pole', [(1, 37, -.5, .10, .10, 1)])
    joined = box_mesh('Mixed buried and floating poles', [(4, 37, -.5, .10, .10, 1),
                                                          (6, 37, .50, .10, .10, 1)])
    foundation = box_mesh('Cabin foundation', [(9, 37, -.5, 3, 2, .4)])
    roof = box_mesh('Cabin roof', [(9, 37, 1.2, 3, 2, .2)])
    root = bpy.data.objects.new('Cabin asset', None)
    context.scene.collection.objects.link(root)
    root[game_assets.ROOT_KEY] = True
    foundation.parent = roof.parent = root
    targets = (pole, joined, root)
    initial_coords = coords(joined)

    # Both automatic detection and a chosen ground can lift the same buried
    # parts, and lower a neighboring disconnected part in the very same mesh.
    for surface in (None, ground):
        pole.location.z = root.location.z = 0
        for vertex, point in zip(joined.data.vertices, initial_coords):
            vertex.co = point
        joined.data.update()
        plan = ground_batch.build_batch(context, targets, ground=surface, protect_connections=True)
        assert plan.to_apply == 4 and not plan.reasons, plan.reasons
        assert {item.obj: round(item.movement.z, 4) for item in plan.plans} == {pole: .50, root: .50}
        assert sorted(round(item.delta_z, 4) for parts in plan.parts for item in parts.items) == [-.50, .50]
        before = tuple(roof.matrix_world.translation)
        assert ground_batch.apply_batch(context, plan) == 4
        assert abs(roof.matrix_world.translation.z - before[2] - .50) < .001
        assert abs(min((pole.matrix_world @ vertex.co).z for vertex in pole.data.vertices)) < .001
        followup = ground_batch.build_batch(context, targets, ground=surface)
        assert followup.already == 4 and not followup.to_apply and not followup.reasons

    box_mesh('Terrain lower floor', [(0, 42, -.2, 4, 2, .2)])
    box_mesh('Terrain overhead floor', [(0, 42, 1.5, 4, 2, .2)])
    supported = box_mesh('Pole under floor', [(1, 43, 0, .12, .12, 1)])
    unchanged = ground_batch.build_batch(context, (supported,))
    assert unchanged.already == 1 and not unchanged.to_apply and not unchanged.reasons
    print('PASS automatic and explicit grounding lift buried rigid and joined assets; overhead floor ignored')


def verify():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    context = bpy.context
    ground_levels, models, stack = fixture()
    peer = bpy.data.objects.new('Linked copy', models.data)
    peer.location.x = 40
    context.scene.collection.objects.link(peer)
    before = coords(models)
    batch = ground_batch.build_batch(context, (models,))
    assert len(batch.parts) == 1 and batch.already == 1 and batch.to_apply == 9 and not batch.reasons
    assert coords(models) == before
    assert ground_batch.apply_batch(context, batch) == 9
    assert coords(peer) == before and models.data != peer.data
    after = coords(models)
    for index, expected in enumerate(ground_levels):
        indices = slice(index * 8, (index + 1) * 8)
        assert all(a[:2] == b[:2] for a, b in zip(after[indices], before[indices]))
        assert abs(min(point[2] for point in after[indices]) - expected) < .001
    rerun = ground_batch.build_batch(context, (models,))
    assert rerun.already == 10 and not rerun.to_apply and not rerun.reasons

    batch = ground_batch.build_batch(context, (stack,))
    assert batch.to_apply == 2 and not batch.reasons
    assert sorted(len(move.indices) for move in batch.parts[0].items) == [8, 16]
    assert ground_batch.apply_batch(context, batch) == 2
    assert abs(min(vertex.co.z for vertex in stack.data.vertices[8:16]) - .5) < .001

    box_mesh('Ground lip', [(2, 15, -.4, 3, 2, .4), (2, 15, -.27, .5, 2, .4),
                           (6, 15, -.4, 2, 2, .4)])
    split = box_mesh('Half-supported and floating', [(2.15, 15.25, .13, 1.5, 1, .5),
                                                     (6.25, 15.25, .3, 1, 1, .5)])
    partial = ground_batch.build_batch(context, (split,))
    assert partial.already == 0 and partial.to_apply == 1
    assert partial.reasons['uneven_ground'] + partial.reasons['ambiguous_ground'] == 1
    issue, = tuple(ground_batch.review_items(partial))
    assert issue.object_name == split.name and issue.point is not None

    stair = box_mesh('Stone stair', [(1, 9, .8, 1, 1, .2)])
    rail = box_mesh('Wood rail', [(1, 9, .8, 1, 1, .2)])
    guarded = ground_batch.build_batch(context, (stair, rail), protect_connections=True)
    assert not guarded.to_apply and len(guarded.skipped) == 2
    assert guarded.kept == 2 and all(issue.preserved for issue in ground_batch.review_items(guarded))

    pad = box_mesh('Fixture Pad', [(0, 21, -.4, 9, 3, .4)])
    two_props = box_mesh('Floating props', [(1, 22, 5, 1, 1, .5), (4, 22, 8, 1, 1, .5)])
    rigid = box_mesh('Floating crate', [(7, 22, 4, 1, 1, .5)])
    assert ground_batch.build_batch(context, (two_props, rigid)).to_apply == 0
    shallow = ground_batch.build_batch(context, (two_props, rigid, pad), ground=pad)
    assert shallow.to_apply == 3 and not shallow.reasons
    box_mesh('Water Lake', [(6.5, 21, .5, 2.5, 3, .1)])
    mixed = ground_batch.build_batch(context, (two_props, rigid, pad), ground=pad)
    assert mixed.to_apply == 2 and mixed.reasons['Chosen ground under the model is submerged.'] == 1
    assert ground_batch.apply_batch(context, mixed) == 2
    assert all(abs(min(v.co.z for v in two_props.data.vertices[index:index + 8])) < .001 for index in (0, 8))
    assert min((rigid.matrix_world @ v.co).z for v in rigid.data.vertices) == 4
    print('PASS explicit deep grounding, rigid and loose meshes, chosen surface and water guard')

    box_mesh('Terrain shoreline', [(0, 30, -.4, 8, 3, .4), (10, 30, 1, 2, 3, .6)])
    box_mesh('Water Lake', [(0, 30, .5, 2, 3, .015), (3, 30, 5, 2, 3, .015),
                            (10, 30, .5, 2, 3, .015)])
    waterside = box_mesh('Waterside crate', [(.5, 31, .8, 1, 1, .5)])
    flooded = box_mesh('Flooded crate', [(.5, 31, .0, 1, 1, .5)])
    elevated = box_mesh('Crate above dry ledge', [(10.5, 31, 2, 1, 1, .5)])
    loose = box_mesh('Separated boxes', [(3.5, 31, .55, 1, 1, .5), (6, 31, .45, 1, 1, .5)])
    before = coords(waterside), coords(flooded), coords(loose)
    shoreline = ground_batch.build_batch(context, (waterside, flooded, elevated, loose))
    assert shoreline.to_apply == 2, shoreline.reasons
    assert shoreline.already == 0 and shoreline.reasons['submerged'] == 3, shoreline.reasons
    assert ground_batch.apply_batch(context, shoreline) == 2
    assert coords(waterside) == before[0] and coords(flooded) == before[1]
    assert coords(loose)[:8] == before[2][:8] and abs(min(v.co.z for v in loose.data.vertices[8:])) < .001
    assert abs(min((elevated.matrix_world @ v.co).z for v in elevated.data.vertices) - 1.6) < .001
    verify_buried_objects(context)
    print('PASS automatic shore check keeps wet crates still and moves only dry parts')
    print('PASS 10 loose pieces, linked mesh isolation, attached stack, partial footing, protected context')


if __name__ == '__main__':
    verify()
