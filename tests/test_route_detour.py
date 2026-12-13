import unittest

try:
    import bpy
    from mathutils import Vector
    from blendrelay_blender import route_detour, route_probe
except ImportError:
    bpy = None


@unittest.skipIf(bpy is None, 'Blender Python API is not available')
class RouteDetourTests(unittest.TestCase):
    def setUp(self):
        self.window = bpy.context.window
        self.previous = self.window.scene
        self.scene = bpy.data.scenes.new('Local route detour fixture')
        self.window.scene = self.scene
        self.objects = []
        self.addCleanup(self._clean)

    def _clean(self):
        self.window.scene = self.previous
        bpy.data.scenes.remove(self.scene)
        for obj in self.objects:
            mesh = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.meshes.remove(mesh)

    def _block(self, name, low, high):
        x0, y0, z0 = low
        x1, y1, z1 = high
        vertices = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                    (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(vertices, [], faces)
        obj = bpy.data.objects.new(name, mesh)
        self.scene.collection.objects.link(obj)
        self.objects.append(obj)
        return obj

    def _check(self, coords, **limits):
        bpy.context.view_layer.update()
        points = tuple(Vector(point) for point in coords)
        result = route_probe.analyze(bpy.context, points, **limits)
        return points, result

    def test_goes_around_fence_and_prefers_existing_road(self):
        self._block('Terrain', (-7, -5, -.20), (7, 5, 0.))
        self._block('篱笆', (-.06, -1., .38), (.06, 1., 1.15))
        points, baseline = self._check(((-6., 0., 0.), (-3., 0., 0.), (3., 0., 0.), (6., 0., 0.)))
        self.assertTrue(any(issue.obstacle.startswith('篱笆') for issue in baseline.issues))
        before = tuple(obj.as_pointer() for obj in self.scene.objects)
        result = route_detour.plan(bpy.context, points, baseline, road_contains=lambda point: point.y < 0.)
        self.assertIsNotNone(result)
        self.assertEqual(before, tuple(obj.as_pointer() for obj in self.scene.objects))
        self.assertFalse(result.result.issues)
        self.assertGreater(result.width_m, .8)
        self.assertLess(min(point.y for point in result.bypass), -1.3)
        self.assertLessEqual(max(point.y for point in result.bypass), .02)
        self.assertEqual(result.points[:2], points[:2])
        self.assertEqual(result.points[-2:], points[-2:])

    def test_uses_dry_side_even_when_water_side_is_preferred(self):
        self._block('Terrain', (-5, -4, -.20), (5, 4, 0.))
        self._block('围栏', (-.06, -1., .38), (.06, 1., 1.15))
        self._block('River', (-2., -4., .045), (2., -.65, .06))
        points, baseline = self._check(((-4., 0., 0.), (4., 0., 0.)))
        result = route_detour.plan(bpy.context, points, baseline, road_contains=lambda point: point.y < 0.)
        self.assertIsNotNone(result)
        self.assertGreater(max(point.y for point in result.bypass), 1.3)
        self.assertFalse(result.result.issues)

    def test_no_safe_ground_around_closed_barrier(self):
        self._block('Terrain', (-5, -1.8, -.20), (5, 1.8, 0.))
        self._block('Fence', (-.08, -2.1, .38), (.08, 2.1, 1.15))
        points, baseline = self._check(((-4., 0., 0.), (4., 0., 0.)))
        self.assertTrue(baseline.issues)
        self.assertIsNone(route_detour.plan(bpy.context, points, baseline))

    def test_leaves_a_clear_route_unchanged(self):
        self._block('Terrain', (-5, -3, -.20), (5, 3, 0.))
        points, baseline = self._check(((-4., 0., 0.), (4., 0., 0.)))
        self.assertFalse(baseline.issues)
        self.assertIsNone(route_detour.plan(bpy.context, points, baseline))

    def test_repairs_selected_obstacle_and_leaves_other_report_entries(self):
        self._block('Terrain', (-9, -4, -.20), (9, 4, 0.))
        self._block('西侧篱笆', (-4.07, -1., .38), (-3.93, 1., 1.15))
        self._block('东侧篱笆', (3.93, -1., .38), (4.07, 1., 1.15))
        points, baseline = self._check(((-8., 0., 0.), (0., 0., 0.), (8., 0., 0.)))
        target = next(issue for issue in baseline.issues if issue.obstacle == '东侧篱笆')
        result = route_detour.plan(bpy.context, points, baseline, target=target)
        self.assertIsNotNone(result)
        self.assertEqual(result.obstacle, '东侧篱笆')
        self.assertTrue(any(issue.obstacle == '西侧篱笆' for issue in result.result.issues))
        self.assertFalse(any(issue.obstacle == '东侧篱笆' for issue in result.result.issues))
        self.assertEqual(result.points[:2], points[:2])
