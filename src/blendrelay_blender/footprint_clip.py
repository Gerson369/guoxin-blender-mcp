# SPDX-License-Identifier: GPL-3.0-or-later
"""Trim static mesh surfaces to the outside of a convex footprint prism."""

import bmesh
import bpy
from mathutils import Vector


_EPSILON = 1e-5


def _planes(hull, low_z, high_z):
    if len(hull) < 3 or high_z - low_z <= _EPSILON:
        raise ValueError('The footprint must have a closed boundary.')
    for index, first in enumerate(hull):
        second = hull[(index + 1) % len(hull)]
        toward_inside = Vector((first.y - second.y, second.x - first.x, 0))
        if toward_inside.length > _EPSILON:
            yield Vector((first.x, first.y, 0)), toward_inside.normalized()
    yield Vector((0, 0, low_z)), Vector((0, 0, 1))
    yield Vector((0, 0, high_z)), Vector((0, 0, -1))


def _clip_polygon(points, origin, normal, *, flat_contact):
    clipped = []
    # Flat overlays on the top or bottom of the height band still occupy it.
    offset = _EPSILON if normal.z and flat_contact else 0.0
    previous = points[-1]
    previous_side = normal.dot(previous - origin) + offset
    for current in points:
        side = normal.dot(current - origin) + offset
        if (previous_side >= 0) != (side >= 0):
            clipped.append(previous.lerp(current, previous_side / (previous_side - side)))
        if side >= 0:
            clipped.append(current)
        previous, previous_side = current, side
    return clipped


def _interior(point, planes, *, flat_contact=False):
    return all(normal.dot(point - origin) > (-_EPSILON if normal.z and flat_contact else _EPSILON)
               for origin, normal in planes)


def _horizontal_contact(points, planes):
    return any(all(abs(point.z - origin.z) < _EPSILON for point in points) for origin, _ in planes[-2:])


def _positive_area(points):
    first = points[0]
    return any((a - first).cross(b - first).length_squared > _EPSILON ** 4
               for a, b in zip(points[1:-1], points[2:]))


def _closed_surface(mesh):
    incidence = [0] * len(mesh.edges)
    for loop in mesh.loops:
        incidence[loop.edge_index] += 1
    return all(faces == 2 for faces in incidence)


def _crosses(obj, mesh, planes):
    mesh.calc_loop_triangles()
    coordinates = [obj.matrix_world @ vertex.co for vertex in mesh.vertices]
    closed = None
    for triangle in mesh.loop_triangles:
        points = [coordinates[index] for index in triangle.vertices]
        flat_contact = False
        if _horizontal_contact(points, planes):
            if closed is None:
                closed = _closed_surface(mesh)
            flat_contact = not closed
        for origin, normal in planes:
            points = _clip_polygon(points, origin, normal, flat_contact=flat_contact)
            if len(points) < 3:
                break
        else:
            center = sum(points, Vector((0, 0, 0))) / len(points)
            if _interior(center, planes, flat_contact=flat_contact) and _positive_area(points):
                return True
    return False


def crosses(obj, hull, low_z, high_z, *, mesh=None):
    """Check for actual mesh surface in the prism, ignoring lateral contact."""
    return _crosses(obj, obj.data if mesh is None else mesh, tuple(_planes(hull, low_z, high_z)))


def supports_trimming(obj, *, mesh=None):
    """Reject a degenerate transform or geometry that has no surface to trim."""
    mesh = obj.data if mesh is None else mesh
    return (bool(mesh.polygons) and abs(obj.matrix_world.to_3x3().determinant()) > 1e-12
            and not any(edge.is_loose for edge in mesh.edges)
            and len({index for face in mesh.polygons for index in face.vertices}) == len(mesh.vertices))


def _copy_corner_normals(editable, mesh):
    if not mesh.has_custom_normals:
        return None
    if len(editable.faces) != len(mesh.polygons):
        raise ValueError('This mesh needs manual trimming review.')
    normals = mesh.corner_normals
    layer = editable.loops.layers.float_vector.new('.blendrelay-trim-corner-normal')
    editable.verts.index_update()
    for face, polygon in zip(editable.faces, mesh.polygons):
        corners = {mesh.loops[index].vertex_index: normals[index].vector for index in polygon.loop_indices}
        for loop in face.loops:
            if loop.vert.index not in corners:
                raise ValueError('This mesh needs manual trimming review.')
            loop[layer] = corners[loop.vert.index]
    return layer.name


def _restore_corner_normals(mesh, name):
    if name is not None:
        staging = mesh.attributes[name]
        # BMesh interpolates the staging layer on new corners. A newly capped
        # corner without a stored vector should use Blender's generated normal.
        normals = [value.vector.normalized() for value in staging.data]
        mesh.attributes.remove(staging)
        mesh.normals_split_custom_set(normals)


def _cap_cuts(editable, edges, matrix, planes):
    for origin, normal in planes:
        boundary = [edge for edge in edges if edge.is_valid and edge.is_boundary
                    and all(abs(normal.dot(matrix @ vert.co - origin)) <= 2 * _EPSILON for vert in edge.verts)]
        if not boundary:
            continue
        neighbours = {edge: edge.link_faces[0].material_index for edge in boundary}
        caps = bmesh.ops.holes_fill(editable, edges=boundary, sides=0)['faces']
        for face in caps:
            face.material_index = next((neighbours[edge] for edge in face.edges if edge in neighbours), 0)
        if caps:
            bmesh.ops.recalc_face_normals(editable, faces=caps)


def cut(obj, hull, low_z, high_z, *, mesh=None):
    """Return a staged mesh trimmed to the exterior, or None if fully inside."""
    mesh = obj.data if mesh is None else mesh
    if not supports_trimming(obj, mesh=mesh):
        raise ValueError('This mesh needs manual trimming review.')
    planes = tuple(_planes(hull, low_z, high_z))
    if not _crosses(obj, mesh, planes):
        raise ValueError('The mesh no longer crosses the footprint.')
    editable = bmesh.new()
    matrix = obj.matrix_world
    inverse = matrix.inverted_safe()
    transpose = matrix.to_3x3().transposed()
    try:
        editable.from_mesh(mesh)
        corner_normal = _copy_corner_normals(editable, mesh)
        closed = all(edge.is_manifold for edge in editable.edges)
        for origin, normal in planes:
            local_normal = transpose @ normal
            bmesh.ops.bisect_plane(
                editable, geom=[*editable.verts, *editable.edges, *editable.faces],
                dist=_EPSILON / local_normal.length, plane_co=inverse @ origin,
                plane_no=local_normal.normalized())
        inside = set()
        for face in editable.faces:
            flat_contact = not closed and _horizontal_contact([matrix @ vertex.co for vertex in face.verts], planes)
            if _interior(matrix @ face.calc_center_median(), planes, flat_contact=flat_contact):
                inside.add(face)
        if not inside:
            raise ValueError('The mesh could not be separated at the footprint boundary.')
        if len(inside) == len(editable.faces):
            return None
        seams = {edge for face in inside for edge in face.edges
                 if len(edge.link_faces) == 2 and any(other not in inside for other in edge.link_faces)} if closed else ()
        bmesh.ops.delete(editable, geom=list(inside), context='FACES')
        if closed:
            _cap_cuts(editable, seams, matrix, planes)
        result = mesh.copy()
        try:
            editable.to_mesh(result)
            _restore_corner_normals(result, corner_normal)
            result.update()
        except (RuntimeError, ValueError, TypeError, KeyError):
            bpy.data.meshes.remove(result)
            raise
        return result
    finally:
        editable.free()
