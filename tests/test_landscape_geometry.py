"""CPU regressions for geometry settings and topology (run in the test phase)."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sprint3d.config import Config, GeometrySettings, config_from_mapping, quality_levers
from sprint3d.mesh.topology import glb_topology, topology_metrics
from sprint3d.stages.sparse_repair import repair_occupancy, repair_support


def two_triangles(gap=0.0):
    vertices = np.asarray([
        [-1, 0, 0], [0, 0, 0], [0, 1, 0],
        [gap, 0, 0], [1, 0, 0], [gap, 1, 0],
    ], dtype=np.float32)
    return vertices, np.asarray([[0, 1, 2], [3, 4, 5]], dtype=np.int64)


class GeometrySettingsTests(unittest.TestCase):
    def test_object_default_unchanged(self):
        cfg = Config()
        self.assertEqual(cfg.geometry, GeometrySettings())
        self.assertFalse(cfg.geometry.audit)
        self.assertEqual(cfg.export.decimation_target, 1_000_000)
        self.assertEqual(cfg.export.texture_size, 4096)

    def test_landscape_configuration(self):
        cfg = config_from_mapping({"geometry": {"mode": "landscape", "diagnostics": True,
                                                "face_budget": 2_000_000, "remesh_band": 2}})
        self.assertTrue(cfg.geometry.audit)
        self.assertEqual(cfg.export.decimation_target, 2_000_000)
        self.assertEqual(cfg.export.texture_size, 4096)
        self.assertEqual(cfg.geometry, GeometrySettings.from_mapping(cfg.geometry.as_dict()))

    def test_diagnostics_opt_in(self):
        self.assertFalse(GeometrySettings(mode="landscape").audit)
        self.assertTrue(GeometrySettings(diagnostics=True).audit)

    def test_upstream_routes(self):
        for route in ("reference", "clean"):
            self.assertEqual(GeometrySettings(mode="landscape", mesh_route=route).mesh_route, route)

    def test_reject_invalid_configuration(self):
        for kwargs in ({"mode": "auto"}, {"mesh_route": "clean"}, {"face_budget": 2_000_000},
                       {"remesh_band": 2}, {"mode": "landscape", "face_budget": 10},
                       {"diagnostics": "yes"}, {"mode": "landscape", "remesh_band": True},
                       {"mode": "landscape", "mesh_route": "clean", "remesh_band": 2},
                       {"sparse_fill": "closing"}, {"mode": "landscape", "sparse_fill": "bad"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                GeometrySettings(**kwargs)
        with self.assertRaises(ValueError):
            GeometrySettings.from_mapping({"repair": True})

    def test_teacher_load_levers(self):
        student = quality_levers("student")
        self.assertTrue(student.structure_student and student.fine_shape_student)
        structure = quality_levers("structure_teacher")
        self.assertFalse(structure.structure_student)
        self.assertTrue(structure.fine_shape_student and structure.texture_student)
        shape = quality_levers("shape_teacher")
        self.assertTrue(shape.structure_student and shape.texture_student)
        self.assertFalse(shape.coarse_shape_student or shape.fine_shape_student or shape.fold_lora_fine_shape)
        teacher = quality_levers("teacher")
        self.assertFalse(teacher.structure_student or teacher.coarse_shape_student
                         or teacher.fine_shape_student or teacher.texture_student)
        self.assertTrue(teacher.adaptive_remesh)  # quality and export policies are independent
        with self.assertRaises(ValueError):
            quality_levers("unknown")


class TopologyTests(unittest.TestCase):
    def test_uv_seam_is_not_geometric_break(self):
        v, f = two_triangles()
        indexed = topology_metrics(v, f)
        welded = topology_metrics(v, f, weld=True)
        self.assertEqual(indexed["components"], 2)
        self.assertEqual(welded["components"], 1)
        self.assertEqual(welded["boundary_edges"], 4)
        self.assertAlmostEqual(welded["largest_area_fraction"], 1.0)

    def test_point_contact_is_not_edge_connectivity(self):
        v = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                        [-1, 0, 0], [0, -1, 0]], dtype=np.float32)
        result = topology_metrics(v, [[0, 1, 2], [0, 3, 4]])
        self.assertEqual(result["components"], 2)
        self.assertEqual(result["boundary_edges"], 6)

    def test_nonmanifold_edge_and_degenerate_face(self):
        v = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                        [0, -1, 0], [0, 0, 1]], dtype=np.float32)
        result = topology_metrics(v, [[0, 1, 2], [1, 0, 3], [0, 1, 4], [0, 0, 1]])
        self.assertEqual(result["components"], 1)
        self.assertEqual(result["nonmanifold_edges"], 1)
        self.assertEqual(result["degenerate_faces"], 1)

    def test_invalid_mesh_rejected(self):
        v, _ = two_triangles()
        with self.assertRaises(ValueError):
            topology_metrics(v, [[0, 1, 99]])
        v[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            topology_metrics(v, [[0, 1, 2]])

    def test_glb_roundtrip_welded_topology(self):
        import trimesh
        v, f = two_triangles()
        expected = topology_metrics(v, f, weld=True)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "seams.glb"
            trimesh.Trimesh(vertices=v, faces=f, process=False).export(path)
            actual = glb_topology(path)
        self.assertEqual(expected["components"], actual["components"])
        self.assertEqual(expected["faces"], actual["faces"])
        self.assertEqual(expected["boundary_edges"], actual["boundary_edges"])
        self.assertAlmostEqual(expected["surface_area"], actual["surface_area"])

    def test_intermediate_face_limit_does_not_copy_oversized_arrays(self):
        from unittest.mock import patch
        from sprint3d.mesh import topology
        v, f = two_triangles()
        with patch.object(topology, "INTERMEDIATE_MAX_FACES", 1), patch.object(topology, "_numpy", side_effect=AssertionError("unexpected copy")):
            result = topology.intermediate_topology(v, f)
        self.assertEqual(result, {"status": "skipped", "reason": "intermediate_face_limit",
                                 "vertices": 6, "faces": 2, "limit": 1})
        self.assertEqual(topology.topology_metrics(v, f)["faces"], 2)


class SparseRepairTests(unittest.TestCase):
    def test_fill_closed_void_only(self):
        volume = np.zeros((7, 7, 7), dtype=bool)
        volume[1:6, 1:6, 1:6] = True
        volume[3, 3, 3] = False
        actual = repair_occupancy(volume, "fill_holes")
        self.assertTrue(actual[3, 3, 3])
        self.assertEqual(int(actual.sum()), int(volume.sum()) + 1)
        self.assertFalse(actual[0, 0, 0])
        self.assertFalse(volume[3, 3, 3])

    def test_open_void_and_disconnected_parts_preserved(self):
        volume = np.zeros((9, 9, 9), dtype=bool)
        volume[1:6, 1:6, 1:6] = True
        volume[1:4, 3, 3] = False
        volume[8, 8, 8] = True
        actual = repair_occupancy(volume, "fill_holes")
        np.testing.assert_array_equal(actual, volume)

    def test_closing_preserves_original_voxels_and_border(self):
        volume = np.ones((5, 5, 5), dtype=bool)
        volume[2, 2, 2] = False
        actual = repair_occupancy(volume, "closing")
        self.assertTrue(actual[2, 2, 2])
        self.assertTrue(actual[volume].all())
        self.assertTrue(actual[0].all())

    def test_none_and_empty_are_noop(self):
        volume = np.zeros((3, 3, 3), dtype=bool)
        for policy in ("none", "fill_holes", "closing"):
            np.testing.assert_array_equal(repair_occupancy(volume, policy), volume)

    def test_sparse_coords_order_dtype_and_counts(self):
        import torch
        volume = np.zeros((5, 5, 5), dtype=bool)
        volume[1:4, 1:4, 1:4] = True
        volume[2, 2, 2] = False
        xyz = np.argwhere(volume)
        coords = torch.as_tensor(np.column_stack((np.zeros(len(xyz), dtype=int), xyz)), dtype=torch.int32)
        output, report = repair_support(coords, 5, "fill_holes")
        self.assertEqual(output.dtype, coords.dtype)
        self.assertEqual(output.device, coords.device)
        self.assertTrue(output.is_contiguous())
        self.assertEqual(output.stride(), (4, 1))
        self.assertEqual(report["added"], 1)
        self.assertEqual(report["after"], len(coords) + 1)
        self.assertTrue({tuple(x) for x in coords.tolist()}.issubset({tuple(x) for x in output.tolist()}))
        again, report = repair_support(output, 5, "fill_holes")
        self.assertIs(again, output)
        self.assertEqual(report["added"], 0)

    def test_sparse_reject_invalid_batch(self):
        import torch
        coords = torch.tensor([[1, 0, 0, 0]], dtype=torch.int32)
        with self.assertRaises(ValueError):
            repair_support(coords, 32, "closing")

    def test_noncontiguous_support_is_normalized_even_on_noop(self):
        import torch
        coords = torch.tensor([[0, 0], [0, 1], [0, 1], [0, 1]], dtype=torch.int32).T
        self.assertFalse(coords.is_contiguous())
        for policy in ("none", "fill_holes", "closing"):
            output, report = repair_support(coords, 5, policy)
            self.assertTrue(output.is_contiguous())
            self.assertTrue(torch.equal(output, coords))
            self.assertEqual(report["added"], 0)


class NativeCleanTests(unittest.TestCase):
    def test_clean_uses_fast_simplification_and_native_cleanup_order(self):
        from unittest.mock import Mock, patch
        from sprint3d.mesh.bake import clean_mesh
        mesh = Mock(num_faces=4_000_000)
        calls = []
        def reduce(mesh, budget, fast):
            calls.append(("simplify", budget, fast))
            mesh.num_faces = budget
        for name in ("remove_duplicate_faces", "repair_non_manifold_edges",
                     "remove_small_connected_components", "fill_holes", "unify_face_orientations"):
            getattr(mesh, name).side_effect = lambda *args, n=name, **kwargs: calls.append(n)
        timings = {}
        with patch("sprint3d.mesh.simplify.simplify", side_effect=reduce):
            clean_mesh(mesh, 1_000_000, fast=True, timings=timings, sync=lambda: None)
        cleanup = ["remove_duplicate_faces", "repair_non_manifold_edges",
                   "remove_small_connected_components", "fill_holes"]
        self.assertEqual(calls, [("simplify", 3_000_000, True), *cleanup,
                                ("simplify", 1_000_000, True), *cleanup, "unify_face_orientations"])
        self.assertIn("clean_final_nonmanifold_s", timings)


if __name__ == "__main__":
    unittest.main()
