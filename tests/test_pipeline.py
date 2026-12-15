"""Unit tests for the lidar_processing pipeline. Stdlib unittest only:

    python -m unittest discover -s tests -v

All tests use synthetic data; they never touch the input E57 files.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lidar_processing.als import closest_tls
from lidar_processing.plots import crop_plot
from lidar_processing.registration import (
    _voxel_keys,
    apply_transform,
    compare_grids,
    icp_translation_only,
    icp_transform,
    read_laz_xyz,
    select_target,
)
from lidar_processing.scan import grid_normals, save_laz, voxel_downsample


def make_grid(rows: int = 40, cols: int = 50) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic structured scan grid: a gently curved surface, scanner at origin."""
    rr, cc = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    x = (cc - cols / 2) * 0.1
    y = (rr - rows / 2) * 0.1
    z = 10.0 + 0.01 * x**2 + 0.01 * y**2
    xyz = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    return xyz, rr.ravel().astype(np.int64), cc.ravel().astype(np.int64)


class TestVoxelDownsample(unittest.TestCase):
    def test_one_point_per_voxel(self):
        rng = np.random.default_rng(0)
        pts = rng.uniform(0, 1, (2000, 3))
        ds, keep = voxel_downsample(pts, 0.1)
        vox = np.floor(ds / 0.1).astype(np.int64)
        self.assertEqual(len(np.unique(vox, axis=0)), len(ds))
        self.assertEqual(len(keep), len(ds))
        np.testing.assert_array_equal(ds, pts[keep])

    def test_overflow_guard(self):
        pts = np.array([[0.0, 0.0, 0.0], [20000.0, 20000.0, 20000.0]])
        with self.assertRaises(ValueError):
            voxel_downsample(pts, 0.01)
        with self.assertRaises(ValueError):
            _voxel_keys(np.zeros((1, 3)), np.zeros(3), 1.0, np.array([2_000_000] * 3))


class TestGridNormals(unittest.TestCase):
    def test_unit_and_oriented(self):
        xyz, row, col = make_grid()
        normals = grid_normals(xyz, row, col)
        valid = np.isfinite(normals[:, 0])
        self.assertGreater(valid.mean(), 0.9)  # only edges lack neighbors
        lengths = np.linalg.norm(normals[valid], axis=1)
        np.testing.assert_allclose(lengths, 1.0, atol=1e-9)
        # normals point toward the scanner at the local origin
        dots = np.einsum("ij,ij->i", normals[valid], xyz[valid])
        self.assertTrue(np.all(dots < 0))
        # curved surface: normals near the center point almost straight at -z
        # (small x/y components from second-order curvature are expected)
        center = np.argmin(np.linalg.norm(xyz, axis=1))
        np.testing.assert_allclose(normals[center], [0, 0, -1], atol=2e-3)

    def test_isolated_point_nan(self):
        xyz, row, col = make_grid(4, 4)
        # add an isolated point whose row and col neighbors are all absent
        xyz = np.vstack([xyz, [[100.0, 100.0, 10.0]]])
        row = np.concatenate([row, [1000]])
        col = np.concatenate([col, [1000]])
        normals = grid_normals(xyz, row, col)
        self.assertTrue(np.isnan(normals[-1, 0]))
        # grid corners still get one-sided tangents, so they are valid
        self.assertTrue(np.isfinite(normals[0, 0]))


class TestGridComparison(unittest.TestCase):
    def grid(self, occ, emp):
        return {
            "occupied": np.array(occ, float),
            "empty": np.array(emp, float),
            "voxel_size": np.float64(1.0),
            "bbox_min": np.zeros(3),
            "bbox_max": np.array([10.0, 10.0, 10.0]),
        }

    def test_tiebreak_order(self):
        origin = np.zeros(3)
        bbox_max = np.array([10.0, 10.0, 10.0])
        anchor = self.grid([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[5, 5, 5]])
        a = self.grid([[0, 0, 0], [1, 0, 0], [9, 9, 9]], [[5, 5, 5]])  # occ 2, empty 1
        b = self.grid([[0, 0, 0], [8, 8, 8]], [[5, 5, 5]])  # occ 1, empty 1
        c = self.grid([[0, 0, 0], [1, 0, 0], [7, 7, 7]], [[6, 6, 6]])  # occ 2, empty 0
        uid = select_target(anchor, {"A": a, "B": b, "C": c}, origin, 1.0, bbox_max, np.random.default_rng(0))
        self.assertEqual(uid, "A")
        scores = compare_grids(anchor, c, origin, 1.0, bbox_max)
        self.assertEqual(scores["occupied_agreement"], 2.0)
        self.assertEqual(scores["empty_agreement"], 0.0)
        self.assertGreater(scores["unknown_proportion"], 0.9)

    def test_random_tiebreak(self):
        origin = np.zeros(3)
        bbox_max = np.array([10.0, 10.0, 10.0])
        anchor = self.grid([[0, 0, 0]], [[5, 5, 5]])
        same = self.grid([[0, 0, 0]], [[5, 5, 5]])
        uid = select_target(anchor, {"X": same, "Y": same.copy()}, origin, 1.0, bbox_max, np.random.default_rng(1))
        self.assertIn(uid, {"X", "Y"})


class TestClosestTls(unittest.TestCase):
    def test_nearer_and_tie_later(self):
        entries = [
            {"uid": "early", "date": "2021-01-01", "path": "x"},
            {"uid": "late", "date": "2021-12-31", "path": "x"},
        ]
        self.assertEqual(closest_tls(entries, date(2021, 1, 10))["uid"], "early")
        self.assertEqual(closest_tls(entries, date(2021, 7, 2))["uid"], "late")  # 182 vs 182 -> later


class TestCropPlot(unittest.TestCase):
    def test_shapes(self):
        xyz = np.array([[0.0, 0.0, 0.0], [14.9, 0, 0], [15.1, 0, 0], [0, 14.9, 0], [0, 15.1, 0]])
        center = np.zeros(3)
        rect = crop_plot(xyz, center, "rectangle", 30)
        self.assertEqual(rect.tolist(), [True, True, False, True, False])
        circ = crop_plot(xyz, center, "circle", 15)
        self.assertEqual(circ.tolist(), [True, True, False, True, False])
        with self.assertRaises(ValueError):
            crop_plot(xyz, center, "hexagon", 5)


class TestTransformsAndIcp(unittest.TestCase):
    def test_apply_transform(self):
        M = np.eye(4)
        M[:3, :3] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        M[:3, 3] = [1, 2, 3]
        out = apply_transform(np.array([[1.0, 0.0, 0.0]]), M)
        np.testing.assert_allclose(out, [[1, 3, 3]], atol=1e-12)

    def test_translation_only_icp_recovers_shift(self):
        rng = np.random.default_rng(2)
        fixed = rng.normal(0, 5, (4000, 3))
        shift = np.array([1.5, -0.8, 0.3])
        M = icp_translation_only(fixed, fixed + shift, rng=np.random.default_rng(0))
        np.testing.assert_allclose(M[:3, 3], -shift, atol=1e-2)
        np.testing.assert_allclose(M[:3, :3], np.eye(3), atol=1e-9)

    def test_pdal_icp_recovers_small_rigid(self):
        rng = np.random.default_rng(3)
        anchor = rng.normal(0, 5, (3000, 3))
        th = np.deg2rad(1.0)
        R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
        M = np.eye(4)
        M[:3, :3] = R
        M[:3, 3] = [0.5, -0.4, 0.2]
        target = apply_transform(anchor, M)
        T = icp_transform(anchor, target, max_iter=50)
        np.testing.assert_allclose(T, np.linalg.inv(M), atol=1e-2)


class TestLazRoundtrip(unittest.TestCase):
    def test_las14_and_extra_dims(self):
        import laspy

        rng = np.random.default_rng(4)
        xyz = rng.normal(0, 10, (500, 3))
        extra = {"Intensity": np.arange(500, dtype=np.uint16), "NormalX": np.ones(500)}
        cls = np.full(500, 2, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.laz"
            save_laz(path, xyz, extra, classification=cls)
            las = laspy.read(str(path))
            self.assertEqual(str(las.header.version), "1.4")
            self.assertEqual(len(las.x), 500)
            dims = set(las.point_format.extra_dimension_names)
            self.assertIn("Intensity", dims)
            self.assertIn("NormalX", dims)
            np.testing.assert_array_equal(np.asarray(las.classification), cls)
            xyz2, extra2 = read_laz_xyz(path)
            np.testing.assert_allclose(xyz2, xyz, atol=1e-3)
            self.assertIn("NormalX", extra2)


if __name__ == "__main__":
    unittest.main()
