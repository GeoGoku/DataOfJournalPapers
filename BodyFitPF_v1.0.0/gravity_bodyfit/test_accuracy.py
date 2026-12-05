"""Independent physics and geometry tests for the parameter campaign.

Regression checks for fitted geometry and independent gravity references.

Author: Tao Chen
Updated: 05-Dec-2026 (documentation and publication preparation).
Copyright (c) 2026 Tao Chen. Distributed under the MIT license.
"""

import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from .forward import gravity, _evaluate_quadrature, _pack
from .forward_mesh import FACES, split_hex
from .forward_references import prism, sphere_gravity
from .test_forward import box
from .polyhedron_reference import Polyhedron, prism_sum, ellipsoid_gravity
from .accuracy_geometry import (
    irregular_body,
    curved_mesh,
    mapped_quality,
    mapped_quadrature,
    basis,
    Q2_POINTS,
    TerrainModel,
    perturb_interior,
)


class AccuracyTests(unittest.TestCase):
    def test_polyhedron_prism_and_derivatives(self):
        bounds = ((-100, 100), (-100, 100), (100, 300))
        v = box(bounds)[0]
        f = np.r_[FACES[:, [0, 1, 2]], FACES[:, [0, 2, 3]]]
        p = Polyhedron(v, f)
        obs = np.array([[13.0, 17.0, -40], [-210, 35, -10], [190, 230, 11]])
        ref = prism(obs, bounds, 2000)
        got = p.gravity(obs, 2000)
        for key in ref:
            np.testing.assert_allclose(got[key], ref[key], rtol=2e-11, atol=1e-12)
        summed = prism_sum(obs, np.array([bounds]), [2000])
        for key in ref:
            np.testing.assert_allclose(summed[key], ref[key], rtol=2e-13, atol=1e-12)
        h = 0.02
        for k in range(3):
            d = np.eye(3)[k] * h
            a = p.gravity(obs + d, 2000)
            b = p.gravity(obs - d, 2000)
            np.testing.assert_allclose(
                (a["potential_m2_s2"] - b["potential_m2_s2"]) / (2 * h) * 1e5,
                got["gravity_mGal"][:, k],
                rtol=2e-7,
            )
            np.testing.assert_allclose(
                (a["gravity_mGal"] - b["gravity_mGal"]) / (2 * h) * 1e4,
                got["gradient_E"][:, :, k],
                rtol=2e-7,
            )

    def test_concave_polyhedron_exact_geometry_and_rotation(self):
        poly, cells = irregular_body(True)
        q, w = mapped_quadrature(cells, 1, 3)
        self.assertLess(abs(w.sum() / poly.volume - 1), 1e-12)
        obs = np.array([[15.0, 19.0, -35], [-170, 31, -10], [155, 172, 3]])
        ref = poly.gravity(obs, 1800)
        got = gravity(obs, cells, 1800, order=10)
        for key in ref:
            np.testing.assert_allclose(got[key], ref[key], rtol=2e-8, atol=1e-10)
        rot = Rotation.from_euler("xyz", [21, 34, -16], degrees=True).as_matrix()
        shift = np.array([250.0, -300, 25])
        transformed = Polyhedron(poly.vertices @ rot.T + shift, poly.faces).gravity(
            obs @ rot.T + shift, 1800
        )
        np.testing.assert_allclose(
            transformed["potential_m2_s2"], ref["potential_m2_s2"], rtol=1e-12
        )
        np.testing.assert_allclose(
            transformed["gravity_mGal"], ref["gravity_mGal"] @ rot.T, rtol=1e-11
        )
        np.testing.assert_allclose(
            transformed["gradient_E"],
            np.einsum("ij,ojk,lk->oil", rot, ref["gradient_E"], rot),
            rtol=1e-10,
        )

    def test_q2_basis_geometry_and_shared_physical_kernel(self):
        b, d = basis(Q2_POINTS, 2)
        np.testing.assert_allclose(b, np.eye(27))
        np.testing.assert_allclose(d.sum(axis=1), 0, atol=1e-14)
        cells = curved_mesh(3, 2)
        quality = mapped_quality(cells, 2)
        self.assertGreater(quality["min_sampled_scaled_jacobian"], 0)
        obs = np.array([[15.0, 19.0, -35], [155, 172, 3]])
        q, w = mapped_quadrature(cells, 2, 7)
        a = _pack(_evaluate_quadrature(obs, q, w, np.full(len(cells), 2000.0)))
        ref = sphere_gravity(obs, np.array([0, 0, 180.0]), 100, 2000)
        self.assertLess(
            np.linalg.norm(a["gradient_E"] - ref["gradient_E"])
            / np.linalg.norm(ref["gradient_E"]),
            0.004,
        )
        c = curved_mesh(3, 1)
        q, w = mapped_quadrature(c, 1, 6)
        a = _pack(_evaluate_quadrature(obs, q, w, np.full(len(c), 2000.0)))
        b = gravity(obs, c, 2000, order=6)
        for k in a:
            np.testing.assert_allclose(a[k], b[k], rtol=3e-14, atol=1e-14)

    def test_ellipsoid_reference_sphere_and_finite_differences(self):
        obs = np.array([[15.0, 19.0, -35], [155, 172, 3]])
        centre = np.array([0, 0, 180.0])
        a = ellipsoid_gravity(obs, centre, [100] * 3, 2000)
        b = sphere_gravity(obs, centre, 100, 2000)
        for k in a:
            np.testing.assert_allclose(a[k], b[k], rtol=1e-10, atol=1e-13)
        rot = Rotation.from_euler("xyz", [23, 31, 17], degrees=True).as_matrix()
        a = ellipsoid_gravity(obs, centre, [120, 80, 50], 2000, rot)
        h = 0.03
        for k in range(3):
            delta = h * np.eye(3)[k]
            p = ellipsoid_gravity(obs + delta, centre, [120, 80, 50], 2000, rot)
            m = ellipsoid_gravity(obs - delta, centre, [120, 80, 50], 2000, rot)
            pp = ellipsoid_gravity(obs + 2 * delta, centre, [120, 80, 50], 2000, rot)
            mm = ellipsoid_gravity(obs - 2 * delta, centre, [120, 80, 50], 2000, rot)
            np.testing.assert_allclose(
                (
                    -pp["potential_m2_s2"]
                    + 8 * p["potential_m2_s2"]
                    - 8 * m["potential_m2_s2"]
                    + mm["potential_m2_s2"]
                )
                / (12 * h)
                * 1e5,
                a["gravity_mGal"][:, k],
                rtol=3e-7,
            )
            np.testing.assert_allclose(
                (
                    -pp["gravity_mGal"]
                    + 8 * p["gravity_mGal"]
                    - 8 * m["gravity_mGal"]
                    + mm["gravity_mGal"]
                )
                / (12 * h)
                * 1e4,
                a["gradient_E"][:, :, k],
                rtol=3e-7,
            )

    def test_interface_preservation_grading_and_perturbation(self):
        model = TerrainModel()
        obs = np.array([[13.0, 17.0, -150], [-170, 31, -100]])
        ref = model.gravity(obs)
        for growth in (1.0, 3.0):
            cells, region = model.mesh(layers=2, growth=growth)
            q, w = mapped_quadrature(cells, 1, 3)
            for i, p in enumerate(model.references):
                self.assertLess(abs(w[region == i].sum() / p.volume - 1), 1e-11)
            got = gravity(obs, cells, model.densities[region], order=12)
            for k in got:
                np.testing.assert_allclose(got[k], ref[k], rtol=1e-7, atol=1e-10)
        poly, cells = irregular_body()
        perturbed, info = perturb_interior(cells, 0.05)
        self.assertGreater(info["perturbed_vertices"], 0)
        self.assertLess(abs(info["volume_m3"] / poly.volume - 1), 1e-11)


if __name__ == "__main__":
    unittest.main()
