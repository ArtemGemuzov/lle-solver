import unittest

import numpy as np
from scipy.optimize import linear_sum_assignment

from lle.numerics.grid import PeriodicGrid
from lle.numerics.lle import jacobian, jacobian_action, rhs
from lle.numerics.stability import field_spectrum, stability_spectrum
from lle.numerics.stationary import (
    find_stationary_field,
    find_stationary_state,
    homogeneous_states,
)
from lle.physics.equation import LLEParameters
from lle.physics.problem import LLEProblem


class LinearizationTest(unittest.TestCase):
    def setUp(self):
        self.grid = PeriodicGrid(15, 5.0)
        self.eq = LLEParameters(3, 2, -0.1)

    def test_plane_waves(self):
        k = 2 * np.pi * np.array([[1], [-3]]) / self.grid.length
        z = (0.25 + 0.75j) * np.exp(1j * k * self.grid.theta)
        expected = 2 + (-1 + 1j * (-3 + 0.625 - 0.05 * k**2)) * z
        np.testing.assert_allclose(rhs(self.eq, self.grid, z), expected, atol=1e-13)
        with self.assertRaises(ValueError):
            rhs(self.eq, self.grid, z.T)

    def test_directional_derivatives(self):
        rng = np.random.default_rng(42)
        z, h, g = rng.normal(size=(3, 15)) + 1j * rng.normal(size=(3, 15))
        steps = np.stack((h, g, 1j * h))
        d = 1e-5
        diff = (
            rhs(self.eq, self.grid, z + d * steps)
            - rhs(self.eq, self.grid, z - d * steps)
        ) / (2 * d)
        action = jacobian_action(self.eq, self.grid, z, steps)
        np.testing.assert_allclose(action, diff, atol=5e-9, rtol=1e-9)
        matrix = jacobian(self.eq, self.grid, z)
        packed = np.hstack((steps.real, steps.imag))
        np.testing.assert_allclose(
            packed @ matrix.T, np.hstack((action.real, action.imag)), atol=1e-13
        )
        with self.assertRaises(ValueError):
            jacobian(self.eq, self.grid, steps)


class StationaryTest(unittest.TestCase):
    def test_homogeneous_branches(self):
        for delta, pump, levels in [
            (3, 2, [2 - np.sqrt(2), 2, 2 + np.sqrt(2)]),
            (2, np.sqrt(2), [1, 2]),
            (np.sqrt(3), np.sqrt(8 / (3 * np.sqrt(3))), [2 / np.sqrt(3)]),
            (0, -np.sqrt(2), [1]),
            (3, 0, [0]),
        ]:
            with self.subTest(delta=delta, pump=pump):
                eq = LLEParameters(delta, pump, -0.1)
                states = homogeneous_states(eq)
                expected = pump / (1 + 1j * (delta - np.array(levels)))
                np.testing.assert_allclose(states, expected, rtol=1e-12)
                fields = np.repeat(states[:, None], 16, axis=1)
                np.testing.assert_allclose(
                    rhs(eq, PeriodicGrid(16), fields), 0, atol=1e-12
                )

    def test_stationary_search(self):
        eq = LLEParameters(3, 2, -0.1)

        def initial(theta):
            return np.full(theta.shape, 0.3 - 0.7j)

        problem = LLEProblem(eq, initial, 5, 1.0)
        result = find_stationary_field(problem, num_points=16)
        self.assertTrue(result.converged)
        self.assertLessEqual(result.residual_norm, 1e-10)
        self.assertGreater(result.iterations, 0)
        np.testing.assert_allclose(result.state, homogeneous_states(eq)[0], atol=1e-10)
        grid = PeriodicGrid(16, 5)
        np.testing.assert_array_equal(result.field.theta, grid.theta)
        guess = initial(grid.theta)
        failed = find_stationary_state(eq, grid, guess, max_iterations=0)
        self.assertFalse(failed.converged)
        self.assertEqual(failed.iterations, 0)
        self.assertEqual(find_stationary_state(eq, grid, result.state).iterations, 0)
        self.assertFalse(np.shares_memory(guess, failed.state))
        with self.assertRaises(ValueError):
            find_stationary_state(eq, grid, guess, tolerance=-1)

    def test_linearized_fourier_modes(self):
        eq = LLEParameters(3, 2, -0.1)
        grid = PeriodicGrid(12)
        z = np.full(12, 1 - 1j)
        result = find_stationary_state(eq, grid, z)
        spec = field_spectrum(eq, result.field)
        # Для постоянного поля частоты образуют независимые пары k и -k.
        omega = 1 - 0.05 * grid.wavenumbers**2
        shift = np.sqrt(4 - omega**2 + 0j)
        exact = np.r_[-1 + shift, -1 - shift]
        distances = abs(exact[:, None] - spec.eigenvalues)
        idx = linear_sum_assignment(distances)
        self.assertLess(distances[idx].max(), 1e-10)
        self.assertAlmostEqual(spec.spectral_abscissa, exact.real.max())
        self.assertEqual(len(spec.unstable_modes), np.count_nonzero(exact.real > 0))
        self.assertEqual(len(spec.neutral_modes), 0)
        np.testing.assert_allclose(
            spec.left_eigenvectors.conj().T @ spec.right_eigenvectors,
            np.eye(24),
            atol=1e-12,
        )

    def test_projection_and_truncation(self):
        eq = LLEParameters(3, 2, -0.1)
        grid = PeriodicGrid(16)
        z = 1 + 0.2j * np.cos(grid.theta)
        matrix = jacobian(eq, grid, z)
        spectrum = stability_spectrum(eq, grid, z)
        v, w = spectrum.right_eigenvectors, spectrum.left_eigenvectors
        np.testing.assert_allclose(matrix @ v, v * spectrum.eigenvalues, atol=1e-12)
        np.testing.assert_allclose(
            matrix.T @ w, w * spectrum.eigenvalues.conj(), atol=1e-12
        )
        h = np.stack([z, z.conj(), 1j * z])
        amplitudes = spectrum.project(h)
        np.testing.assert_allclose(
            amplitudes @ v.T, np.hstack((h.real, h.imag)), atol=1e-12
        )
        small = stability_spectrum(eq, grid, z, num_modes=3)
        np.testing.assert_allclose(small.eigenvalues, spectrum.eigenvalues[:3])
        np.testing.assert_allclose(small.project(h[0]), amplitudes[0, :3], atol=1e-12)
        with self.assertRaises(ValueError):
            small.project(h[:, :-1])
        for k in (0, 33):
            with self.assertRaises(ValueError):
                stability_spectrum(eq, grid, z, num_modes=k)

    def test_neutral_mode(self):
        eq = LLEParameters(2, np.sqrt(2), -0.1)
        spectrum = stability_spectrum(
            eq, PeriodicGrid(9), np.full(9, (1 - 1j) / np.sqrt(2))
        )
        self.assertEqual(len(spectrum.neutral_modes), 1)
        self.assertEqual(len(spectrum.unstable_modes), 0)


if __name__ == "__main__":
    unittest.main()
