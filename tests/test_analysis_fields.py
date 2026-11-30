import unittest

import numpy as np

from lle.analysis.fields import relative_field_l2_error
from lle.physics.fields import DEFAULT_TIME_TOLERANCE, FieldEvolution


class RelativeFieldL2ErrorTest(unittest.TestCase):
    def setUp(self):
        self.theta = np.array([-1.0, 0.0])
        self.times = np.array([0.0, 1.0, 2.0])
        values = np.array([[1j, -1], [0, 0], [0, 0]], dtype=np.complex128)
        self.reference = FieldEvolution(self.theta, self.times, values)

    def test_pairwise_complex_error(self):
        values = self.reference.values.copy()
        values[0] *= 1j
        values[2] = 1
        field = FieldEvolution(self.theta, self.times + DEFAULT_TIME_TOLERANCE / 2, values)
        np.testing.assert_allclose(
            relative_field_l2_error(field, self.reference), [np.sqrt(2), 0, np.inf]
        )

    def test_axes_must_match(self):
        for reference in (
            self.reference[:1],
            FieldEvolution(self.theta, self.times[::-1], self.reference.values),
            FieldEvolution(self.theta, self.times + 1e-8, self.reference.values),
            FieldEvolution(self.theta + 0.1, self.times, self.reference.values),
        ):
            with self.subTest(reference=reference), self.assertRaises(ValueError):
                relative_field_l2_error(self.reference, reference)
