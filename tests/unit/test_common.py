"""Shared numeric conventions and immutable-copy ownership."""
import unittest

import numpy as np

from robot_skill_stack.common.arrays import readonly_copy
from robot_skill_stack.common.rotations import quat_matrix


class CommonTests(unittest.TestCase):
    def test_readonly_copy_always_has_independent_storage(self):
        source = np.arange(12, dtype=np.float32).reshape(3, 4)
        result = readonly_copy(source)
        source[:] = -1
        np.testing.assert_array_equal(result, np.arange(12).reshape(3, 4))
        copied_again = readonly_copy(result)
        self.assertFalse(np.shares_memory(result, copied_again))
        np.testing.assert_array_equal(copied_again, result)

    def test_quaternion_conversion_normalizes_without_lulas_minimum_norm_policy(self):
        for norm in (1., 2.5, 1e-13):
            np.testing.assert_array_equal(quat_matrix([norm, 0, 0, 0]), np.eye(3))
        np.testing.assert_array_equal(quat_matrix([0, 0, 0, 2]), np.diag([-1, -1, 1]))
        with self.assertRaises(ValueError):
            quat_matrix([0, 0, 0, 0])


if __name__ == '__main__':
    unittest.main()
