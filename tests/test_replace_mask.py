import unittest
import numpy as np

from src.replace_mask import shrink


class ShrinkTest(unittest.TestCase):
    def test_keeps_only_polygon_and_tightens(self):
        m = np.ones((10, 12), bool)
        m[0, :] = False
        new, box = shrink(m, [[3, 2], [7, 2], [7, 5], [3, 5]])
        self.assertEqual(box, (3, 2, 8, 6))
        self.assertEqual(new.shape, (4, 5))
        self.assertTrue(new.all())

    def test_never_adds_pixels(self):
        m = np.zeros((6, 6), bool)
        m[2:4, 2:4] = True
        new, _ = shrink(m, [[0, 0], [6, 0], [6, 6], [0, 6]])
        np.testing.assert_array_equal(new, m[2:4, 2:4])

    def test_empty_raises(self):
        m = np.zeros((4, 4), bool)
        m[0, 0] = True
        with self.assertRaisesRegex(ValueError, 'empty'):
            shrink(m, [[2, 2], [3, 2], [3, 3], [2, 3]])


if __name__ == '__main__':
    unittest.main()
