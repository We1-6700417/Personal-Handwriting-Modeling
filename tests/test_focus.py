import unittest
import numpy as np
from src.focus import cut


class FocusTest(unittest.TestCase):
    def test_bounds(self):
        ink = np.eye(9,dtype=bool)
        self.assertEqual(int(cut(ink,[1,1,4,4]).sum()),4)
        self.assertFalse((cut(ink,[0,0,8,1,8,8]) & ~ink).any())
        copy = cut(ink,[])
        copy[:] = False
        self.assertTrue(ink.any())
        with self.assertRaises(ValueError):
            cut(ink,[1,2,3])
