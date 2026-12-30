import unittest
import numpy as np
from src.detail import select

class NativeWindows(unittest.TestCase):
    def test_triangle(self):
        a=np.ones((160,220),bool)
        a[0,0]=False
        m=select(a,[0,0,10,0,0,10])
        self.assertFalse(m[0,0] or m[9,9])
        self.assertTrue(m[0,10])
        self.assertEqual(select(a,[1,1,3,3]).sum(),9)
        with self.assertRaises(ValueError):select(a,[0,1,2,3,4])
