import unittest
import numpy as np
from src.masks import partition
class Mask(unittest.TestCase):
    def test_overlapping_boxes(self):
        a=np.zeros((42,70),bool)
        a[2:35,5:10]=a[2:8,10:39]=True
        a[9:38,53:61]=a[30:38,26:53]=True
        m=partition(a,2)
        self.assertEqual(set(m.ravel()),{0,1,2})
        self.assertEqual(m[4,37],m[30,8])
        self.assertNotEqual(m[4,37],m[32,27])
        np.testing.assert_array_equal(m>0,a)
