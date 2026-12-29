import unittest
import numpy as np
from src.seams import separate

class TestSeams(unittest.TestCase):
    def test_join(self):
        a=np.ones((13,20),bool)
        a[:,9:11]=False
        a[4]=True
        g=separate(a,2)
        self.assertTrue((g[:,:9]==1).all() and (g[:,11:]==2).all())
        np.testing.assert_array_equal(g>0,a)

    def test_conservation(self):
        a=np.random.default_rng(1).random((40,113))>.7
        g=separate(a,5)
        np.testing.assert_array_equal(g>0,a)
        self.assertEqual(set(np.unique(g)),set(range(6)))
