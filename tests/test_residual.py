import unittest
import numpy as np
from src.residual import uncovered,regions

class Residual(unittest.TestCase):
    def test_uncovered(self):
        a=np.full((100,100),255)
        a[10:70,10:15]=a[11:65,23:30]=a[10:70,70:80]=0
        b=uncovered(a,[[69,9,81,71]])
        self.assertEqual(regions(b),[[10,10,30,70]])
        self.assertEqual(a[40,72],0)
