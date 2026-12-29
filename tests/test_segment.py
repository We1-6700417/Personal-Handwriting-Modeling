import unittest
import numpy as np
from src.segment import propose

class Segment(unittest.TestCase):
    def test_disconnected(self):
        a=np.full((100,2000),255,dtype=np.uint8)
        a[20:60,30:33]=0
        a[20:23,37:55]=0
        self.assertEqual(propose(a),[[28,18,57,62]])
