import unittest
import numpy as np
from src.paired_marks import classify,join
from src.pixels import pack

class PairedMarks(unittest.TestCase):
    def test_pair(self):
        a=[0,0,4,4]
        b=[3,20,7,24]
        self.assertEqual(classify(a,b),':')
        self.assertIsNone(classify(b,a))
        self.assertIsNone(classify(a,[55,12,59,15]))
        self.assertEqual(classify([0,0,25,4],[3,10,28,14]),'=')
        def make(box):
            return dict(bounding_box=box,mask=pack(np.ones((4,4),bool)),pixels=16)
        box,m=join(make(a),make(b))
        self.assertEqual(box,[0,0,7,24])
        self.assertFalse(m[4:20].any())
        self.assertEqual(m.sum(),32)
