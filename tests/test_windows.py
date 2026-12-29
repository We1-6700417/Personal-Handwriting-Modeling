import unittest
import numpy as np
from src.windows import crop

class TestProofWindows(unittest.TestCase):
    def test_native_scaling(self):
        a=np.zeros((200,300),bool)
        a[52:62,62:80]=True
        a[54:68,92:112]=True
        first,second=crop(a,[30,25,60,40],(150,100),'ab')
        self.assertEqual(first[2],[62,52,80,62])
        self.assertEqual(second[2],[92,54,112,68])
        self.assertEqual(sum(r[3].sum() for r in [first,second]),a.sum())

    def test_invalid(self):
        with self.assertRaises(ValueError):
            list(crop(np.zeros((4,4),bool),[-1,0,4,4],(4,4),'x'))
