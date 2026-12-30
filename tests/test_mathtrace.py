import unittest
import numpy as np
from src.mathtrace import reconcile
from src.pixels import pack


def item(x,pixels):
    return dict(bounding_box=[x,0,x+len(pixels),1],mask=pack(np.array(pixels,bool)))


class TraceTest(unittest.TestCase):
    def test_partition(self):
        before = item(1,[1,0,1])
        reconcile(before,[item(1,[1]),item(3,[1])])
        for bad in [[1],[1,1,1],[1,0,1,1]]:
            with self.assertRaises(ValueError):
                reconcile(before,[item(1,bad)])
        with self.assertRaises(ValueError):
            reconcile(before,[before,before])
