import unittest
import numpy as np
from src.focus import cut, combine
from src.focus_report import verify
from src.pixels import pack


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


    def test_replace_partial_sample(self):
        def row(x,mask):
            a = np.array([mask],bool)
            return dict(bounding_box=[x,0,x+len(mask),1],mask=pack(a),pixels=int(a.sum()))
        old = row(0,[1,0,1])
        new = row(2,[1,1])
        region = row(3,[1,1])
        a,b,m = combine(region['bounding_box'],np.array([[True,False]]),old,2)
        self.assertEqual((a,b),(0,0))
        np.testing.assert_array_equal(m,[[False,False,True,True,False]])
        self.assertEqual(verify(region,[old],[new],{(0,0),(4,0)}),({(3,0)},{(0,0)}))
        for missing in [{(0,0)},{(4,0)}]:
            with self.assertRaises(ValueError):
                verify(region,[old],[new],missing)
        with self.assertRaises(ValueError):
            combine([2,0,3,1],np.array([[True]]),old)
        with self.assertRaises(ValueError):
            verify(region,[old],[new,new],{(0,0),(4,0)})
