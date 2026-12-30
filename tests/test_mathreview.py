import unittest
import numpy as np
from src.mathreview import clip,decode
from src.pixels import pack


class RegionTest(unittest.TestCase):
    def test_original_pixels_only(self):
        a = np.zeros((360,520),bool)
        a[100:104,20:370] = True
        a[121:165,40:80] = True
        row = dict(bounding_box=[1,3,521,363],mask=pack(a))
        np.testing.assert_array_equal(a,decode(row))
        m = clip(a,[15,60,50,60,50,90,15,90])
        self.assertEqual(int(m.sum()),44*40)
        self.assertFalse((m & ~a).any())
        self.assertFalse((m & clip(a,[0,0,200,55])).any())

    def test_bad_polygon(self):
        with self.assertRaises(ValueError):
            clip(np.ones((180,260),bool),[1,2,3,4,5])
