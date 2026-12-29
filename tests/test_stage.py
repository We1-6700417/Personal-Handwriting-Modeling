import unittest
from src.stage import decode
from src.meso import ordered

class Stage(unittest.TestCase):
    def test_alignment(self):
        self.assertEqual(decode('0123456789 .风',range(12))[11],'风')
        with self.assertRaises(ValueError):decode('012345678 9.风',range(12))
    def test_order(self):
        a=[(21,2,45,50),(1,3,20,51),(1,110,40,150)]
        self.assertEqual(list(ordered(a)),[a[1],a[0],a[2]])
