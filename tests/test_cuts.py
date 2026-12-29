import unittest
import numpy as np
from src.cuts import pieces

class Cuts(unittest.TestCase):
    def test_gap(self):
        a=np.zeros((42,60),bool)
        a[5:37,5:27]=a[6:36,32:55]=True
        result=list(pieces(a,[5,5,55,37],'风力'))
        self.assertEqual(result,[('风',[4,4,28,38],True),('力',[31,5,56,37],True)])
    def test_joined(self):
        a=np.ones((42,60),bool)
        self.assertFalse(any(g for _,_,g in pieces(a,[5,5,55,37],'风力')))
