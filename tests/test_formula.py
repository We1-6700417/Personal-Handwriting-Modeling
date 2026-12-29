import unittest
import numpy as np
from src.formula import extract

class FractionTests(unittest.TestCase):
    def test_fraction(self):
        a=np.zeros((40,40),bool)
        a[2:15,14:18]=True
        a[20,1:39]=True
        a[25:39,20:23]=True
        result=list(extract(a,'1|x'))
        self.assertEqual([(c,b) for c,b,m in result],[('1',[14,2,18,15]),('x',[20,25,23,39])])
        self.assertEqual(sum(m.sum() for c,b,m in result),a.sum()-38)

    def test_abstain(self):
        a=np.ones((7,7),bool)
        self.assertFalse(list(extract(a,'?')))
        self.assertFalse(list(extract(a,'|')))
