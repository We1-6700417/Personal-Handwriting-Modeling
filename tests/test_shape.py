import unittest
import numpy as np
from src.geometry import measure
from src.fourier import describe,reconstruct,N

class Shape(unittest.TestCase):
    def test_nested(self):
        a=np.ones((19,19),bool)
        a[3:-3,3:-3]=False
        a[7:-7,7:-7]=True
        f,r=measure(a)
        self.assertEqual((f['components'],f['holes'],f['euler']),(2,1,1))
        self.assertEqual([d for d,_,_ in r],[0,1,2])
    def test_circle(self):
        z=7*np.exp(-2j*np.pi*np.arange(N)/N)+5j
        c,m,s,f=describe(np.c_[z.real,z.imag])
        self.assertAlmostEqual(f['low'],1)
        np.testing.assert_allclose(reconstruct(c,2)*s+m,z,atol=1e-10)
    def test_parseval(self):
        c,m,s,f=describe(np.array([[0,0],[1,0],[0,1]]))
        self.assertAlmostEqual(f['low']+f['mid']+f['high'],1)
        self.assertLess(f['rmse32'],f['rmse2'])
