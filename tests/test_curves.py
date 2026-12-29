import numpy as np
import unittest
from src.skeleton import trace
from src.curvature import curve

class Branches(unittest.TestCase):
    def test_cross(self):
        a=np.zeros((31,31),bool)
        a[15,:]=a[:,15]=True
        f,p,_,_=trace(a)
        self.assertEqual((f['endpoints'],f['junction_pixels'],len(p)),(4,1,4))
        for path in p: np.testing.assert_allclose(curve(path)[:,7],0,atol=1e-9)
    def test_closed(self):
        y,x=np.indices((65,65))
        a=np.abs(np.hypot(x-32,y-32)-22)<2
        f,p,_,_=trace(a)
        self.assertEqual(len(p),1)
        self.assertTrue(np.array_equal(p[0][0],p[0][-1]))
        t=np.linspace(0,2*np.pi,200)
        c=np.c_[22*np.cos(t),22*np.sin(t)]
        c[-1]=c[0]
        v=curve(c)
        self.assertAlmostEqual(v[:,7].mean(),1/22,places=3)
        np.testing.assert_allclose((v[:,3:5]*v[:,5:7]).sum(axis=1),0)
    def test_short(self):
        self.assertIsNone(curve(np.array([[0,0],[1,1]])))
