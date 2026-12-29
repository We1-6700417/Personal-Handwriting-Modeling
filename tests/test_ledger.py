import unittest
import numpy as np
from src.ledger import claim

class TestLedger(unittest.TestCase):
    def test_disjoint_ink_same_rectangle(self):
        ink=np.eye(3,dtype=bool)
        seen=np.zeros_like(ink)
        a=ink.copy()
        a[0]=False
        claim(ink,seen,[0,0,3,3],a)
        claim(ink,seen,[0,0,3,3],ink&~a)
        np.testing.assert_array_equal(ink,seen)
        with self.assertRaises(ValueError):claim(ink,seen,[0,0,3,3],a)

    def test_invalid_inputs(self):
        ink=np.eye(2,dtype=bool)
        for m in (np.zeros_like(ink),~ink,ink[:1]):
            with self.assertRaises(ValueError):claim(ink,np.zeros_like(ink),[0,0,2,2],m)
