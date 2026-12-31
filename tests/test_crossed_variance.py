import unittest
import numpy as np
from src.crossed_variance import estimate


class CrossedTest(unittest.TestCase):
    def test_identification_and_translation(self):
        a,b,c=np.indices((6,5,3)).reshape(3,-1)
        x=a*4+b*2+c
        result=estimate(x,a,b)
        other=estimate(x+100,a,b)
        self.assertEqual(result["pairs_cell"],90)
        self.assertEqual(result["repeated_cells"],30)
        for key in ("label_var","page_var","interaction_var","residual_var"):
            self.assertAlmostEqual(result[key],other[key])
        self.assertGreater(result["label_var"],result["page_var"])
        self.assertAlmostEqual(result["residual_var"],1)

    def test_missing_replication(self):
        self.assertEqual(estimate([1,2,3],[1,2,3],[1,2,3])["status"],"insufficient_replication")
