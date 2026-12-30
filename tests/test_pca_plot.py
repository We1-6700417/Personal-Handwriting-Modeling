import unittest
import numpy as np

from src.pca_plot import page_spread


class PageSpreadTest(unittest.TestCase):
    def test_per_page_std(self):
        scores = np.array([[0.0], [2.0], [10.0], [10.0]])
        order, spread = page_spread(scores, ['b', 'b', 'a', 'a'], n_components=1)
        self.assertEqual(order, ['a', 'b'])
        self.assertAlmostEqual(float(spread[0, 0]), 0.0)
        self.assertAlmostEqual(float(spread[1, 0]), 1.0)


if __name__ == '__main__':
    unittest.main()
