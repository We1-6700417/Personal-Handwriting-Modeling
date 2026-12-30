import unittest

import numpy as np

from src.pca_model import (FEATURES, _page_center_scale, clip, kmeans, outliers,
                           pca, page_variance_fraction, residualize)


def _rows(n_pages, per_page, label='流', offset=0.0):
    rows = []
    for p in range(n_pages):
        for i in range(per_page):
            r = dict(sample_id=f'{label}_{p}_{i}', page_id=f'MESO_{p:03d}',
                     label=label)
            for j, k in enumerate(FEATURES):
                r[k] = float(j + p + offset + 0.01*i)
            rows.append(r)
    return rows


class ResidualizeTest(unittest.TestCase):
    def test_removes_label_offset(self):
        a = _rows(5, 3, '甲', offset=0.0)
        b = _rows(5, 3, '乙', offset=100.0)
        Z, kept, info = residualize(a + b)
        self.assertEqual(len(kept), 30)
        self.assertEqual(info['dropped'], [])
        za = np.array([z for r, z in kept if r['label'] == '甲'])
        zb = np.array([z for r, z in kept if r['label'] == '乙'])
        self.assertAlmostEqual(float(za.mean()), float(zb.mean()), places=12)

    def test_drops_label_with_few_pages(self):
        rows = _rows(5, 3, '甲') + _rows(4, 3, '乙')
        Z, kept, info = residualize(rows)
        self.assertEqual(len(kept), 15)
        self.assertEqual(len(info['dropped']), 12)
        self.assertTrue(all(d[1].startswith('label_') for d in info['dropped']))

    def test_zero_scale_gives_zero_residual(self):
        rows = _rows(5, 3)
        for r in rows:
            r['holes'] = 1.0
        Z, kept, info = residualize(rows)
        self.assertTrue(all(z['feature'] == 'holes' for z in info['zero_scale']))
        self.assertTrue(np.all(Z[:, FEATURES.index('holes')] == 0))

    def test_missing_value_drops_sample(self):
        rows = _rows(5, 3)
        rows[0]['median_abs_k'] = None
        Z, kept, info = residualize(rows)
        self.assertEqual(len(kept), 14)
        self.assertEqual(info['dropped'], [[rows[0]['sample_id'], 'missing_value']])


class PcaTest(unittest.TestCase):
    def test_recovers_direction(self):
        rng = np.random.default_rng(1)
        direction = np.array([3.0, 1.0, 0.0])
        t = rng.normal(size=(500, 1))
        X = t*direction + rng.normal(scale=0.05, size=(500, 3))
        P = pca(X)
        c1 = P['components'][0]
        cosine = abs(np.dot(c1, direction/np.linalg.norm(direction)))
        self.assertGreater(cosine, 0.999)
        self.assertAlmostEqual(float(P['ratio'].sum()), 1.0, places=12)


class ClipTest(unittest.TestCase):
    def test_clips_and_counts(self):
        Z = np.array([[0.0, 1.0], [7.0, -9.0], [2.0, 3.0]])
        Zc, info = clip(Z, 5.0)
        np.testing.assert_array_equal(Zc, [[0, 1], [5, -5], [2, 3]])
        self.assertEqual(info['entries_clipped'], 2)
        self.assertEqual(info['samples_clipped'], 1)
        self.assertEqual(info['max_abs_before'], 9.0)

    def test_nothing_clipped(self):
        _, info = clip(np.zeros((3, 2)))
        self.assertEqual(info['entries_clipped'], 0)
        self.assertEqual(info['samples_clipped'], 0)


class OutliersTest(unittest.TestCase):
    def test_lists_offending_feature(self):
        r = dict(sample_id='s', page_id='p', label='流')
        Z = np.zeros((1, len(FEATURES)))
        Z[0, FEATURES.index('branches')] = 205.0
        rows = outliers(Z, [(r, None)])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['feature'], 'branches')
        self.assertEqual(rows[0]['sample_id'], 's')
        self.assertEqual(rows[0]['z'], 205.0)


class KmeansTest(unittest.TestCase):
    def test_separates_two_groups(self):
        M = np.array([[0.0, 0.0]]*3 + [[10.0, 10.0]]*3)
        labels, sil = kmeans(M, 2)
        self.assertEqual(labels[:3], labels[0:1]*3)
        self.assertNotEqual(labels[0], labels[3])
        self.assertAlmostEqual(sil, 1.0, places=6)

    def test_single_cluster_has_no_silhouette(self):
        labels, sil = kmeans(np.zeros((3, 2)), 1)
        self.assertEqual(labels, [0, 0, 0])
        self.assertIsNone(sil)


class PageVarianceTest(unittest.TestCase):
    def test_all_between_pages(self):
        scores = np.array([[0.0], [0.0], [10.0], [10.0]])
        pages = ['a', 'a', 'b', 'b']
        self.assertAlmostEqual(page_variance_fraction(scores, pages)[0], 1.0)

    def test_all_within_pages(self):
        scores = np.array([[-1.0], [1.0], [-1.0], [1.0]])
        pages = ['a', 'a', 'b', 'b']
        self.assertAlmostEqual(page_variance_fraction(scores, pages)[0], 0.0)


class CenterScaleTest(unittest.TestCase):
    def test_requires_min_pages(self):
        self.assertIsNone(_page_center_scale([(f'MESO_{i:03d}', float(i)) for i in range(4)]))

    def test_falls_back_to_iqr_when_mad_zero(self):
        vals = [(f'MESO_{i:03d}', float(i % 2)) for i in range(6)]
        center, scale, pages = _page_center_scale(vals)
        self.assertEqual(pages, 6)
        self.assertGreater(scale, 0)


if __name__ == '__main__':
    unittest.main()
