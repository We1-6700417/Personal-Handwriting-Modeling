import unittest

import numpy as np

from src.m5.matching import common_ranges, match, q_tables


def line(start, end, y=0, width=4):
    points = np.column_stack((np.arange(start, end + 1), np.full(end-start+1, y)))
    return dict(xy=points, closed=False, raw_length=end-start, median_width=width)


class TestMatching(unittest.TestCase):
    def test_assignment(self):
        a = {3: line(0, 24), 7: line(0, 13, 8)}
        rows, rejected = match(a, a)
        self.assertFalse(rejected)
        self.assertEqual([(r['branch_id'], r['variant_branch_id']) for r in rows], [(3, 3), (7, 7)])
        b = line(0, 24, 1)
        b['xy'] = b['xy'][::-1]
        rows, _ = match(a, {5: b})
        self.assertEqual((rows[0]['reverse'], rows[0]['cost']), (1, .375))
        self.assertFalse(match(a, {2: b, 3: b})[0])  # ambiguous row
        self.assertFalse(match({1: b, 2: b}, {2: b})[0])  # ambiguous column
        self.assertFalse(match({1: line(0, 20, width=0)}, {2: b})[0])
        self.assertFalse(match(a, {})[0])

    def test_breaks_and_forks(self):
        a = {0: line(0, 24)}
        broken = {1: line(0, 11), 2: line(13, 24)}
        self.assertTrue(match(a, broken)[1][0]['split_hint'])
        self.assertTrue(match(broken, a)[1][0]['merge_hint'])
        fork = {3: line(0, 12), 4: line(12, 24), 5: line(0, 9)}
        fork[5]['xy'] = fork[5]['xy'][:, ::-1] + [12, 0]
        self.assertFalse(match(a, fork)[0])

    def test_closed(self):
        t = np.arange(65) * np.pi / 32
        xy = np.c_[np.cos(t), np.sin(t)]
        xy[-1] = xy[0]
        a = dict(xy=xy, closed=True, median_width=.1, raw_length=2*np.pi)
        b = np.roll(xy[:-1][::-1], 17, axis=0)
        rows, _ = match({1: a}, {5: dict(a, xy=np.vstack((b, b[0])))})
        self.assertEqual(rows[0]['reverse'], 1)
        self.assertAlmostEqual(rows[0]['phase'], .25)
        self.assertFalse(match({1: a}, {5: line(0, 24)})[0])

    def test_common(self):
        a = dict(valid=[True, True, False, True, True], closed=False)
        b = dict(valid=np.ones(9, bool), closed=False)
        runs = common_ranges(a, b, 1, 0.)
        self.assertEqual([i.tolist() for i, _ in runs], [[0, 1], [3, 4]])
        self.assertEqual([i.tolist() for _, i in runs], [[8, 7, 6], [2, 1, 0]])
        c = dict(valid=np.ones(8, bool), closed=True)
        i, j = common_ranges(c, c, 1, .25)[0]
        np.testing.assert_array_equal(j, (2-i) % 8)
        c['valid'][4] = False
        i, j = common_ranges(c, c, 0, 0.)[0]
        self.assertEqual(i.tolist(), [5, 6, 7, 0, 1, 2, 3])

    def test_q(self):
        samples = [dict(sample_id=str(i), page_id=i, label='A', size_bin=2, value=i*2)
                   for i in range(3)]
        changes = [dict(sample_id='0', method='demo', original=0, variant=1)]
        stats, pairs, distances = q_tables(samples, changes)
        self.assertEqual(len(pairs), 3)
        self.assertAlmostEqual(sum(r['weight'] for r in pairs), 1)
        self.assertEqual(stats[0]['q'], .5)
        self.assertEqual(distances[0]['weight'], 1)
        for row in samples:
            row['value'] = 1
        self.assertIsNone(q_tables(samples, changes)[0][0]['q'])
        samples[0]['size_bin'] = 0
        self.assertEqual(q_tables(samples, changes)[0][0]['n_pairs'], 0)
        self.assertEqual(q_tables(samples, changes)[1], [])

    def test_transport_after_smoothing(self):
        a = dict(valid=[False, True, True, True, True], closed=False,
                 raw_s=[0,4,7,9,10], raw_length=10)
        b = dict(valid=np.ones(11,bool), closed=False)
        i,j = common_ranges(a,b)[0]
        self.assertEqual(i.tolist(), [1,2,3,4])
        self.assertEqual(j.tolist(), list(range(4,11)))

    def test_paired_replay(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from src.m5.reliability import replay
        from src.m5.matching import _sample
        mask = np.zeros((64,64),bool)
        mask[4:9,4:60] = True
        mask[47:53,4:60] = True
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'arrays'
            path.mkdir()
            rows = {}
            for method in ('exact','threshold_155'):
                arrays,_,topology = replay(mask,'fixture',method,[0,0,64,64])
                np.savez(path/(method+'.npz'), **arrays)
                rows[method] = dict(sample_id='fixture',page_id='fixture',label='=',
                                    size_bin=0,character_type='symbol',method=method,
                                    array_path='arrays/'+method+'.npz', **topology)
            result = _sample(path.parent,rows)
            self.assertEqual(len(result['matches']),2)
            self.assertFalse(result['unmatched'])
            for r in result['paired_changes']:
                if r['method']=='threshold_155':
                    self.assertAlmostEqual(r['original'],r['variant'])

    def test_label_and_angle(self):
        samples = [dict(sample_id=str(i),page_id=i,size_bin=0,label='a' if i<3 else 'b',
                        value=i*.2) for i in range(5)]
        changes = [dict(sample_id=str(i),method='demo',original=0,variant=np.pi-.01)
                   for i in range(5)]
        summary,pairs,num = q_tables(samples,changes,True)
        self.assertAlmostEqual(summary[0]['perturbation'],.01)
        for table in (pairs,num):
            self.assertAlmostEqual(sum(r['weight'] for r in table if r['label']=='a'),.5)
        with self.assertRaises(ValueError):
            q_tables(samples,changes+changes,True)
