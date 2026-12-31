import unittest
import csv
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.m5.reliability import (_context, _finish, _page_source, _publish, _runs,
                                _variants, load_branches, replay, select, SCALES)


class TestReplay(unittest.TestCase):
    def test_held_pages_rejected(self):
        for pid in ('MESO_007', 'MESO_011', 'MESO_014', 'MESO_016', 'MESO_019', '../x'):
            with self.assertRaises(ValueError):
                _page_source(pid)

    def test_gate(self):
        crop = np.full((3, 3), 255, np.uint8)
        crop[1, 1] = 154
        records = {f'threshold_{t}': dict(sample_id='test', valid='True', area=int(t > 154),
                                         removed_pixels=0, added_pixels=int(t > 154))
                   for t in (145, 155, 165)}
        crop[1, 1] = 144
        records['threshold_145'].update(area=1, added_pixels=1)
        self.assertTrue(all(row[1] is None for row in _variants(records, crop < 1, crop)))
        records['threshold_145'] = dict(valid='False', exclusion_reason='reject')
        self.assertIsNone(next(_variants(records, crop < 1, crop))[1])

    def test_gap(self):
        b = dict(valid=np.r_[np.ones(16), 0, np.ones(15)], s=np.arange(32),
                 closed=False, step=1.)
        a, c = _runs(b, 'x')
        self.assertTrue(a['eligible'])
        self.assertFalse(c['eligible'])
        self.assertEqual(a['length'], 15)
        b['step'] = .999
        self.assertFalse(_runs(b, 'x')[0]['eligible'])

    def test_coordinates_and_packing(self):
        m = np.zeros((72, 60), bool)
        m[9, 4:54] = True
        m[38:69, 12] = True
        m[24, 20:23] = True
        m[26, 43] = True
        z, rows, counts = replay(m, 'test', 'exact', [1, 1, 61, 73])
        self.assertEqual(counts['branches'], 3)
        self.assertEqual(counts['isolated'], 1)
        self.assertEqual(len({r['segment_id'] for r in rows}), len(rows))
        self.assertTrue(any(r['reason'] for r in rows))
        for scale in SCALES:
            b = load_branches(z, scale)[0]
            np.testing.assert_allclose(b['points'][:, 1], -9)
            np.testing.assert_allclose(b['kappa'], 0, atol=1e-10)
            np.testing.assert_allclose(b['width'], 2)
            np.testing.assert_allclose(b['raw_s'][[0, -1]], [0, 49])
            self.assertTrue(np.all(np.diff(b['raw_s']) > 0))

    def test_ring_and_cross(self):
        y, x = np.mgrid[-26:27, -26:27]
        d = np.hypot(x, y)
        ring = (d > 15) & (d < 19)
        z, _, n = replay(ring, 'test', 'exact', [0, 0, 53, 53])
        self.assertEqual(n['loops'], 1)
        self.assertTrue(load_branches(z)[0]['runs'][0]['closed'])
        self.assertEqual(len(load_branches(z)[0]['xy']), n['skeleton_pixels'] + 1)
        z, _, n = replay((x == 0) | (y == 0), 'test', 'exact', [0, 0, 53, 53])
        self.assertEqual(n['junction_nodes'], 1)
        self.assertEqual(n['endpoints'], 4)

    def test_selection(self):
        rows = [dict(sample_id=k+str(i), page_id=i%7, size_bin=i%3, character_type=k)
                for k in ('a', 'b') for i in range(75)]
        self.assertEqual(select(rows), select(rows[::-1]))
        self.assertEqual(len(set(select(rows))), 80)

    def test_threshold_identity_control(self):
        crop = np.full((7, 7), 255, np.uint8)
        crop[2:5, 2:5] = 100
        exact = crop < 155
        records = {m: dict(sample_id='x', valid='True', area=9, added_pixels=0, removed_pixels=0)
                   for m in ('exact', 'threshold_145', 'threshold_155', 'threshold_165')}
        records['erode_3x3'] = dict(sample_id='x', valid='True', area=1,
                                    added_pixels=0, removed_pixels=8)
        records['dilate_3x3'] = dict(sample_id='x', valid='True', area=25,
                                     added_pixels=16, removed_pixels=0)
        out = {m: (v, r, c) for m, v, r, c in _variants(records, exact, crop)}
        self.assertTrue(all(out[m][0] is not None for m in records))
        self.assertTrue(all(out[m][2] for m in records))

        crop[1, 3] = 150
        records['threshold_145'].update(area=9, added_pixels=0)
        records['threshold_155'].update(area=10, added_pixels=1)
        records['threshold_165'].update(area=10, added_pixels=1)
        out = {m: (v, r, c) for m, v, r, c in _variants(records, exact, crop)}
        self.assertIsNone(out['threshold_145'][0])
        self.assertIsNone(out['threshold_155'][0])
        self.assertIsNone(out['threshold_165'][0])
        self.assertEqual({out[m][1] for m in ('threshold_145', 'threshold_155', 'threshold_165')},
                         {'threshold_155_mismatch'})
        self.assertIsNotNone(out['exact'][0])
        self.assertIsNotNone(out['erode_3x3'][0])

        del records['threshold_155']
        records['threshold_155'] = dict(sample_id='x', valid='False',
                                        exclusion_reason='crop_boundary')
        out = {m: (v, r, c) for m, v, r, c in _variants(records, exact, crop)}
        self.assertIsNone(out['threshold_145'][0])
        self.assertIsNone(out['threshold_165'][0])
        self.assertEqual(out['threshold_145'][1], 'threshold_155_unavailable')

    def test_context_padding(self):
        gray = np.arange(100, dtype=np.uint8).reshape(10, 10)
        image, left, top = _context(gray, [8, 8, 10, 10])
        self.assertEqual(image.size, (18, 18))
        self.assertEqual((left, top), (0, 0))
        self.assertTrue(np.array_equal(np.asarray(image)[:10, :10, 0], gray))
        self.assertEqual(int(np.asarray(image)[17, 17, 0]), 255)

    def test_publish_retires_prior(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / 'tmp'
            work.mkdir()
            target = root / 'value.json'
            self.assertEqual(_publish(target, {'a': 1}, work), 'written')
            self.assertEqual(json.loads(target.read_text(encoding='utf8')), {'a': 1})
            self.assertEqual(_publish(target, {'a': 1}, work), 'verified')
            self.assertEqual(_publish(target, {'a': 2}, work), 'written')
            self.assertEqual(json.loads(target.read_text(encoding='utf8')), {'a': 2})
            prior = list(work.glob('derived_*/prior_value.json'))
            self.assertEqual(len(prior), 1)
            self.assertEqual(json.loads(prior[0].read_text(encoding='utf8')), {'a': 1})

    def test_no_arc_segment_fields(self):
        mask = np.zeros((20, 20), bool)
        mask[5, 5:7] = True
        _, rows, counts = replay(mask, 'x', 'exact', [0, 0, 20, 20])
        self.assertEqual(counts['branches'], 1)
        self.assertTrue(rows)
        self.assertTrue(all(r['start'] == '' and r['stop'] == '' and r['length'] == 0.
                            and r['step'] == 0. for r in rows))
        self.assertEqual({r['reason'] for r in rows}, {'short_or_invalid', 'no_primary_width'})

    def test_finish_writes_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / 'pilot'
            (dest / 'tables').mkdir(parents=True)
            (dest / 'checks').mkdir(parents=True)
            review = root / 'review.csv'
            review.write_text('sample_id\na\n', encoding='utf8')
            (root / 'config.json').write_text(json.dumps(
                dict(min_points=16, min_length=15, match={})), encoding='utf8')
            with (dest / 'tables/variants.csv').open('w', encoding='utf8', newline='') as f:
                w = csv.writer(f)
                w.writerow(['sample_id', 'page_id', 'label', 'character_type', 'size_bin',
                            'method', 'valid', 'exclusion_reason'])
                w.writerow(['a', 'MESO_001', 'x', 'han', '0', 'exact', '1', ''])
                w.writerow(['a', 'MESO_001', 'x', 'han', '0', 'threshold_155', '0',
                            'threshold_155_mismatch'])
            with (dest / 'tables/segments.csv').open('w', encoding='utf8', newline='') as f:
                w = csv.writer(f)
                w.writerow(['sample_id', 'page_id', 'label', 'character_type', 'size_bin',
                            'method', 'branch_id', 'scale', 'segment_id', 'eligible',
                            'direction_eligible', 'reason'])
                w.writerow(['a', 'MESO_001', 'x', 'han', '0', 'exact', '0', '1.5',
                            'a:exact:0:1.5:0', '1', '1', ''])
                w.writerow(['a', 'MESO_001', 'x', 'han', '0', 'exact', '0', '1.0',
                            'a:exact:0:1.0:none', '0', '0', 'no_valid_arc'])
            (dest / 'checks/mask_recompute.csv').write_text(
                'sample_id,max_abs_error,status\na,0.0,pass\n', encoding='utf8')
            jobs = defaultdict(list, {'MESO_001': []})
            result = _finish(root, dest, True, {'a'}, set(),
                             Counter(exact=1, threshold_155=0), jobs, review)
            settings = json.loads((dest / 'settings.json').read_text(encoding='utf8'))
            checks = json.loads((dest / 'checks.json').read_text(encoding='utf8'))
            self.assertTrue(settings['pilot'])
            self.assertEqual(settings['n_batch'], 1)
            self.assertEqual(checks['variant_counts'], {'exact': 1, 'threshold_155': 0})
            self.assertEqual(checks['audit']['max_abs_error'], 0.0)
            self.assertEqual(checks['visual_review'], 'pending')
            self.assertIn('试跑', (dest / 'report.md').read_text(encoding='utf8'))
            with (dest / 'tables/coverage.csv').open(encoding='utf8', newline='') as f:
                coverage = {(r['method']): r for r in csv.DictReader(f)}
            self.assertEqual(int(coverage['exact']['n_valid']), 1)
            self.assertEqual(int(coverage['exact']['n_segments_eligible']), 1)
            self.assertEqual(int(coverage['threshold_155']['n_valid']), 0)
            with (dest / 'tables/exceptions.csv').open(encoding='utf8', newline='') as f:
                exceptions = list(csv.DictReader(f))
            self.assertEqual(len(exceptions), 2)
            with (dest / 'tables/failed.csv').open(encoding='utf8', newline='') as f:
                failed = list(csv.DictReader(f))
            self.assertEqual(failed, [])
