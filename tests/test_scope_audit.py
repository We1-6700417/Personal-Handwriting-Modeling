import unittest

import numpy as np

from src.pixels import pack
from src.scope_audit import compare_page


def row(name, x, width, reason=None):
    data = dict(bounding_box=[x, 0, x + width, 1],
                mask=pack(np.ones((1, width), bool)))
    if reason:
        return dict(data, region_id=name, reason=reason)
    return dict(data, sample_id=name, annotation_status='verified')


def page(samples=(), regions=()):
    return dict(page=dict(height=1, width=6), samples=samples, regions=regions)


class ScopeAuditTests(unittest.TestCase):
    def test_partial_and_merged(self):
        old = page([row('left', 0, 1)], [row('a', 1, 2, 'math'),
                                         row('b', 3, 3, 'additional_review')])
        new = page([row('whole', 0, 4), row('second', 4, 1)])
        hits, merges = compare_page(old, new, ['left'])
        self.assertEqual(merges, {'left': 'whole'})
        self.assertEqual(hits, {'a': {'whole': 2}, 'b': {'whole': 1, 'second': 1}})

    def test_unrelated_ink(self):
        old = page(regions=[row('x', 0, 1, 'math'), row('y', 1, 1, 'tiny')])
        with self.assertRaisesRegex(ValueError, 'outside'):
            compare_page(old, page([row('a', 0, 2)]), [])

    def test_missing_old_ink(self):
        old = page([row('a', 0, 2)], [row('r', 2, 1, 'fragment_or_mark')])
        with self.assertRaisesRegex(ValueError, 'lost'):
            compare_page(old, page([row('b', 1, 2)]), ['a'])

    def test_overlap(self):
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            compare_page(page(), page([row('a', 0, 2), row('b', 1, 2)]), [])

    def test_unchanged_sample_required(self):
        with self.assertRaisesRegex(ValueError, 'edited'):
            compare_page(page([row('a', 0, 1)]), page([row('a', 1, 1)]), [])
