import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from src.frozen_analysis import training, analyze, digest, write


class FrozenAnalysisTest(unittest.TestCase):
    def test_holdout_status_and_digest(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            f = root/'MESO_001.json'
            def save(split):
                write(f,dict(page=dict(page_id=f.stem,split=split),
                    samples=[dict(sample_id='s',page_id=f.stem,split=split,
                                  annotation_status='pending')]))
                write(root/'checkpoint.json',dict(files={f.name:digest(f)}))
            save('test')
            self.assertEqual(list(training(root)),[])
            save('train')
            with self.assertRaisesRegex(ValueError,'s'):
                list(training(root))
            write(f,{})
            with self.assertRaisesRegex(ValueError,'MESO_001'):
                list(training(root))

    def test_exact_ring(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            (root/'arrays').mkdir()
            mask = np.ones((33,33),bool)
            mask[3:-3,3:-3] = False
            row,rings = analyze({'sample_id':'loop'},None,[],exact_mask=mask,dest=root)
            self.assertEqual(row['area'],mask.sum())
            self.assertEqual([r['kind'] for r in rings],['outer','hole'])
            self.assertNotIn('holes175',row)
            with np.load(root/'arrays/loop.npz') as z:
                np.testing.assert_array_equal(z['mask'],mask)
                self.assertNotIn('gray',z)
