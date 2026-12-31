import unittest
from src.m5.io import check_ids, truth


class Contract(unittest.TestCase):
    def test_training_only(self):
        for pid, split in [('MESO_007', 'train'), ('MESO_001', 'test')]:
            with self.assertRaises(ValueError):
                check_ids([dict(sample_id=pid+'_0000', page_id=pid, split=split)])
        row = dict(sample_id='MESO_001_0000', page_id='MESO_001', split='train')
        self.assertEqual(len(check_ids([row])), 1)
        with self.assertRaises(ValueError):
            check_ids([row, row])

    def test_boolean(self):
        self.assertFalse(truth('False'))
        self.assertTrue(truth('1'))
        with self.assertRaises(KeyError):
            truth('unknown')
