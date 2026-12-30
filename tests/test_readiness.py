import unittest

from src.readiness import compare


def _sample(sid, label='流', box=[0, 0, 10, 10], mask='m', pixels=50):
    return dict(sample_id=sid, character_label=label, character_type='han',
                bounding_box=box, mask=mask, pixels=pixels, split='train',
                annotation_status='verified', reviewer='GPT-vision')


class CompareTest(unittest.TestCase):
    def test_identical_passes(self):
        compare([_sample('a')], [_sample('a')], {})

    def test_unlisted_mask_change_rejected(self):
        with self.assertRaisesRegex(ValueError, 'a'):
            compare([_sample('a')], [_sample('a', mask='n', pixels=40)], {})

    def test_listed_mask_change_passes(self):
        compare([_sample('a')], [_sample('a', mask='n', pixels=40, box=[1, 1, 9, 9])],
                {}, mask_changes={'a'})

    def test_listed_mask_change_still_requires_same_label(self):
        with self.assertRaisesRegex(ValueError, 'a'):
            compare([_sample('a')], [_sample('a', label='动', mask='n')], {},
                    mask_changes={'a'})

    def test_unlisted_label_change_rejected(self):
        with self.assertRaisesRegex(ValueError, 'a'):
            compare([_sample('a')], [_sample('a', label='动')], {})

    def test_registered_label_change_passes(self):
        changes = {'a': ['流', '动']}
        compare([_sample('a')], [_sample('a', label='动')], changes)
        self.assertEqual(changes, {})

    def test_leftover_mask_entry_rejected(self):
        pending = {'b'}
        compare([_sample('a')], [_sample('a')], {}, mask_changes=pending)
        self.assertEqual(pending, {'b'})

    def test_consumed_mask_entry_removed_from_caller_set(self):
        pending = {'a'}
        compare([_sample('a')], [_sample('a', mask='n')], {}, mask_changes=pending)
        self.assertEqual(pending, set())


if __name__ == '__main__':
    unittest.main()
