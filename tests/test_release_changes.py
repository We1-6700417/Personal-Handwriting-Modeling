import unittest
from src.readiness import compare


class ReleaseChanges(unittest.TestCase):
    def test_exact_change_only(self):
        row = dict(sample_id='a',character_label='字',reviewer='GPT-vision',mask='fixed')
        new = dict(row,character_label='子')
        changes = {'a':['字','子']}
        compare([row],[new],changes)
        self.assertEqual(changes,{})
        for other in ([dict(new,mask='changed')],[],[new,new]):
            with self.assertRaises(ValueError):
                compare([row],other,{'a':['字','子']})
        compare([row],[],{'a':['字','?']})
        with self.assertRaises(ValueError):
            compare([row],[row],{'a':['字','?']})
        with self.assertRaises(ValueError):
            compare([row],[new],{})
