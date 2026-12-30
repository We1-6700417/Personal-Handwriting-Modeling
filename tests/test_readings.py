import unittest
from src.residual_readings import parse


class ReadingsTest(unittest.TestCase):
    def test_pending_only(self):
        line = '8 B x note'
        self.assertFalse(parse(line,[8])[8]['geometry_eligible'])
        for bad in [line+'\n'+line, '8 F x note', '1 B x note']:
            with self.assertRaises(ValueError):
                parse(bad,[8])
