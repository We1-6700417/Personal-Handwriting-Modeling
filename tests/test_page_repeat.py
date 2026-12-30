import unittest
from src.page_repeat import summarize


class PageRepeatTest(unittest.TestCase):
    def test_page_weight(self):
        result = summarize({'a':[9]*50,'b':[1,3],'c':[3]})
        self.assertEqual(result['pages'],3)
        self.assertEqual(result['samples'],53)
        self.assertEqual(result['page_median'],3)
        self.assertEqual(result['page_mad'],1)
