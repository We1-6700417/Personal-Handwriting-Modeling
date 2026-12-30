import unittest
from src.fractions import group


class FractionTest(unittest.TestCase):
    def setUp(self):
        self.data = dict(page=dict(page_id='p',sha256='hash',width=50,height=50),
                         samples=[dict(sample_id=str(i),character_label='x',
                                       annotation_status='verified',bounding_box=[5,y,10,y+4])
                                  for i,y in enumerate([4,31])])
        self.spec = [0,0,40,45,12,23,[0],[1]]

    def test_separate(self):
        g = group(self.data,self.spec)
        self.assertEqual(g['denominator'],[['1','x']])
        self.assertEqual(g['membership_status'],'pending')

    def test_wrong_side_duplicate_pending(self):
        for sides in [([1],[0]),([0,0],[1]),([],[-1])]:
            with self.assertRaises(ValueError):
                group(self.data,self.spec[:6]+list(sides))
        self.data['samples'][0]['annotation_status']='pending'
        with self.assertRaises(ValueError):
            group(self.data,self.spec)
