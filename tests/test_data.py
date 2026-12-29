import unittest,tempfile,os
from pathlib import Path
from src.catalog import ranges
from src.annotations import connect,put

class Data(unittest.TestCase):
    def test_mapping(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d,'a.tex').write_text('% 手稿 01\nabc\n% 手写 02\nxyz',encoding='utf8')
            self.assertEqual(ranges(Path(d))[1][0]['last'],2)
    def test_gate(self):
        import contextlib
        with tempfile.TemporaryDirectory() as d, contextlib.chdir(d):
            Path('data').mkdir()
            db=connect()
            page=dict(width=5,height=7,page_id='a',image_path='b',course_id='c',sha256='sha')
            put(db,page,'a',[0,0,5,7])
            self.assertEqual(db.execute('select count(*) from confirmed').fetchone()[0],0)
            with self.assertRaises(ValueError):put(db,page,'b',[0,0,6,7])
            with self.assertRaises(ValueError):put(db,page,'b',[0,0,5,7],'1','verified')
            db.close()
