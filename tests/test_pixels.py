import sqlite3,unittest
import numpy as np
from src.pixels import selected,pack

class Pixels(unittest.TestCase):
    def test_mask(self):
        db=sqlite3.connect(':memory:')
        db.execute('create table masks(sample_id,bits)')
        a=np.eye(5,dtype=bool)
        db.execute('insert into masks values(?,?)',('a',pack(a)))
        np.testing.assert_array_equal(selected(db,'a',np.ones_like(a)),a)
        with self.assertRaises(ValueError):selected(db,'a',~a)
        db.close()
