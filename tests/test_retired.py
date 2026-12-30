import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from PIL import Image
import numpy as np
from src.neighborhood import prepare
from src.batch import write
from src.freeze import digest


class RetiredTest(unittest.TestCase):
    def test_only_returned_samples_and_remaining_ink(self):
        with TemporaryDirectory() as td:
            p = Path(td)
            im = p/'raw.png'
            Image.new('L',(210,150),0).save(im)
            page = p/'MESO_001.json'
            write(page,dict(page=dict(image_path=str(im)),regions=[]))
            write(p/'checkpoint.json',dict(files={page.name:digest(page)}))
            sid = 'MESO_001_a'
            write(p/'masked.json',[[sid,[90,60,110,80],'风']])
            write(p/'review_changes.json',{sid:['风','?']})
            prepare(p,p,[0],p/'out',True)
            with np.load(p/'out/tiles.npz') as z:
                self.assertFalse(z['0'].any())
            write(p/'review_changes.json',{sid:['风','凤']})
            with self.assertRaises(ValueError):
                prepare(p,p,[0],p/'bad',True)
