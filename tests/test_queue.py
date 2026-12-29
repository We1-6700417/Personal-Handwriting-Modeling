import base64
import io
import unittest
import numpy as np
from PIL import Image
from src.pixels import pack
from src.queue import thumbnail


class ReviewTests(unittest.TestCase):
    def test_highlight_only_mask(self):
        im=Image.new('L',(10,10),0)
        row=dict(bounding_box=[0,0,2,2],pixels=2,mask=pack(np.eye(2,dtype=bool)),region_id='X')
        t=Image.open(io.BytesIO(base64.b64decode(thumbnail(im,row))))
        self.assertEqual(t.getpixel((65,35)),(167,40,0))
        self.assertEqual(t.getpixel((66,35)),(127,127,127))
        row['pixels']=3
        with self.assertRaises(ValueError):thumbnail(im,row)
