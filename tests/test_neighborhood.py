import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src import neighborhood as nb


class NeighborhoodTest(unittest.TestCase):
    def test_disjoint_strokes_share_one_tight_box(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(nb, 'folder', Path(tmp)):
            root = Path(tmp)
            nb.write(root/'index.json', {'7':['MESO_001_R1',10,20,'hash']})
            m = np.zeros((8,9),bool)
            m[2:5,1] = True
            m[3:7,5] = True
            m[3,8] = True
            np.savez_compressed(root/'tiles.npz', **{'7':m})
            nb.write(root/'trial.json', {'7':[['N',0,0,6,7]]})
            with patch.object(nb,'render') as render:
                nb.run(root,root/'trial.json')
            _,rows,masks = render.call_args.args
            self.assertEqual(rows,[['MESO_001_trial_7_0',[11,22,16,27],'N']])
            np.testing.assert_array_equal(masks[rows[0][0]],m[2:7,1:6])
